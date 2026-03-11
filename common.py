# Shared utilities for the PassTorch scripts
# Updated 2026-03-01. (c) Jim Taylor. MIT License. Non-vibe coding assistance from GPT-5.4.

from __future__ import annotations

import math
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence


PAD_TOKEN = "<PAD>"   # Padding token used to extend shorter sequences to a common batch length.
BOS_TOKEN = "<BOS>"   # Beginning-of-sequence token prepended before each password during training/inference.
EOS_TOKEN = "<EOS>"   # End-of-sequence token appended after each password so the model can learn when to stop.
UNK_TOKEN = "<UNK>"   # Unknown-character token used when a character is not present in the vocabulary.
SPECIAL_TOKENS = [PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, UNK_TOKEN]


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_name: str) -> torch.device:
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_name)


def parse_tsv_weight(raw: str) -> float:
    raw = raw.strip()
    if not raw:
        return 1.0

    try:
        value = float.fromhex(raw)
    except ValueError:
        value = float(raw)

    if not math.isfinite(value) or value <= 0:
        return 1.0
    return value


def load_password_records(
    path: str,
    fmt: str = "list",
    min_len: int = 1,
    max_len: int = 128,
    limit: int | None = None,
) -> list[tuple[str, float]]:
    # Load password records as (password, weight)
    records: list[tuple[str, float]] = []
    path_obj = Path(path)

    with path_obj.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line:
                continue

            if fmt == "list":
                password = line
                weight = 1.0
            elif fmt == "tsv":
                parts = line.split("\t")
                if not parts:
                    continue
                password = parts[0]
                weight = parse_tsv_weight(parts[1]) if len(parts) > 1 else 1.0
            else:
                raise ValueError(f"Unsupported format: {fmt}")

            if not (min_len <= len(password) <= max_len):
                continue

            records.append((password, weight))
            if limit is not None and len(records) >= limit:
                break

    return records


@dataclass
class CharVocab:
    itos: list[str]

    def __post_init__(self) -> None:
        self.stoi = {ch: idx for idx, ch in enumerate(self.itos)}

    @property
    def pad_id(self) -> int:
        return self.stoi[PAD_TOKEN]

    @property
    def bos_id(self) -> int:
        return self.stoi[BOS_TOKEN]

    @property
    def eos_id(self) -> int:
        return self.stoi[EOS_TOKEN]

    @property
    def unk_id(self) -> int:
        return self.stoi[UNK_TOKEN]

    def __len__(self) -> int:
        return len(self.itos)

    def encode_password(self, password: str) -> list[int]:
        return [self.stoi.get(ch, self.unk_id) for ch in password]

    def decode_password(self, token_ids: Iterable[int]) -> str:
        chars: list[str] = []
        for token_id in token_ids:
            if token_id in (self.pad_id, self.bos_id):
                continue
            if token_id == self.eos_id:
                break
            ch = self.itos[token_id]
            if ch == UNK_TOKEN:
                continue
            chars.append(ch)
        return "".join(chars)

    def to_dict(self) -> dict:
        return {"itos": self.itos}

    @classmethod
    def from_dict(cls, data: dict) -> "CharVocab":
        return cls(itos=list(data["itos"]))

    @classmethod
    def build(
        cls,
        records: list[tuple[str, float]],
        min_char_freq: int = 1,
    ) -> "CharVocab":
        counts: Counter[str] = Counter()
        for password, _ in records:
            counts.update(password)

        chars = sorted(ch for ch, n in counts.items() if n >= min_char_freq)
        return cls(itos=SPECIAL_TOKENS + chars)


class PasswordDataset(torch.utils.data.Dataset):
    def __init__(self, records: list[tuple[str, float]], vocab: CharVocab):
        self.samples: list[tuple[torch.Tensor, float]] = []
        for password, weight in records:
            token_ids = [vocab.bos_id] + vocab.encode_password(password) + [vocab.eos_id]
            self.samples.append((torch.tensor(token_ids, dtype=torch.long), float(weight)))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, float]:
        return self.samples[index]


def collate_batch(
    batch: list[tuple[torch.Tensor, float]],
    pad_id: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    seqs, weights = zip(*batch)
    # Inputs predict the next character in targets.
    inputs = [seq[:-1] for seq in seqs]
    targets = [seq[1:] for seq in seqs]

    lengths = torch.tensor([len(seq) for seq in inputs], dtype=torch.long)
    x = pad_sequence(inputs, batch_first=True, padding_value=pad_id)
    y = pad_sequence(targets, batch_first=True, padding_value=pad_id)
    w = torch.tensor(weights, dtype=torch.float32)
    return x, y, lengths, w


class CharLSTMModel(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        pad_id: int,
        embedding_dim: int = 64,
        hidden_dim: int = 256,
        num_layers: int = 1,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_id)
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.out = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(x)
        packed = pack_padded_sequence(
            emb,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        packed_out, _ = self.lstm(packed)
        out, _ = pad_packed_sequence(
            packed_out,
            batch_first=True,
            total_length=x.size(1),
        )
        return self.out(out)

    @torch.no_grad()
    def next_token_log_probs(self, prefix_ids: tuple[int, ...]) -> torch.Tensor:
        device = next(self.parameters()).device
        x = torch.tensor([list(prefix_ids)], dtype=torch.long, device=device)
        lengths = torch.tensor([len(prefix_ids)], dtype=torch.long, device=device)
        logits = self.forward(x, lengths)
        last_logits = logits[0, len(prefix_ids) - 1]
        return torch.log_softmax(last_logits, dim=-1)


def save_model_artifact(path: str, payload: dict) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out)


def load_model_artifact(path: str, device: torch.device) -> dict:
    return torch.load(path, map_location=device)
