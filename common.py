"""
Shared utilities for the PassTorch scripts
Updated 2026-03-25. (c) Jim Taylor. Created 2026-02-23. MIT License. Coding assistance from multiple AIs.
"""

from __future__ import annotations

import json
import math
import random
import re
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

    def token_char_len(self, token_id: int) -> int:
        """Character length contributed by this token. Always 1 for real chars, 0 for specials."""
        return 0 if token_id in (self.pad_id, self.bos_id, self.eos_id, self.unk_id) else 1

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


# ---------------------------------------------------------------------------
# Segment-level helpers
# ---------------------------------------------------------------------------

# A compiled rule is (name, compiled_pattern, order).
_CompiledRule = tuple[str, re.Pattern, int]
def compile_rules_data(rules_data: list[dict]) -> list[_CompiledRule]:
    """Compile a list of rule dicts into (name, pattern, order) tuples.

    Disabled rules ("enabled": false) are skipped. The result is sorted by
    ascending order so the most-specific rules are tried first (lower order = first).
    """
    compiled: list[_CompiledRule] = []
    for rule in rules_data:
        if not rule.get("enabled", True):
            continue
        compiled.append((
            rule["name"],
            re.compile(rule["regex"]),
            int(rule.get("order", 99)),
        ))
    compiled.sort(key=lambda x: x[2])
    return compiled


def load_rules(path: str) -> tuple[list[_CompiledRule], list[dict], int]:
    """Load a segment rules JSON file.

    Returns:
        compiled_rules  – enabled rules, compiled and sorted by order (ascending, lower = processed first).
        all_rules_data  – full combined list (custom + derived, including
                          disabled entries) for round-trip serialization.
        max_seg_len     – maximum segment length from the file.
    """
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    max_seg_len = int(data.get("max_seg_len", 5))
    custom = data.get("rule_sets", {}).get("custom", [])
    derived = data.get("rule_sets", {}).get("derived", [])
    all_rules_data: list[dict] = custom + derived
    return compile_rules_data(all_rules_data), all_rules_data, max_seg_len


def segment_password_greedy(
    pw: str,
    compiled_rules: list[_CompiledRule],
    max_seg_len: int,
) -> list[str]:
    """Greedy left-to-right segmentation of *pw* into token strings.

    At each position the first matching rule (in ascending order) is applied,
    taking the longest match up to *max_seg_len* characters.  Positions that
    no rule covers are emitted as individual single-character segments.
    """
    segments: list[str] = []
    pos = 0
    n = len(pw)
    while pos < n:
        matched: str | None = None
        for _name, pattern, _order in compiled_rules:
            m = pattern.match(pw, pos)
            if m:
                raw = m.group(0)
                matched = raw[:max_seg_len] if len(raw) > max_seg_len else raw
                break
        if matched:
            segments.append(matched)
            pos += len(matched)
        else:
            # No rule matched – emit single character as its own segment.
            segments.append(pw[pos])
            pos += 1
    return segments


@dataclass
class SegmentVocab:
    """Vocabulary for segment-level password tokenization.

    Parallel interface to :class:`CharVocab`.  Instead of individual
    characters, tokens are short segment strings produced by an order-
    based regex rule set (e.g. "pass", "2024", "!").
    """

    itos: list[str]          # index-to-token mapping (special tokens first)
    rules_data: list[dict]   # raw rule dicts for serialization (all rules, incl. disabled)
    max_seg_len: int

    def __post_init__(self) -> None:
        self.stoi: dict[str, int] = {tok: idx for idx, tok in enumerate(self.itos)}
        self.compiled_rules: list[_CompiledRule] = compile_rules_data(self.rules_data)

    # ------------------------------------------------------------------
    # Token-ID accessors (identical names to CharVocab)
    # ------------------------------------------------------------------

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

    # ------------------------------------------------------------------
    # Encoding / decoding
    # ------------------------------------------------------------------

    def encode_password(self, password: str) -> list[int]:
        """Segment *password* and return a list of token IDs (OOV → unk_id)."""
        segments = segment_password_greedy(password, self.compiled_rules, self.max_seg_len)
        return [self.stoi.get(seg, self.unk_id) for seg in segments]

    def decode_password(self, token_ids: Iterable[int]) -> str:
        parts: list[str] = []
        for token_id in token_ids:
            if token_id in (self.pad_id, self.bos_id):
                continue
            if token_id == self.eos_id:
                break
            tok = self.itos[token_id]
            if tok == UNK_TOKEN:
                continue
            parts.append(tok)
        return "".join(parts)

    def segment_password(self, password: str) -> list[str]:
        """Return the list of segment strings for *password* (before ID lookup)."""
        return segment_password_greedy(password, self.compiled_rules, self.max_seg_len)

    def token_char_len(self, token_id: int) -> int:
        """Character length of this segment token. 0 for special tokens."""
        if token_id in (self.pad_id, self.bos_id, self.eos_id, self.unk_id):
            return 0
        return len(self.itos[token_id])

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "itos": self.itos,
            "rules_data": self.rules_data,
            "max_seg_len": self.max_seg_len,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "SegmentVocab":
        return cls(
            itos=list(data["itos"]),
            rules_data=list(data["rules_data"]),
            max_seg_len=int(data["max_seg_len"]),
        )

    # ------------------------------------------------------------------
    # Building from a corpus
    # ------------------------------------------------------------------

    @classmethod
    def build(
        cls,
        records: list[tuple[str, float]],
        compiled_rules: list[_CompiledRule],
        rules_data: list[dict],
        max_seg_len: int,
        min_seg_freq: int = 1,
    ) -> "SegmentVocab":
        counts: Counter[str] = Counter()
        for password, _ in records:
            segs = segment_password_greedy(password, compiled_rules, max_seg_len)
            counts.update(segs)
        segments = sorted(s for s, n in counts.items() if n >= min_seg_freq)
        return cls(
            itos=SPECIAL_TOKENS + segments,
            rules_data=rules_data,
            max_seg_len=max_seg_len,
        )


def vocab_from_payload(payload: dict) -> "CharVocab | SegmentVocab":
    """Reconstruct the correct vocab type from a model checkpoint or inference payload."""
    if payload.get("vocab_type", "character") == "segment":
        return SegmentVocab.from_dict(payload["vocab"])
    return CharVocab.from_dict(payload["vocab"])


class PasswordDataset(torch.utils.data.Dataset):
    def __init__(self, records: list[tuple[str, float]], vocab: "CharVocab | SegmentVocab"):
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


class LSTMModel(nn.Module):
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


class TransformerModel(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        pad_id: int,
        d_model: int = 96,
        num_layers: int = 2,
        nhead: int = 4,
        dim_feedforward: int = 384,
        max_seq_len: int = 31,
        dropout: float = 0.0,
    ):
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(f"d_model={d_model} must be divisible by nhead={nhead}")
        if max_seq_len <= 0:
            raise ValueError("max_seq_len must be > 0")

        self.pad_id = pad_id
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos_embedding = nn.Embedding(max_seq_len, d_model)
        self.dropout = nn.Dropout(dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.out = nn.Linear(d_model, vocab_size)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        del lengths

        batch_size, seq_len = x.shape
        if seq_len > self.max_seq_len:
            raise ValueError(
                f"Sequence length {seq_len} exceeds transformer max_seq_len={self.max_seq_len}"
            )

        positions = torch.arange(seq_len, device=x.device).unsqueeze(0).expand(batch_size, -1)
        emb = self.embedding(x) * math.sqrt(self.d_model)
        emb = emb + self.pos_embedding(positions)
        emb = self.dropout(emb)

        causal_mask = torch.triu(
            torch.ones((seq_len, seq_len), dtype=torch.bool, device=x.device),
            diagonal=1,
        )
        padding_mask = x.eq(self.pad_id)
        out = self.encoder(emb, mask=causal_mask, src_key_padding_mask=padding_mask)
        return self.out(out)

    @torch.no_grad()
    def next_token_log_probs(self, prefix_ids: tuple[int, ...]) -> torch.Tensor:
        device = next(self.parameters()).device
        x = torch.tensor([list(prefix_ids)], dtype=torch.long, device=device)
        lengths = torch.tensor([len(prefix_ids)], dtype=torch.long, device=device)
        logits = self.forward(x, lengths)
        last_logits = logits[0, len(prefix_ids) - 1]
        return torch.log_softmax(last_logits, dim=-1)


PasswordModel = LSTMModel | TransformerModel


def normalize_model_type(model_type: str | None) -> str:
    normalized = (model_type or "lstm").strip().lower()
    if normalized not in {"lstm", "transformer"}:
        raise ValueError(f"Unsupported model_type: {model_type}")
    return normalized


def model_type_from_payload(payload: dict) -> str:
    return normalize_model_type(payload.get("model_type", "lstm"))


def build_model(
    model_type: str,
    vocab_size: int,
    pad_id: int,
    model_hparams: dict,
) -> PasswordModel:
    normalized = normalize_model_type(model_type)

    if normalized == "lstm":
        return LSTMModel(
            vocab_size=vocab_size,
            pad_id=pad_id,
            embedding_dim=model_hparams["embedding_dim"],
            hidden_dim=model_hparams["hidden_dim"],
            num_layers=model_hparams["num_layers"],
            dropout=model_hparams["dropout"],
        )

    return TransformerModel(
        vocab_size=vocab_size,
        pad_id=pad_id,
        d_model=model_hparams["d_model"],
        num_layers=model_hparams["num_layers"],
        nhead=model_hparams["nhead"],
        dim_feedforward=model_hparams["dim_feedforward"],
        max_seq_len=model_hparams["max_seq_len"],
        dropout=model_hparams["dropout"],
    )


def save_model_artifact(path: str, payload: dict) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out)


def load_model_artifact(path: str, device: torch.device) -> dict:
    return torch.load(path, map_location=device, weights_only=True)
