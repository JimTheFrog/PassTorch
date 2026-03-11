#!/usr/bin/env python
# Generate top password guesses from a training checkpoint or inference model.
# Updated 2026-03-10. (c) Jim Taylor. MIT License. Non-vibe coding assistance from GPT-5.4.


from __future__ import annotations

import argparse
import heapq
import math
from pathlib import Path

import torch

from common import CharLSTMModel, CharVocab, load_model_artifact, resolve_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate top password guesses.")
    parser.add_argument(
        "--model",
        required=True,
        help="Path to a training checkpoint or inference model.",
    )
    parser.add_argument("--output", required=True, help="Output TSV file.")
    parser.add_argument("--top", type=int, default=10000, help="Number of guesses to output.")
    parser.add_argument("--min-len", type=int, default=1)
    parser.add_argument("--max-len", type=int, default=30)
    parser.add_argument(
        "--top-next",
        type=int,
        default=32,
        help="Expand only the top-N next-token probabilities at each node.",
    )
    parser.add_argument(
        "--min-next-prob",
        type=float,
        default=1e-9,
        help="Drop next-token branches below this probability.",
    )
    parser.add_argument(
        "--min-prob",
        type=float,
        default=0.0,
        help="Drop branches below this cumulative probability.",
    )
    parser.add_argument(
        "--max-expanded-nodes",
        type=int,
        default=2_000_000,
        help="Safety limit for expanded prefix nodes.",
    )
    parser.add_argument(
        "--allow-unk",
        action="store_true",
        help="Allow <UNK> token generation in output guesses.",
    )
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, ...")
    parser.add_argument("--progress-every", type=int, default=5000)
    return parser.parse_args()


def load_model(
    model_path: str,
    device: torch.device,
) -> tuple[CharLSTMModel, CharVocab]:
    payload = load_model_artifact(model_path, device=device)
    vocab = CharVocab.from_dict(payload["vocab"])
    model_hparams = payload["model_hparams"]

    model = CharLSTMModel(
        vocab_size=len(vocab),
        pad_id=model_hparams.get("pad_id", vocab.pad_id),
        embedding_dim=model_hparams["embedding_dim"],
        hidden_dim=model_hparams["hidden_dim"],
        num_layers=model_hparams["num_layers"],
        dropout=model_hparams["dropout"],
    ).to(device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model, vocab


@torch.no_grad()
def generate(
    model: CharLSTMModel,
    vocab: CharVocab,
    top: int,
    min_len: int,
    max_len: int,
    top_next: int,
    min_next_prob: float,
    min_prob: float,
    max_expanded_nodes: int,
    allow_unk: bool,
    progress_every: int,
) -> tuple[list[tuple[str, float]], int]:
    """Best-first generation over sequence probability."""

    forbidden = {vocab.pad_id, vocab.bos_id}
    if not allow_unk:
        forbidden.add(vocab.unk_id)

    heap: list[tuple[float, tuple[int, ...]]] = [(-0.0, (vocab.bos_id,))]
    results: list[tuple[str, float]] = []
    expanded_nodes = 0

    min_log_prob = math.log(min_prob) if min_prob > 0 else None

    while heap and len(results) < top:
        neg_logp, prefix = heapq.heappop(heap)
        logp = -neg_logp
        last_token = prefix[-1]
        prefix_char_len = len(prefix) - 1  # minus BOS

        if last_token == vocab.eos_id:
            password = vocab.decode_password(prefix[1:-1])
            if min_len <= len(password) <= max_len:
                results.append((password, math.exp(logp)))
            continue

        if prefix_char_len >= max_len:
            continue

        log_probs = model.next_token_log_probs(prefix)

        if top_next > 0 and top_next < log_probs.numel():
            values, indices = torch.sort(log_probs, descending=True)
            values = values[:top_next]
            indices = indices[:top_next]
            candidates = zip(indices.tolist(), values.tolist())
        else:
            probs_list = log_probs.tolist()
            candidates = ((idx, lp) for idx, lp in enumerate(probs_list))

        for token_id, token_logp in candidates:
            if token_id in forbidden:
                continue

            next_prob = math.exp(token_logp)
            if next_prob < min_next_prob:
                continue

            if token_id == vocab.eos_id and prefix_char_len < min_len:
                continue

            child_logp = logp + token_logp
            if min_log_prob is not None and child_logp < min_log_prob:
                continue

            heapq.heappush(heap, (-child_logp, prefix + (token_id,)))

        expanded_nodes += 1
        if max_expanded_nodes > 0 and expanded_nodes >= max_expanded_nodes:
            print(f"stopping early at expanded_nodes={expanded_nodes}", flush=True)
            break

        if progress_every > 0 and expanded_nodes % progress_every == 0:
            print(
                f"expanded_nodes={expanded_nodes} queued_nodes={len(heap)} guesses={len(results)}",
                flush=True,
            )

    # Best-first pop order is already high-to-low probability for completed items.
    return results, expanded_nodes


def write_results(path: str, rows: list[tuple[str, float]]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for password, prob in rows:
            f.write(f"{password}\t{prob:.17g}\n")


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)

    print(f"Loading model from {args.model}")
    model, vocab = load_model(args.model, device=device)

    print("Generating top guesses")
    rows, expanded_nodes = generate(
        model=model,
        vocab=vocab,
        top=args.top,
        min_len=args.min_len,
        max_len=args.max_len,
        top_next=args.top_next,
        min_next_prob=args.min_next_prob,
        min_prob=args.min_prob,
        max_expanded_nodes=args.max_expanded_nodes,
        allow_unk=args.allow_unk,
        progress_every=args.progress_every,
    )
    write_results(args.output, rows)

    print(
        f"Wrote guesses={len(rows)} expanded_nodes={expanded_nodes} output={args.output}",
        flush=True,
    )


if __name__ == "__main__":
    main()
