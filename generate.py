#!/usr/bin/env python
"""
generate.py: Generate top password guesses from a training checkpoint or inference model.

Updated 2026-03-27. (c) Jim Taylor. Created 2026-02-23. MIT License. Coding assistance from multiple AIs.
"""

from __future__ import annotations

import argparse
import heapq
import math
import sys
from pathlib import Path

import torch

from common import (
    CharVocab,
    PasswordModel,
    SegmentVocab,
    build_model,
    load_model_artifact,
    model_type_from_payload,
    resolve_device,
    vocab_from_payload,
)


_STATUS_WIDTH = 0


def write_status(message: str, *, newline: bool = False) -> None:
    global _STATUS_WIDTH

    _STATUS_WIDTH = max(_STATUS_WIDTH, len(message))
    padded = message.ljust(_STATUS_WIDTH)
    end = "\n" if newline else "\r"
    sys.stdout.write(padded + end)
    sys.stdout.flush()

    if newline:
        _STATUS_WIDTH = 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate password guesses.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)   # Show default values in help messages
    parser.add_argument("--model", required=True, help="Path to an inference model or training checkpoint created by train.py.")
    parser.add_argument("--output", required=True, help="Output TSV file.")
      # (The alternative --top is for compability with old version.)
    parser.add_argument("--max-guesses", "--top", dest="max_guesses", type=int, default=500_000, help="Maximum number of guesses to output.")
    parser.add_argument("--min-len", type=int, default=8, help="Minimum decoded password length to produce.")
    parser.add_argument("--max-len", type=int, default=30, help="Maximum decoded password length to produce.")
    parser.add_argument("--top-next", type=int, default=448, help="Expand only the top-N next-token probabilities at each node.")
    parser.add_argument("--min-next-prob", type=float, default=1e-8, help="Drop next-token branches below this probability.")
    parser.add_argument("--min-prob", type=float, default=0.0, help="Drop branches below this cumulative probability.")
    parser.add_argument("--max-expanded-nodes", type=int, default=2_000_000, help="Safety limit for expanded prefix nodes.")
    parser.add_argument("--allow-unk", action="store_true", help="Allow <UNK> token generation in output guesses.")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, ...")
    parser.add_argument("--progress-every", type=int, default=5000, help="Write progress status every N (default 5,000) expanded nodes (0 to disable).")
    return parser.parse_args()


def load_model(
    model_path: str,
    device: torch.device,
) -> tuple[PasswordModel, "CharVocab | SegmentVocab"]:
    payload = load_model_artifact(model_path, device=device)
    vocab = vocab_from_payload(payload)
    model_type = model_type_from_payload(payload)
    model_hparams = payload["model_hparams"]

    model = build_model(
        model_type=model_type,
        vocab_size=len(vocab),
        pad_id=model_hparams.get("pad_id", vocab.pad_id),
        model_hparams=model_hparams,
    ).to(device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model, vocab


@torch.no_grad()
def generate(
    model: PasswordModel,
    vocab: "CharVocab | SegmentVocab",
    max_guesses: int,
    min_len: int,
    max_len: int,
    top_next: int,
    min_next_prob: float,
    min_prob: float,
    max_expanded_nodes: int,
    allow_unk: bool,
    progress_every: int,
) -> tuple[list[tuple[str, float]], int]:
    """Best-first generation over sequence probability.

    In segment mode the heap tracks cumulative *character* length so that
    --min-len / --max-len correctly bound the decoded password, not the
    number of segment tokens.
    """

    forbidden = {vocab.pad_id, vocab.bos_id}
    if not allow_unk:
        forbidden.add(vocab.unk_id)

    # Heap entries: (neg_logp, prefix_token_ids, decoded_char_len)
    heap: list[tuple[float, tuple[int, ...], int]] = [(-0.0, (vocab.bos_id,), 0)]
    results: list[tuple[str, float]] = []
    expanded_nodes = 0

    min_log_prob = math.log(min_prob) if min_prob > 0 else None

    while heap and len(results) < max_guesses:
        neg_logp, prefix, char_len = heapq.heappop(heap)
        logp = -neg_logp
        last_token = prefix[-1]

        if last_token == vocab.eos_id:
            if min_len <= char_len <= max_len:
                password = vocab.decode_password(prefix[1:-1])
                results.append((password, math.exp(logp)))
            continue

        if char_len >= max_len:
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

            token_len = vocab.token_char_len(token_id)
            new_char_len = char_len + token_len

            if token_id == vocab.eos_id and char_len < min_len:
                continue

            # Don't queue tokens that would push past max_len (EOS adds 0 chars so it's always allowed).
            if token_id != vocab.eos_id and new_char_len > max_len:
                continue

            child_logp = logp + token_logp
            if min_log_prob is not None and child_logp < min_log_prob:
                continue

            heapq.heappush(heap, (-child_logp, prefix + (token_id,), new_char_len))

        expanded_nodes += 1
        if max_expanded_nodes > 0 and expanded_nodes >= max_expanded_nodes:
            write_status(f"stopping early at expanded_nodes={expanded_nodes}", newline=True)
            break

        if progress_every > 0 and expanded_nodes % progress_every == 0:
            write_status(
                f"expanded_nodes={expanded_nodes:,} queued_nodes={len(heap):,} guesses={len(results):,}"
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

    print("Generating guesses")
    rows, expanded_nodes = generate(
        model=model,
        vocab=vocab,
        max_guesses=args.max_guesses,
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

    write_status(
        f"Wrote guesses={len(rows):,} expanded_nodes={expanded_nodes:,} output={args.output}",
        newline=True,
    )


if __name__ == "__main__":
    main()
