#!/usr/bin/env python
"""
Report on a PassTorch training checkpoint or inference model.
Updated 2026-03-25. (c) Jim Taylor. Created 2026-02-23. MIT License. Coding assistance from multiple AIs.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from common import load_model_artifact, model_type_from_payload, resolve_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Print key information from a PassTorch checkpoint.",
    )
    parser.add_argument(
        "checkpoint",
        help="Path to a training checkpoint or inference model.",
    )
    return parser.parse_args()


def format_value(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.6g}"
    if isinstance(value, (list, tuple)):
        if len(value) <= 8:
            return repr(value)
        return f"{type(value).__name__}(len={len(value)})"
    if isinstance(value, dict):
        return f"dict(keys={len(value)})"
    return str(value)


def model_param_count(model_state_dict: dict[str, Any] | None) -> int | None:
    if not isinstance(model_state_dict, dict):
        return None

    total = 0
    for tensor in model_state_dict.values():
        numel = getattr(tensor, "numel", None)
        if callable(numel):
            total += int(numel())
    return total


def detect_checkpoint_type(payload: dict[str, Any]) -> str:
    if "optimizer_state_dict" in payload:
        return "training checkpoint"
    return "inference checkpoint"


def detect_optimizer_name(payload: dict[str, Any]) -> str | None:
    if "optimizer_state_dict" not in payload:
        return None

    # Current PassTorch training checkpoints are written by train.py using Adam.
    return "Adam"


def print_section(title: str) -> None:
    print(title)


def print_mapping(mapping: dict[str, Any], *, indent: str = "  ") -> None:
    for key in sorted(mapping):
        print(f"{indent}{key}: {format_value(mapping[key])}")


def powershell_quote(value: Any) -> str:
    text = str(value)
    if not text:
        return "''"
    if all(ch.isalnum() or ch in "._-/:\\%" for ch in text):
        return text
    return "'" + text.replace("'", "''") + "'"


def build_train_command(
    train_hparams: dict[str, Any],
    *,
    model_type: str,
    vocab_type: str,
    checkpoint_path: Path,
) -> str | None:
    if not train_hparams:
        return None

    filtered_hparams = dict(train_hparams)
    filtered_hparams.setdefault("checkpoint", str(checkpoint_path))
    filtered_hparams.setdefault("model_type", model_type)
    if model_type == "lstm":
        for key in ("d_model", "nhead", "dim_feedforward", "max_seq_len"):
            filtered_hparams.pop(key, None)
    elif model_type == "transformer":
        for key in ("embedding_dim", "hidden_dim"):
            filtered_hparams.pop(key, None)

    if vocab_type != "segment":
        for key in ("segment_rules", "max_seg_len", "min_seg_freq"):
            filtered_hparams.pop(key, None)
    else:
        filtered_hparams.pop("min_char_freq", None)

    arg_order = [   # curated (more logically organized) order for parameters; iteration loop allows future args to be added to train.py
        "train_file",
        "format",
        "max_input_lines",
        "checkpoint",
        "model_type",
        "epochs",
        "batch_size",
        "learning_rate",
        "embedding_dim",
        "hidden_dim",
        "d_model",
        "num_layers",
        "nhead",
        "dim_feedforward",
        "max_seq_len",
        "dropout",
        "grad_clip",
        "min_len",
        "max_len",
        "min_char_freq",
        "segment_rules",
        "max_seg_len",
        "min_seg_freq",
        "val_split",
        "patience",
        "min_delta",
        "seed",
        "device",
        "num_workers",
    ]

    parts = ["python train.py"]
    seen: set[str] = set()

    for key in arg_order + sorted(filtered_hparams):
        if key in seen or key not in filtered_hparams:
            continue
        seen.add(key)

        value = filtered_hparams[key]
        if value is None or value is False:
            continue

        flag = "--" + key.replace("_", "-")
        if value is True:
            parts.append(flag)
        else:
            parts.append(f"{flag} {powershell_quote(value)}")

    return " ".join(parts)


def main() -> None:
    args = parse_args()
    device = resolve_device("auto")
    checkpoint_path = Path(args.checkpoint)

    payload = load_model_artifact(str(checkpoint_path), device=device)

    checkpoint_type = detect_checkpoint_type(payload)
    vocab = payload.get("vocab", {})
    vocab_itos = vocab.get("itos", []) if isinstance(vocab, dict) else []
    model_type = model_type_from_payload(payload)
    model_hparams = payload.get("model_hparams", {})
    train_hparams = payload.get("train_hparams", {})
    metrics = payload.get("metrics", {})

    print_section("Checkpoint")
    print(f"  path: {checkpoint_path}")
    print(f"  type: {checkpoint_type}")
    optimizer_name = detect_optimizer_name(payload)
    if optimizer_name is not None:
        print(f"  optimizer: {optimizer_name}")

    print_section("Model")
    print(f"  model_type: {model_type}")
    param_count = model_param_count(payload.get("model_state_dict"))
    if param_count is not None:
        print(f"  parameter_count: {param_count:,}")
    if model_hparams:
        print("  hyperparameters:")
        print_mapping(model_hparams, indent="    ")
    else:
        print("  hyperparameters: <missing>")

    if payload.get("vocab_type", "character") == "segment" and isinstance(vocab, dict):
        rules_data = vocab.get("rules_data", [])
        enabled_rules = sum(1 for rule in rules_data if rule.get("enabled", True))
        print_section("Segmentation")
        print(f"  vocab_type: {payload.get('vocab_type', 'character')}")
        print(f"  vocab_elements: {len(vocab_itos):,}")
        print(f"  max_seg_len: {vocab.get('max_seg_len', '<missing>')}")
        print(f"  total_rules: {len(rules_data):,}")
        print(f"  enabled_rules: {enabled_rules:,}")
    else:
        print_section("Vocabulary")
        print(f"  vocab_type: {payload.get('vocab_type', 'character')}")
        print(f"  vocab_elements: {len(vocab_itos):,}")

    print_section("Training")
    epoch = payload.get("epoch")
    if epoch is not None:
        print(f"  epoch: {epoch}")
    else:
        print("  epoch: <not present>")

    if "best_epoch" in payload:
        print(f"  best_epoch: {payload['best_epoch']}")
    if "best_score" in payload:
        print(f"  best_score: {format_value(payload['best_score'])}")

    if metrics:
        if "train_loss" in metrics:
            print(f"  train_loss: {format_value(metrics['train_loss'])}")
        if "val_loss" in metrics:
            print(f"  val_loss: {format_value(metrics['val_loss'])}")
    else:
        print("  train_loss: <not present>")
        print("  val_loss: <not present>")

    if train_hparams:
        train_hparams = {
            key: value
            for key, value in train_hparams.items()
            if key not in {"training_checkpoint"}
        }

    if train_hparams:
        print("  parameters:")
        print_mapping(train_hparams, indent="    ")
    else:
        print("  parameters: <not present>")

    train_command = build_train_command(
        train_hparams,
        model_type=model_type,
        vocab_type=payload.get("vocab_type", "character"),
        checkpoint_path=checkpoint_path,
    )
    if train_command is not None:
        print_section("Reconstructed command line")
        print(f"  {train_command}")


if __name__ == "__main__":
    main()
