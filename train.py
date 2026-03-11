#!/usr/bin/env python
# Train a char-level PyTorch RNN password model.
# Updated 2026-03-10. (c) Jim Taylor. MIT License. Non-vibe coding assistance from GPT-5.4.

from __future__ import annotations

import argparse
import random
from functools import partial
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader

from common import (
    CharLSTMModel,
    CharVocab,
    PasswordDataset,
    collate_batch,
    load_password_records,
    resolve_device,
    save_model_artifact,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a PyTorch password model.")
    parser.add_argument("--train-file", required=True, help="Training file path.")
    parser.add_argument(
        "--format",
        default="list",
        choices=["list", "tsv"],
        help="Input format: one-password-per-line or tab separated with optional weight.",
    )
    parser.add_argument(
        "--training-checkpoint",
        required=True,
        help="Output path for the training checkpoint.",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--embedding-dim", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--min-len", type=int, default=1)
    parser.add_argument("--max-len", type=int, default=30)
    parser.add_argument("--min-char-freq", type=int, default=1)
    parser.add_argument("--val-split", type=float, default=0.05)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, ...")
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


# Break records and shuffle them to avoid bias in training
# (Records are shuffled each epoch)
def split_records(
    records: list[tuple[str, float]],
    val_split: float,
    seed: int,
) -> tuple[list[tuple[str, float]], list[tuple[str, float]]]:
    shuffled = records.copy()
    random.Random(seed).shuffle(shuffled)

    val_size = int(len(shuffled) * val_split)
    if val_size <= 0:
        return shuffled, []
    val_records = shuffled[:val_size]
    train_records = shuffled[val_size:]
    return train_records, val_records


def run_epoch(
    model: CharLSTMModel,
    loader: DataLoader,
    criterion: nn.CrossEntropyLoss,
    optimizer: Adam | None,
    pad_id: int,
    device: torch.device,
    grad_clip: float,
) -> float:
    is_train = optimizer is not None
    model.train(is_train)

    loss_total = 0.0
    token_weight_total = 0.0

    for x, y, lengths, weights in loader:
        x = x.to(device)
        y = y.to(device)
        lengths = lengths.to(device)
        weights = weights.to(device)

        logits = model(x, lengths)
        flat_loss = criterion(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        loss_matrix = flat_loss.view_as(y)

        mask = (y != pad_id).float()
        weighted_mask = mask * weights.unsqueeze(1)
        denom = weighted_mask.sum().clamp_min(1.0)
        loss = (loss_matrix * weighted_mask).sum() / denom

        if is_train:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        loss_total += (loss_matrix * weighted_mask).sum().item()
        token_weight_total += denom.item()

    return loss_total / max(token_weight_total, 1.0)


def inference_model_path(training_checkpoint_path: str) -> str:
    out = Path(training_checkpoint_path)
    if out.suffix:
        return str(out.with_name(f"{out.stem}.infer{out.suffix}"))
    return str(out.with_name(f"{out.name}.infer"))


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)

    print(f"Loading records from {args.train_file}")
    records = load_password_records(
        path=args.train_file,
        fmt=args.format,
        min_len=args.min_len,
        max_len=args.max_len,
        limit=args.limit,
    )
    if not records:
        raise ValueError("No valid records were loaded.")
    
    print(f"Splitting and shuffling {len(records)} records into train/val")
    train_records, val_records = split_records(records, args.val_split, args.seed)
    if not train_records:
        raise ValueError("Training split is empty. Lower --val-split or provide more data.")

    print(f"Building vocabulary with min_char_freq {args.min_char_freq}")
    vocab = CharVocab.build(train_records, min_char_freq=args.min_char_freq)
    if len(vocab) <= 4:
        raise ValueError("Vocabulary has no usable characters after filtering.")

    print(f"Building datasets with {len(vocab)} vocab size")
    train_dataset = PasswordDataset(train_records, vocab)
    val_dataset = PasswordDataset(val_records, vocab) if val_records else None

    collate_fn = partial(collate_batch, pad_id=vocab.pad_id)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
    )
    val_loader = (
        DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            collate_fn=collate_fn,
        )
        if val_dataset is not None
        else None
    )

    model = CharLSTMModel(
        vocab_size=len(vocab),
        pad_id=vocab.pad_id,
        embedding_dim=args.embedding_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
    ).to(device)

    # Create the PyTorch optimizer
    #  model.parameters() = all trainable tensors in the network
    #  Adam() = adaptive gradient descent algorithm
    #  lr=args.learning_rate = step size for updates
    #  During each batch, optimizer.step() uses computed gradients to change parameters and reduce loss
    print(f"Training model with {sum(p.numel() for p in model.parameters()):,} parameters")
    optimizer = Adam(model.parameters(), lr=args.learning_rate)
    criterion = nn.CrossEntropyLoss(ignore_index=vocab.pad_id, reduction="none")

    best_score = float("inf")
    best_epoch = 0

    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            pad_id=vocab.pad_id,
            device=device,
            grad_clip=args.grad_clip,
        )

        if val_loader is not None:
            with torch.no_grad():
                val_loss = run_epoch(
                    model=model,
                    loader=val_loader,
                    criterion=criterion,
                    optimizer=None,
                    pad_id=vocab.pad_id,
                    device=device,
                    grad_clip=args.grad_clip,
                )
            score = val_loss
            print(
                f"epoch={epoch} train_loss={train_loss:.6f} val_loss={val_loss:.6f}",
                flush=True,
            )
        else:
            score = train_loss
            val_loss = None
            print(f"epoch={epoch} train_loss={train_loss:.6f}", flush=True)

        if score < best_score:
            best_score = score
            best_epoch = epoch
            model_hparams = {
                "embedding_dim": args.embedding_dim,
                "hidden_dim": args.hidden_dim,
                "num_layers": args.num_layers,
                "dropout": args.dropout,
                "pad_id": vocab.pad_id,
            }
            payload = {
                "epoch": epoch,
                "best_epoch": best_epoch,
                "best_score": best_score,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "vocab": vocab.to_dict(),
                "model_hparams": model_hparams,
                "train_hparams": vars(args),
                "metrics": {
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                },
            }
            inference_payload = {
                "model_state_dict": payload["model_state_dict"],
                "vocab": payload["vocab"],
                "model_hparams": model_hparams,
            }
            inference_model = inference_model_path(args.training_checkpoint)
            save_model_artifact(args.training_checkpoint, payload)
            save_model_artifact(inference_model, inference_payload)
            print(
                f"saved training_checkpoint={args.training_checkpoint} inference_model={inference_model} best_epoch={best_epoch} best_score={best_score:.6f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
