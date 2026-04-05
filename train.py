#!/usr/bin/env python
"""
Train a PyTorch neural network password model using LSTM or transformer architectures.
See README.md for more details and usage instructions.
Updated 2026-03-25. (c) Jim Taylor. Created 2026-02-23. MIT License. Coding assistance from multiple AIs.
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from functools import partial
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader

from common import (
    CharVocab,
    PasswordDataset,
    PasswordModel,
    SegmentVocab,
    build_model,
    collate_batch,
    load_password_records,
    load_rules,
    load_model_artifact,
    model_type_from_payload,
    resolve_device,
    save_model_artifact,
    set_seed,
)

PROGRESS_UPDATES_PER_EPOCH = 20
STATUS_LINE_WIDTH = 80


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a PyTorch password model.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,)   # show default values in help message
    parser.add_argument("--train-file", default=None, help="Training file path.")
    parser.add_argument("--format", default="list", choices=["list", "tsv"], help="Input format: one-password-per-line or tab separated with optional weight.")
    parser.add_argument("--checkpoint", required=True, 
        help="Output path for the training checkpoint. If already exists, training resumes with saved settings, and runs the requested additional --epochs.")
    parser.add_argument("--model-type", default="lstm", choices=["lstm", "transformer"], help="Model architecture to train.")
    parser.add_argument("--epochs", type=int, default=30, help="Number of epochs to train.")
    parser.add_argument("--batch-size", type=int, default=512, help="Batch size for training and validation.")
    parser.add_argument("--learning-rate", type=float, default=1e-3, help="Adam learning rate.")
    parser.add_argument("--num-layers", type=int, default=2, help="Number of stacked model layers.")
    parser.add_argument("--embedding-dim", type=int, default=96, help="Embedding dimension for LSTM token vectors.")
    parser.add_argument("--hidden-dim", type=int, default=128, help="Hidden-state size of the LSTM.")
    parser.add_argument("--d-model", type=int, default=96, help="Embedding and hidden size for transformer.")
    parser.add_argument("--nhead", type=int, default=4, help="Number of transformer attention heads.")
    parser.add_argument("--dim-feedforward", type=int, default=384, help="Transformer feedforward layer width.")
    parser.add_argument("--max-seq-len", type=int, default=None, help="Maximum transformer input length in tokens. Defaults to the observed max sequence length.")
    parser.add_argument("--dropout", type=float, default=0.0, help="Dropout applied between model layers.")
    parser.add_argument("--grad-clip", type=float, default=1.0, help="Maximum gradient norm for clipping.")
    parser.add_argument("--min-len", type=int, default=6, help="Minimum input password length to keep.")
    parser.add_argument("--max-len", type=int, default=30, help="Maximum input password length to keep.")
    parser.add_argument("--min-char-freq", type=int, default=1, help="Minimum character frequency for character vocab.")
    parser.add_argument("--segment-rules", default=None, help="Path to segment rules JSON. If provided, segment mode is used; otherwise character mode.")
    parser.add_argument("--max-seg-len", type=int, default=None, help="Override max segment length from rules file.")
    parser.add_argument("--min-seg-freq", type=int, default=15, help="Minimum corpus frequency for a segment to enter the vocabulary.")
    parser.add_argument("--val-split", type=float, default=0.05, help="Fraction of records reserved for validation.")
    parser.add_argument("--patience", type=int, default=None,
        help="Enable early stopping with this many epochs of no validation improvement. Common values are 3, 5, or 10.")
    parser.add_argument("--min-delta", type=float, default=None, 
        help="Minimum validation loss decrease required to reset patience (if present). Common values are 1e-4 or 0.001. Omit to use 0.001 with --patience.")
    parser.add_argument("--max-input-lines", type=int, default=None, 
        help="Maximum number of input lines to load from training file. Limits vocabulary size and training set.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for shuffling and training.")
    parser.add_argument("--device", default="auto", help="Device to train on: auto, cpu, cuda, cuda:0, ...")
    parser.add_argument("--num-workers", type=int, default=0, help="Number of DataLoader parallel subprocesses.")
    return parser.parse_args()


def apply_resume_settings(args: argparse.Namespace, payload: dict) -> None:
    saved_train_hparams = payload.get("train_hparams", {})
    saved_model_hparams = payload.get("model_hparams", {})

    # Keep the current command's checkpoint path, device choice, and additional epoch count.
    ignored_train_keys = {"checkpoint", "training_checkpoint", "device", "epochs"}

    for key, value in saved_train_hparams.items():
        if key in ignored_train_keys:
            continue
        if hasattr(args, key):
            setattr(args, key, value)

    model_to_arg = {
        "embedding_dim": "embedding_dim",
        "hidden_dim": "hidden_dim",
        "d_model": "d_model",
        "num_layers": "num_layers",
        "nhead": "nhead",
        "dim_feedforward": "dim_feedforward",
        "max_seq_len": "max_seq_len",
        "dropout": "dropout",
    }
    for model_key, arg_key in model_to_arg.items():
        if model_key in saved_model_hparams:
            setattr(args, arg_key, saved_model_hparams[model_key])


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
    model: PasswordModel,
    loader: DataLoader,
    criterion: nn.CrossEntropyLoss,
    optimizer: Adam | None,
    pad_id: int,
    device: torch.device,
    grad_clip: float,
    epoch: int | None = None,
    phase: str | None = None,
) -> float:
    is_train = optimizer is not None
    model.train(is_train)

    loss_total = 0.0
    token_weight_total = 0.0
    total_batches = len(loader)
    progress_every = max(total_batches // PROGRESS_UPDATES_PER_EPOCH, 1)
    epoch_t0 = time.monotonic()

    for batch_idx, (x, y, lengths, weights) in enumerate(loader, start=1):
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

        if batch_idx % progress_every == 0:
            elapsed_epoch = time.monotonic() - epoch_t0
            avg_per_batch = elapsed_epoch / max(batch_idx, 1)
            remaining_batches = total_batches - batch_idx
            est_remaining = _format_hms(avg_per_batch * remaining_batches)
            percent = 100.0 * batch_idx / max(total_batches, 1)
            epoch_part = f"epoch={epoch} " if epoch is not None else ""
            phase_part = f"{phase} " if phase else ""
            status(
                f"{epoch_part}{phase_part}progress={batch_idx}/{total_batches} ({percent:.0f}%) "
                f"est. time to complete={est_remaining}",
            )

    return loss_total / max(token_weight_total, 1.0)


def inference_model_path(training_checkpoint_path: str) -> str:
    out = Path(training_checkpoint_path)
    # Remove the usual '_train' or '_trained' suffix from the stem
    stem = out.stem.replace('_trained', '').replace('_train', '')
    if out.suffix:
        return str(out.with_name(f"{stem}_infer{out.suffix}"))
    return str(out.with_name(f"{stem}_infer"))


def _format_hms(total_seconds: float) -> str:
    secs = max(0, int(total_seconds))
    h = secs // 3600
    m = (secs % 3600) // 60
    s = secs % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def status(message: str, *, newline: bool = False) -> None:
    padded = message.ljust(STATUS_LINE_WIDTH)
    end = "\n" if newline else "\r"
    sys.stdout.write(f"{padded}{end}")
    sys.stdout.flush()


def main() -> None:
    args = parse_args()
    checkpoint_path = Path(args.checkpoint)

    device = resolve_device(args.device)
    resume_payload = None

    if checkpoint_path.exists():
        resume_payload = load_model_artifact(str(checkpoint_path), device)
        if "optimizer_state_dict" not in resume_payload:
            raise ValueError(
                f"Checkpoint {args.checkpoint} is not resumable (missing optimizer state)."
            )

        apply_resume_settings(args, resume_payload)
        print(
            f"Resuming from {args.checkpoint}; "
            "using saved checkpoint settings and ignoring other training arguments."
        )

    if args.patience is not None and args.patience < 0:
        raise ValueError("--patience must be >= 0")
    if args.min_delta is not None and args.min_delta < 0:
        raise ValueError("--min-delta must be >= 0")
    if args.min_delta is not None and args.patience is None:
        raise ValueError("--min-delta requires --patience")
    if args.nhead <= 0:
        raise ValueError("--nhead must be > 0")
    if args.dim_feedforward <= 0:
        raise ValueError("--dim-feedforward must be > 0")
    if args.max_seq_len is not None and args.max_seq_len <= 0:
        raise ValueError("--max-seq-len must be > 0")
    if args.segment_rules and not Path(args.segment_rules).is_file():
        raise FileNotFoundError(f"Segment rules file not found: {args.segment_rules}")
    if args.train_file is None:
        raise ValueError("--train-file is required when starting a new checkpoint.")

    process_t0 = time.monotonic()
    set_seed(args.seed)

    print(f"Loading records from {args.train_file}")
    records = load_password_records(
        path=args.train_file,
        fmt=args.format,
        min_len=args.min_len,
        max_len=args.max_len,
        limit=args.max_input_lines,
    )
    if not records:
        raise ValueError("No valid records were loaded.")
    
    print(f"Splitting and shuffling {len(records)} records into train/val")
    train_records, val_records = split_records(records, args.val_split, args.seed)
    if not train_records:
        raise ValueError("Training split is empty. Lower --val-split or provide more data.")

    if args.segment_rules:
        print(f"Loading segment rules from {args.segment_rules}")
        compiled_rules, rules_data, max_seg_len = load_rules(args.segment_rules)
        if args.max_seg_len is not None:
            max_seg_len = args.max_seg_len
        print(f"Building segment vocabulary (max_seg_len={max_seg_len}, min_seg_freq={args.min_seg_freq})")
        vocab: CharVocab | SegmentVocab = SegmentVocab.build(
            train_records,
            compiled_rules=compiled_rules,
            rules_data=rules_data,
            max_seg_len=max_seg_len,
            min_seg_freq=args.min_seg_freq,
        )
        vocab_type = "segment"
    else:
        print(f"Building vocabulary with min_char_freq {args.min_char_freq}")
        vocab = CharVocab.build(train_records, min_char_freq=args.min_char_freq)
        vocab_type = "character"

    if len(vocab) <= 4:
        raise ValueError("Vocabulary has no usable tokens after filtering.")

    print(f"Building datasets with {len(vocab)} vocab size")
    train_dataset = PasswordDataset(train_records, vocab)
    val_dataset = PasswordDataset(val_records, vocab) if val_records else None
    max_input_seq_len = max((sample[0].numel() - 1 for sample in train_dataset.samples), default=0)
    if val_dataset is not None:
        max_input_seq_len = max(
            max_input_seq_len,
            max((sample[0].numel() - 1 for sample in val_dataset.samples), default=0),
        )

    model_type = args.model_type
    if model_type == "transformer":
        if args.d_model % args.nhead != 0:
            raise ValueError("--d-model must be divisible by --nhead")
        if args.max_seq_len is None:
            args.max_seq_len = max(args.max_len + 1, max_input_seq_len)
        if args.max_seq_len < max_input_seq_len:
            raise ValueError(
                f"--max-seq-len={args.max_seq_len} is too small for the observed input length "
                f"of {max_input_seq_len} tokens."
            )
        model_hparams = {
            "d_model": args.d_model,
            "num_layers": args.num_layers,
            "nhead": args.nhead,
            "dim_feedforward": args.dim_feedforward,
            "max_seq_len": args.max_seq_len,
            "dropout": args.dropout,
            "pad_id": vocab.pad_id,
        }
    else:
        model_hparams = {
            "embedding_dim": args.embedding_dim,
            "hidden_dim": args.hidden_dim,
            "num_layers": args.num_layers,
            "dropout": args.dropout,
            "pad_id": vocab.pad_id,
        }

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

    model = build_model(
        model_type=model_type,
        vocab_size=len(vocab),
        pad_id=vocab.pad_id,
        model_hparams=model_hparams,
    ).to(device)

    # Create the PyTorch optimizer
    #  model.parameters() = all trainable tensors in the network
    #  Adam() = adaptive gradient descent algorithm
    #  lr = args.learning_rate = step size for updates
    #  During each batch, optimizer.step() uses computed gradients to change parameters and reduce loss
    print(f"Training model with {sum(p.numel() for p in model.parameters()):,} parameters")
    optimizer = Adam(model.parameters(), lr=args.learning_rate)
    criterion = nn.CrossEntropyLoss(ignore_index=vocab.pad_id, reduction="none")

    best_score = float("inf")
    best_epoch = 0
    start_epoch = 1
    end_epoch = args.epochs

    if resume_payload is not None:
        saved_model_type = model_type_from_payload(resume_payload)
        if saved_model_type != model_type:
            raise ValueError(
                "Checkpoint/model mismatch when resuming existing model: "
                f"checkpoint uses '{saved_model_type}', rebuilt run uses '{model_type}'."
            )

        saved_vocab_type = resume_payload.get("vocab_type", "character")
        if saved_vocab_type != vocab_type:
            raise ValueError(
                "Checkpoint/tokenization mismatch when resuming existing model: "
                f"checkpoint uses '{saved_vocab_type}', rebuilt run uses '{vocab_type}'."
            )

        saved_vocab = resume_payload.get("vocab")
        current_vocab = vocab.to_dict()
        if saved_vocab != current_vocab:
            raise ValueError(
                "Checkpoint vocabulary mismatch when resuming existing model. "
                "Omit most parameters to use the same training data to rebuild the vocab. "
            )

        model.load_state_dict(resume_payload["model_state_dict"])
        optimizer.load_state_dict(resume_payload["optimizer_state_dict"])
        saved_epoch = int(resume_payload.get("epoch", 0))
        best_epoch = int(resume_payload.get("best_epoch", saved_epoch))
        best_score = float(resume_payload.get("best_score", float("inf")))
        start_epoch = saved_epoch + 1
        end_epoch = saved_epoch + args.epochs
        print(
            f"Resuming training from {args.checkpoint} at epoch {saved_epoch}; "
            f"adding {args.epochs} epoch(s) (through epoch {end_epoch})."
        )

    train_hparams = dict(vars(args))
    patience = args.patience
    min_delta = args.min_delta if args.min_delta is not None else 1e-3
    use_early_stopping = val_loader is not None and patience is not None and patience > 0
    no_improve_epochs = 0

    if patience is not None and patience > 0 and val_loader is None:
        print("Early stopping disabled because validation split is empty.")

    for epoch in range(start_epoch, end_epoch + 1):
        epoch_t0 = time.monotonic()   # time the epoch
        train_loss = run_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            pad_id=vocab.pad_id,
            device=device,
            grad_clip=args.grad_clip,
            epoch=epoch,
            phase="train",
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
                    epoch=epoch,
                    phase="val",
                )
            score = val_loss
        else:
            score = train_loss
            val_loss = None

        improved = best_score == float("inf") or score < (best_score - min_delta)
        if improved:
            best_score = score
            best_epoch = epoch
            no_improve_epochs = 0
        else:
            no_improve_epochs += 1

        payload = {
            "epoch": epoch,
            "best_epoch": best_epoch,
            "best_score": best_score,
            "model_type": model_type,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "vocab": vocab.to_dict(),
            "vocab_type": vocab_type,
            "model_hparams": model_hparams,
            "train_hparams": train_hparams,
            "metrics": {
                "train_loss": train_loss,
                "val_loss": val_loss,
            },
        }
        save_model_artifact(args.checkpoint, payload)   # always save a checkpoint after every epoch, even if not the best, to maintain state and allow resuming

        elapsed_epoch = time.monotonic() - epoch_t0
        elapsed_str = _format_hms(elapsed_epoch)

        val_loss_part = f" val_loss={val_loss:.6f}" if val_loss is not None else ""
        status(f"epoch={epoch} train_loss={train_loss:.6f}{val_loss_part}", newline=True)
        status(f"saved checkpoint={args.checkpoint}, best_epoch={best_epoch} best_score={best_score:.6f} time={elapsed_str}", newline=True)

        if improved:   # only save the inference model if this is the best checkpoint so far
            inference_payload = {
                "model_type": model_type,
                "model_state_dict": payload["model_state_dict"],
                "vocab": payload["vocab"],
                "vocab_type": vocab_type,
                "model_hparams": model_hparams,
            }
            inference_model = inference_model_path(args.checkpoint)
            save_model_artifact(inference_model, inference_payload)
        else:
            status(f"  (inference model not updated; didn't beat best score of {best_score:.6f})", newline=True)

        if use_early_stopping and no_improve_epochs >= patience:
            status(
                "stopping (per "
                f"patience={patience} min_delta={min_delta}) "
                f"epoch={epoch} best_epoch={best_epoch} best_score={best_score:.6f} ",
                newline=True,
            )
            break

    print(f"Total time: {_format_hms(time.monotonic() - process_t0)}")


if __name__ == "__main__":
    main()
