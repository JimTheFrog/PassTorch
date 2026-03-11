#!/usr/bin/env python
# Score a password against a training checkpoint or inference model.
# Updated 2026-03-10. (c) Jim Taylor. MIT License. Non-vibe coding assistance from GPT-5.4.

# Notes:
#   Trained model for pwnedtop100k is 1,511,264 bytes vs 831,914 bytes for the password list
#   Larger password sets do not usually make the model much larger
# Settings that change model size:
#   hidden_dim in train.py (line 41): biggest lever
#   embedding_dim in train.py (line 40)
#   num_layers in train.py (line 42)
#   min_char_freq in train.py (line 47): can shrink vocab a bit
# No material change to model size:
#   number of epochs (this mostly affects training time)
#   batch size
#   learning rate
#   number of training passwords, except indirectly via vocab size
# A model could be much smaller. Roughly:
#   current 64/256: about 376k params
#   32/128: about 106k params
#   32/64: about 39k params


from __future__ import annotations

import argparse
import json
import math

import torch

from common import CharLSTMModel, CharVocab, load_model_artifact, resolve_device


# Internal test harness. Set TEST to true to use
TEST = False
def test_args() -> argparse.Namespace:
    return argparse.Namespace(
        model="pwnedtop100k.infer.pt",
        passwords=[
            "password",
            "12345",
            "correcthorsebatterystaple",
            "p@ssw0rd",
            "this is a passphrase",
            "1234567890123456789012345678901234567890",
            "randompw~bld9K%nq"
        ],
        min_len=1,
        max_len=30,
        top_next=32,
        min_next_prob=1e-9,
        min_prob=0.0,
        allow_unk=False,
        device="auto",
        json=False,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compute password probability and membership check under "
            "generate.py pruning constraints."
        )
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Path to a training checkpoint or inference model.",
    )
    parser.add_argument("--password", required=True, help="Password to score.")
    parser.add_argument("--min-len", type=int, default=1)
    parser.add_argument("--max-len", type=int, default=30)
    parser.add_argument("--top-next", type=int, default=32, help="Require each next token to be inside generate.py's top-N expansion set.")
    parser.add_argument("--min-next-prob", type=float, default=1e-9, help="Require each next-token probability to be at least this threshold.")
    parser.add_argument("--min-prob", type=float, default=0.0, help="Require cumulative probability to stay above this threshold.")
    parser.add_argument("--allow-unk", action="store_true", help="Match generate.py's allow-unk switch for path checks.")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, ...")
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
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
def score_password(
    model: CharLSTMModel,
    vocab: CharVocab,
    password: str,
    min_len: int,
    max_len: int,
    top_next: int,
    min_next_prob: float,
    min_prob: float,
    allow_unk: bool,
) -> dict:
    membership_reasons: list[str] = []

    def add_reason(reason: str) -> None:
        if reason not in membership_reasons:
            membership_reasons.append(reason)

    password_len = len(password)
    if password_len < min_len:
        add_reason(f"password length {password_len} < min_len {min_len}")
    if password_len > max_len:
        add_reason(f"password length {password_len} > max_len {max_len}")

    oov_chars = sorted({ch for ch in password if ch not in vocab.stoi})
    if oov_chars:
        add_reason("password contains characters outside training vocabulary")

    forbidden = {vocab.pad_id, vocab.bos_id}
    if not allow_unk:
        forbidden.add(vocab.unk_id)

    token_ids = [vocab.stoi.get(ch, vocab.unk_id) for ch in password]

    min_log_prob = math.log(min_prob) if min_prob > 0 else None

    prefix = (vocab.bos_id,)
    cumulative_logp = 0.0

    for step_index, token_id in enumerate(token_ids + [vocab.eos_id], start=1):
        prefix_char_len = len(prefix) - 1

        # Match generate.py behavior: nodes with prefix_char_len >= max_len are not expanded.
        if prefix[-1] != vocab.eos_id and prefix_char_len >= max_len:
            add_reason(
                f"prefix length reached max_len={max_len} before completing the password path"
            )

        log_probs = model.next_token_log_probs(prefix)
        token_logp = float(log_probs[token_id].item())
        token_prob = math.exp(token_logp)
        cumulative_logp += token_logp

        if token_id in forbidden:
            add_reason(
                f"step {step_index} token id {token_id} is forbidden by allow_unk/pad/bos rules"
            )

        if top_next > 0 and top_next < log_probs.numel():
            _, indices = torch.sort(log_probs, descending=True)
            if token_id not in indices[:top_next].tolist():
                add_reason(f"step {step_index} token is outside top_next={top_next}")

        if token_prob < min_next_prob:
            add_reason(
                f"step {step_index} next-token probability {token_prob:.3e} < min_next_prob {min_next_prob:.3e}"
            )

        if min_log_prob is not None and cumulative_logp < min_log_prob:
            add_reason(
                f"step {step_index} cumulative probability {math.exp(cumulative_logp):.3e} < min_prob {min_prob:.3e}"
            )

        if token_id == vocab.eos_id and prefix_char_len < min_len:
            add_reason(f"EOS arrives at length {prefix_char_len} < min_len {min_len}")

        prefix = prefix + (token_id,)

    tokenized_probability = math.exp(cumulative_logp)
    exact_probability = 0.0 if oov_chars else tokenized_probability

    return {
        "password": password,
        "membership": len(membership_reasons) == 0,
        "membership_reasons": membership_reasons,
        "exact_probability": exact_probability,
        "exact_log_probability": None if oov_chars else cumulative_logp,
        "tokenized_probability": tokenized_probability,
        "tokenized_log_probability": cumulative_logp,
        "contains_oov_chars": bool(oov_chars),
        "oov_chars": oov_chars,
        "settings": {
            "min_len": min_len,
            "max_len": max_len,
            "top_next": top_next,
            "min_next_prob": min_next_prob,
            "min_prob": min_prob,
            "allow_unk": allow_unk,
        },
    }


def escape_text(value: str) -> str:
    return value.encode("unicode_escape").decode("ascii")


def print_result(result: dict) -> None:
    print(f"password={escape_text(result['password'])}")
    print(f"membership={result['membership']}")
    print(f"exact_probability={result['exact_probability']:.17g}")
    print(f"tokenized_probability={result['tokenized_probability']:.17g}")

    if result["membership_reasons"]:
        print("membership_reasons=")
        for reason in result["membership_reasons"]:
            print(f"- {reason}")

    if result["contains_oov_chars"]:
        escaped_chars = "".join(escape_text(ch) for ch in result["oov_chars"])
        print(f"oov_chars={escaped_chars}")


def print_test_result(result: dict) -> None:
    print(
        [
            escape_text(result["password"]),
            result["membership"],
            result["exact_probability"],
#            result["tokenized_probability"],
#            result["membership_reasons"],
#            [escape_text(ch) for ch in result["oov_chars"]],
        ]
    )


def main() -> None:
    args = test_args() if TEST else parse_args()
    device = resolve_device(args.device)
    passwords = args.passwords if hasattr(args, "passwords") else [args.password]

    model, vocab = load_model(args.model, device=device)
    results = [
        score_password(
            model=model,
            vocab=vocab,
            password=password,
            min_len=args.min_len,
            max_len=args.max_len,
            top_next=args.top_next,
            min_next_prob=args.min_next_prob,
            min_prob=args.min_prob,
            allow_unk=args.allow_unk,
        )
        for password in passwords
    ]

    if args.json:
        payload = results if len(results) > 1 else results[0]
        print(json.dumps(payload, ensure_ascii=True, sort_keys=True))
        return

    if TEST:
        print('Password / Found / Probability')
        for result in results:
            print_test_result(result)
        return

    for index, result in enumerate(results):
        if index:
            print()
        print_result(result)


if __name__ == "__main__":
    main()
