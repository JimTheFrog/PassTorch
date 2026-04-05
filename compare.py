#!/usr/bin/env python
"""
compare.py: Compare the accuracy of guesses from generate.py and scoring from score.py
across two or more trained models, using a password input file.

Updated 2026-03-25. (c) Jim Taylor. Created 2026-03-13. MIT License. Coding assistance from multiple AIs.

- Passwords are read line-by-line, no deduplication.
- Each model is loaded once and reused for both generation and scoring.

Summary Table Columns (calculated per model):
    Guess%   - Percentage of passwords in the input file that were present in the model's generated guesses
    Score%    - Percentage of passwords for which the model assigned nonzero probability (membership)
    MeanProb   - Arithmetic mean of the probability assigned to each password
    GeoMean    - Geometric mean of the probability assigned to each password (ignores zero-probability cases)

Usage:
    python compare.py --password-file passwords.txt

Edit the MODEL_PATHS and generation/scoring parameters as needed.
"""

import sys
import time
import datetime
import argparse
from pathlib import Path
import math
from collections import defaultdict, Counter

import generate
import score

# ==== CONFIGURATION ====
# TEST_PASSWORD_FILE = "smoke_passwords.txt"
TEST_PASSWORD_FILE = r"C:\Docs\Password\PwnedPasswordsTop100k_clean.txt"
TEST_MODEL_PATHS = [
#    "smoke.infer.pt",
#    "smoke_seg.infer.pt",
     r"C:\Docs\Password\Top29MProb_seg_infer.pt",
     r"C:\Docs\Password\Top29MProb_char_infer.pt",
     r"C:\Docs\Password\Top29MProb_xfrm_seg_infer.pt",
     r"C:\Docs\Password\Top29MProb_xfrm_char_infer.pt"
]

# Guess-generation parameters (edit as needed)
GUESS_PARAMS = dict(
    max_guesses=150_000,  # Number of guesses to generate
#    max_guesses=5,   # debug
    min_len=4,
    max_len=30,
    top_next=32,
    min_next_prob=1e-9,
    min_prob=0.0,
    max_expanded_nodes=2_000_000,
    allow_unk=False,
    device="auto",
    progress_every=10_000,
)

# Scoring parameters (edit as needed)
# Keep these reasonably close to GUESS_PARAMS so "matched" and "membership" stay comparable.
# It's fine for scoring to be a bit looser, since guessing is about the most
# probable set of generated passwords, while scoring is about whether the model could produce
# the password under the scoring constraints.
SCORE_PARAMS = dict(
    batch_size=1024,    # Increase for faster scoring if enough RAM (or GPU memory), otherwise reduce
    min_len=GUESS_PARAMS['min_len'],
    max_len=GUESS_PARAMS['max_len'],
    top_next=128,   # Needs to be looser than guessing to avoid false negatives on membership
    min_next_prob=GUESS_PARAMS['min_next_prob'],
    min_prob=GUESS_PARAMS['min_prob'],
    allow_unk=GUESS_PARAMS['allow_unk'],
)


# ======================

_STATUS_WIDTH = 0

def parse_args():
    p = argparse.ArgumentParser(description="Compare model guesses and scores on a password file (streaming mode only)")
    p.add_argument("--password-file", help="Input file: one password per line")
    p.add_argument("--model", nargs="+", help="Model file(s) to compare.")
    return p.parse_args()

def f_hms(seconds):
    seconds = int(seconds)
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    return f"{h:02}:{m:02}:{s:02}"

def print_progress(line, end="\r"):
    global _STATUS_WIDTH
    _STATUS_WIDTH = max(_STATUS_WIDTH, len(line))
    sys.stdout.write(line.ljust(_STATUS_WIDTH) + end)
    sys.stdout.flush()

def finalize_progress(line):
    global _STATUS_WIDTH
    _STATUS_WIDTH = max(_STATUS_WIDTH, len(line))
    print(line.ljust(_STATUS_WIDTH))
    _STATUS_WIDTH = 0

def derive_logfile_name(pwfile):
    name = pwfile.name
    if name.endswith('.txt'):
        name = name[:-4]
    name = name.replace('_clean', '')
    return str(pwfile.parent / (name + '_compare.log'))

def reset_log(log_path):
    with open(log_path, 'w', encoding='utf-8'):
        pass

def log_write(log_path, line):
    with open(log_path, 'a', encoding='utf-8') as logf:
        logf.write(line + '\n')

def log_timestamped_section(log_path, title):
    ts = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    with open(log_path, 'a', encoding='utf-8') as logf:
        logf.write(f"\n[{ts}] {title}\n")

def membership_reason_text(result):
    reasons = result.get('membership_reasons')
    if reasons:
        return " | ".join(str(reason) for reason in reasons)
    reason = result.get('reason')
    if reason:
        return str(reason)
    return 'unknown'

def process_batch_results(batch, results, guess_dict, total, matched, score_membership, sum_exact_prob, sum_tokenized_prob, sum_exact_prob_log, sum_tokenized_prob_log, log_count, idx, models_len, batch_count, log_path=None):
    for i, result in enumerate(results):
        total += 1
        if batch[i] in guess_dict:
            matched += 1
        else:
            if log_path:
                log_write(log_path, f"no_guess\t{batch[i]}")
        if result['membership']:
            score_membership += 1
        else:
            if log_path:
                reason = membership_reason_text(result)
                log_write(log_path, f"no_score\t{batch[i]}\t{reason}")
        sum_exact_prob += result['exact_probability']
        sum_tokenized_prob += result['tokenized_probability']
        if result['exact_probability'] > 0:
            sum_exact_prob_log += math.log(result['exact_probability'])
            log_count += 1
        if result['tokenized_probability'] > 0:
            sum_tokenized_prob_log += math.log(result['tokenized_probability'])
    # Print status every 5 batches
    if batch_count % 5 == 1:
        print_progress(f"[{idx+1}/{models_len}] Processed {batch_count:,} batches, {total:,} passwords...")
    return total, matched, score_membership, sum_exact_prob, sum_tokenized_prob, sum_exact_prob_log, sum_tokenized_prob_log, log_count


def main():

    args = parse_args()

    # Determine password file and model list
    if args.password_file:
        pwfile = Path(args.password_file)
    else:
        pwfile = Path(TEST_PASSWORD_FILE)

    if args.model:
        model_paths = list(args.model)
    else:
        model_paths = list(TEST_MODEL_PATHS)

    if not pwfile.exists():
        print(f"Password file not found: {pwfile}", file=sys.stderr)
        sys.exit(1)

    # Preload all models
    print(f"Loading {len(model_paths)} model(s)...")
    models = []
    device = generate.resolve_device(GUESS_PARAMS['device'])
    print(f"Device: {device}")
    for model_path in model_paths:
        try:
            model, vocab = generate.load_model(model_path, device)
            models.append((model_path, model, vocab))
        except Exception as e:
            print(f"Failed to load model {model_path}: {e}", file=sys.stderr)
            models.append((model_path, None, None))

    # Generate guesses for each model
    # Status output will come from the generate function, which is called once per model.
    gen_results = {}
    print(f"----- Generating guesses for {len(models)} model(s)...")
    log_path = derive_logfile_name(pwfile)
    reset_log(log_path)
    for idx, (model_path, model, vocab) in enumerate(models):
        if model is None:
            continue
        t0 = time.time()
        print(f"[{idx+1}/{len(models)}] Generating guesses for {model_path} ... ")
        guesses, expanded_nodes = generate.generate(
            model=model,
            vocab=vocab,
            max_guesses=GUESS_PARAMS['max_guesses'],
            min_len=GUESS_PARAMS['min_len'],
            max_len=GUESS_PARAMS['max_len'],
            top_next=GUESS_PARAMS['top_next'],
            min_next_prob=GUESS_PARAMS['min_next_prob'],
            min_prob=GUESS_PARAMS['min_prob'],
            max_expanded_nodes=GUESS_PARAMS['max_expanded_nodes'],
            allow_unk=GUESS_PARAMS['allow_unk'],
            progress_every=GUESS_PARAMS['progress_every'],
        )
        guess_dict = {pw: (i, prob) for i, (pw, prob) in enumerate(guesses)}
        elapsed = time.time() - t0
        generate.write_status(
            f"[{idx+1}/{len(models)}] Generated {len(guesses):,} guesses in {f_hms(elapsed)} (expanded_nodes={expanded_nodes:,}) for {model_path}",
            newline=True,
        )
        gen_results[model_path] = dict(guesses=guess_dict, expanded_nodes=expanded_nodes, elapsed=elapsed)

    # Score passwords for each model (streaming input)
    print(f"----- Scoring passwords for {len(models)} model(s)...")
    summary = []
    for idx, (model_path, model, vocab) in enumerate(models):
        if model is None:
            continue
        t0 = time.time()
        total = 0
        matched = 0
        score_membership = 0
        sum_exact_prob = 0.0
        sum_tokenized_prob = 0.0
        sum_exact_prob_log = 0.0
        sum_tokenized_prob_log = 0.0
        log_count = 0
        guess_dict = gen_results[model_path]['guesses']
        print(f"[{idx+1}/{len(models)}] Scoring passwords for {model_path} ... ")
        log_timestamped_section(log_path, f"compare.py model: {model_path} vs password file: {pwfile}")
        batch = []
        batch_count = 0
        with pwfile.open("r", encoding="utf-8") as f:
            for line in f:
                password = line.rstrip("\n\r")
                batch.append(password)
                if len(batch) == SCORE_PARAMS['batch_size']:
                    batch_count += 1
                    results = score.batch_score_passwords(
                        model=model,
                        vocab=vocab,
                        passwords=batch,
                        min_len=SCORE_PARAMS['min_len'],
                        max_len=SCORE_PARAMS['max_len'],
                        top_next=SCORE_PARAMS['top_next'],
                        min_next_prob=SCORE_PARAMS['min_next_prob'],
                        min_prob=SCORE_PARAMS['min_prob'],
                        allow_unk=SCORE_PARAMS['allow_unk'],
                    )
                    total, matched, score_membership, sum_exact_prob, sum_tokenized_prob, sum_exact_prob_log, sum_tokenized_prob_log, log_count = process_batch_results(
                        batch, results, guess_dict, total, matched, score_membership, sum_exact_prob, sum_tokenized_prob, sum_exact_prob_log, sum_tokenized_prob_log, log_count, idx, len(models), batch_count, log_path
                    )
                    batch = []
            # Process any remaining passwords in the last batch
            if batch:
                batch_count += 1
                results = score.batch_score_passwords(
                    model=model,
                    vocab=vocab,
                    passwords=batch,
                    min_len=SCORE_PARAMS['min_len'],
                    max_len=SCORE_PARAMS['max_len'],
                    top_next=SCORE_PARAMS['top_next'],
                    min_next_prob=SCORE_PARAMS['min_next_prob'],
                    min_prob=SCORE_PARAMS['min_prob'],
                    allow_unk=SCORE_PARAMS['allow_unk'],
                )
                total, matched, score_membership, sum_exact_prob, sum_tokenized_prob, sum_exact_prob_log, sum_tokenized_prob_log, log_count = process_batch_results(
                    batch, results, guess_dict, total, matched, score_membership, sum_exact_prob, sum_tokenized_prob, sum_exact_prob_log, sum_tokenized_prob_log, log_count, idx, len(models), batch_count, log_path
                )

        elapsed = time.time() - t0
        finalize_progress(f"[{idx+1}/{len(models)}] Scored {total} passwords in {f_hms(elapsed)} for {model_path} | matched={matched} | membership={score_membership}")
        summary.append(dict(
            model=model_path,
            guesses=len(guess_dict),
            matched=matched,
            membership=score_membership,
            total=total,
            match_pct=matched/total*100 if total else 0.0,
            membership_pct=score_membership/total*100 if total else 0.0,
            mean_exact_prob=sum_exact_prob/total if total else 0.0,
            mean_tokenized_prob=sum_tokenized_prob/total if total else 0.0,
            geo_mean_exact_prob=math.exp(sum_exact_prob_log/log_count) if log_count else 0.0,
            geo_mean_tokenized_prob=math.exp(sum_tokenized_prob_log/log_count) if log_count else 0.0,
            elapsed=elapsed,
        ))

    # Print summary table
    def left_trunc(s, width):
        s = str(s)
        return s[-width:] if len(s) > width else s

    print(f"\n{'Model':40} {'Guess%':>8} {'Score%':>8} {'MeanProb':>10} {'GeoMean':>10} {'Passwords':>10} {'Time':>10}")
    for row in summary:
        print(f"{left_trunc(row['model'], 40):40} {row['match_pct']:8.2f} {row['membership_pct']:8.2f} {row['mean_exact_prob']:10.3g} {row['geo_mean_exact_prob']:10.3g} {row['total']:10d} {f_hms(row['elapsed']):>10}")

if __name__ == "__main__":
    main()
