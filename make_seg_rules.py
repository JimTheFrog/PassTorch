#!/usr/bin/env python
"""
Scan a password corpus and write a segment rules JSON file for segment mode in train.py.
Updated 2026-03-29. (c) Jim Taylor. Created 2026-02-27. MIT License. Coding assistance from multiple AIs.

Two rule sets are written to the JSON output file:
   custom  – hand-crafted patterns (year, keyboard walk, cap, alpha, ALPHA, digit, other).
             Ordered increasting by 10 after derived rules; reorder to make one "capture" a segment before another matching rule.
   derived – two classes, extracted from the corpus:
             - ngram: frequent exact substrings (e.g. 'pass', 'abc123', 'linkedin')
             - mask: frequent character-type patterns (e.g. [a-z]{4}[0-9]{3} = 4 lowercase + 3 digits)
             Both classes at order 10, sorted by frequency, since same-order rules fire in list order.
             Order 10 fires BEFORE all custom rules (lower order = processed first).
   Edit "enabled": false to disable a rule without removing it.
   Stats are printed to the console and optionally written in more detail to a TSV file with --stats-out.

Workflow:
   1. Run once to analyse a corpus and generate an initial rules file:
        python make_seg_rules.py --train-file passwords.txt --rules-out my_rules.json
        Or omit --rules-out to auto-generate the name (passwords_rules.json in this case).
   2. Open my_rules.json, review derived rules, set "enabled": false on any you want to suppress.
   3. Optionally re-run with --rules-in my_rules.json to refresh derived rules while
        preserving your hand-edited custom section:
        python make_seg_rules.py --train-file passwords.txt --rules-in my_rules.json --rules-out my_rules.json
   4. Train: python train.py --segment-rules my_rules.json ...

NOTE: ngram extraction (--max-ngram-len) is O(pw_len × N²) per password, where N is
      --max-ngram-len. At the default N=5 this is effectively linear; it only becomes
      expensive when N is raised to capture long ngrams (e.g. N=10 for 'linkedin').
      On large corpora (>1M passwords) with elevated N, you may want to disable with --max-ngram-len 1
      or throttle with --max-input-lines K. Mask extraction is O(pw_len) and always runs.

TODO: maybe add leet custom rule (e.g. mixed alpha+digit substitutions like p@ss, pr1nce)
TODO: maybe add other custom rules: dates (non-year), common repeated chars, names, domains, emoticons, etc.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

from common import compile_rules_data


# ---------------------------------------------------------------------------
# Character-type classification for mask rule extraction
# ---------------------------------------------------------------------------
# Types: l=lowercase, 
#        u=uppercase, 
#        d=digit,
#        s=symbol (33 printable ASCII non-alphanum including space),
#        x=other  (codepoints > U+009F)
#        ASCII and C1 control chars are ignored

_CHARTYPE_REGEX: dict[str, str] = {
    "l": "[a-z]",
    "u": "[A-Z]",
    "d": r"\d",
    "s": r"[\x20-\x2f\x3a-\x40\x5b-\x60\x7b-\x7e]",
    "x": r"[^\x00-\x9f]",
}

_STATS_EXPANSION_HARD_LIMIT = 100


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Scan a password corpus and write a segment rules JSON file for use with --token-mode segment in train.py.")
    parser.add_argument("--train-file", required=True, help="Password corpus to scan.")
    parser.add_argument("--format", default="list", choices=["list", "tsv"], 
        help="Input format: one-password-per-line or tab-separated with optional weight (that's currently ignored).")
    parser.add_argument("--rules-out", default=None, 
        help=("Output JSON rules file path. If omitted, defaults to <train-file-stem>_rules.json in the current directory."))
    parser.add_argument("--rules-in", default=None, 
        help=("Existing rules JSON to update. When provided the custom section is preserved and only the derived section is rebuilt from the corpus."))
    parser.add_argument("--min-seg-len", type=int, default=2, help="Minimum segment length in characters (default: 2).")
    parser.add_argument("--max-seg-len", type=int, default=5, help="Maximum segment length in characters (default: 5).")
    parser.add_argument("--min-ngram-freq", type=int, default=2,
        help="Minimum count for a derived ngram candidate. Works with --min-rel-freq; whichever threshold is higher wins.")
    parser.add_argument("--min-mask-freq", type=int, default=2,
        help="Minimum count for a derived mask candidate. Works with --min-rel-freq; whichever threshold is higher wins.")
    parser.add_argument("--min-len", type=int, default=8, help="Filter input passwords to minimum length (default: 8).")
    parser.add_argument("--max-len", type=int, default=64, help="Filter input passwords to maximum length (default: 64).")
    parser.add_argument("--max-input-lines", type=int, default=None,
        help="Read only this many passwords from the corpus (default: no limit). Useful on very large corpora.")
    parser.add_argument("--max-ngram-len", type=int, default=None,
        help=(
            "Maximum length of substrings for ngram rules "
            "(default: same as --max-seg-len). Set higher (e.g. 8-10) to capture "
            "longer ngrams like 'linkedin' or 'zxcvbn'. "
            "Set to 1 to disable ngram extraction entirely (mask extraction always runs). "
            "WARNING: ngram extraction is O(pw_len × N²) per password where N=max-ngram-len. "
            "On large corpora (>1M passwords) consider disabling or limiting input with --max-input-lines N."
        ),
    )
    parser.add_argument("--min-ngram-len", type=int, default=2,
        help=(
            "Minimum substring length for ngram derived rules (default: 2). "
            "Increase to 3 or 4 to suppress short bigrams/trigrams like 'er', 'me'."
        ),
    )
    parser.add_argument("--max-mask-parts", type=int, default=3,
        help=(
            "Maximum number of consecutive character-type runs to combine into one "
            "mask rule (default: 3). E.g. 2 produces pairs like [a-z]{4}[0-9]{3}; "
            "3 adds triples like [A-Z]{1}[a-z]{4}[0-9]{3}."
        ),
    )
    parser.add_argument("--max-ngram-rules", type=int, default=800,
        help="Maximum number of derived ngram rules to emit (default: 800).")
    parser.add_argument("--max-mask-rules", type=int, default=200,
        help="Maximum number of derived mask rules to emit (default: 200).")
    parser.add_argument("--min-rel-freq", type=float, default=0.01,
        help=(
            "Minimum relative frequency for a derived rule candidate, as a percentage "
            "of total extracted occurrences (default: 0.01%%). A candidate must account for "
            "at least this share of all occurrences within its class to qualify. Works alongside "
            "the class-specific minimum frequency (whichever gives the higher absolute count wins). "
            "Lower to get more rules on large or high-entropy corpora; raise to suppress noise."
        ),
    )
    parser.add_argument("--coverage-pct", type=float, default=None,
        help=(
            "Apply the same per-class coverage target to derived rule selection (default: off). "
            "E.g. --coverage-pct 80 keeps selecting ngram rules until they cover 80%% of ngram "
            "occurrences, and does the same independently for masks. Works alongside the "
            "class-specific rule caps (whichever limit is hit first stops selection for that class). "
            "Useful for entropy-adaptive rule counts: high-entropy corpora produce fewer rules."
        ),
    )
    parser.add_argument("--stats-out", default=None,
        help=(
            "Output TSV stats file path. "
            "If omitted, defaults to <rules-file-stem>_stats.tsv ('_rules' removed). "
            "Contains password frequency for all rules with counts above the relevant class minimum. "
        ),
    )
    parser.add_argument("--stats-cap", type=float, default=90.0,
        help=(
            "Cumulative occurrence coverage percent for expanded stats rows in custom and mask sections "
            f"(default: 90). Expansion per custom rule or mask is additionally capped at {_STATS_EXPANSION_HARD_LIMIT} rows."
        ),
    )
    return parser.parse_args()


def _chartype(ch: str) -> str | None:
    """Classify a single character into l/u/d/s/x, or None when ignored."""
    if "a" <= ch <= "z":
        return "l"
    if "A" <= ch <= "Z":
        return "u"
    if "0" <= ch <= "9":
        return "d"
    o = ord(ch)
    if o > 0x9F:
        return "x"
    if 0x20 <= o <= 0x2F or 0x3A <= o <= 0x40 or 0x5B <= o <= 0x60 or 0x7B <= o <= 0x7E:
        return "s"
    return None


def _rle(password: str) -> list[tuple[str, int]]:
    """Run-length encode a password by character type.

    Returns (chartype, length) pairs, e.g.:
        'Pass123!' -> [('u', 1), ('l', 3), ('d', 3), ('s', 1)]

    Collapses same-type runs so mask n-grams slide over structural units,
    not individual characters.
    """
    runs: list[tuple[str, int]] = []
    cur_type: str | None = None
    cur_len = 0
    for ch in password:
        t = _chartype(ch)
        if t is None:
            if cur_type is not None:
                runs.append((cur_type, cur_len))
                cur_type = None
                cur_len = 0
            continue
        if t == cur_type:
            cur_len += 1
        else:
            if cur_type is not None:
                runs.append((cur_type, cur_len))
            cur_type = t
            cur_len = 1
    if cur_type is not None:
        runs.append((cur_type, cur_len))
    return runs


def _rle_with_spans(password: str) -> list[tuple[str, int, int, int]]:
    """Run-length encode with source spans as (type, len, start, end_exclusive)."""
    runs: list[tuple[str, int, int, int]] = []
    cur_type: str | None = None
    cur_len = 0
    run_start = -1

    for idx, ch in enumerate(password):
        t = _chartype(ch)
        if t is None:
            if cur_type is not None:
                runs.append((cur_type, cur_len, run_start, idx))
                cur_type = None
                cur_len = 0
                run_start = -1
            continue
        if t == cur_type:
            cur_len += 1
        else:
            if cur_type is not None:
                runs.append((cur_type, cur_len, run_start, idx))
            cur_type = t
            cur_len = 1
            run_start = idx

    if cur_type is not None:
        runs.append((cur_type, cur_len, run_start, len(password)))
    return runs


def _apply_stats_cap(
    rows: list[tuple[str, int, int]],
    coverage_pct: float,
    hard_limit: int,
) -> tuple[list[tuple[str, int, int]], tuple[int, int] | None]:
    """Keep top rows up to a coverage target and hard row limit.

    Rows are (segment, occurrence_count, pw_count) sorted by count descending.
    Returns kept rows plus remainder aggregates (occurrence_count, pw_count).
    """
    if not rows:
        return [], None

    clamped_pct = max(0.0, min(100.0, coverage_pct))
    total_occurrences = sum(count for _, count, _ in rows)
    target_occurrences = total_occurrences * (clamped_pct / 100.0)

    kept: list[tuple[str, int, int]] = []
    remainder_occurrences = 0
    remainder_pw_count = 0
    cumulative_occurrences = 0

    for segment, count, pw_count in rows:
        if len(kept) >= hard_limit:
            remainder_occurrences += count
            remainder_pw_count += pw_count
            continue

        if cumulative_occurrences < target_occurrences or not kept:
            kept.append((segment, count, pw_count))
            cumulative_occurrences += count
        else:
            remainder_occurrences += count
            remainder_pw_count += pw_count

    remainder = None
    if remainder_occurrences > 0:
        remainder = (remainder_occurrences, remainder_pw_count)
    return kept, remainder


def _mask_to_regex(mask: tuple[tuple[str, int], ...]) -> str:
    """Convert RLE mask to regex, e.g. (('l',4),('d',3)) -> '[a-z]{4}[0-9]{3}'."""
    return "".join(f"{_CHARTYPE_REGEX[t]}{{{n}}}" for t, n in mask)


def _mask_name(mask: tuple[tuple[str, int], ...]) -> str:
    """Convert RLE mask to a short name, e.g. (('l',4),('d',3)) -> 'mask:l4d3'."""
    return "mask:" + "".join(f"{t}{n}" for t, n in mask)


# ---------------------------------------------------------------------------
# Default custom rules
# ---------------------------------------------------------------------------
# TODO: read this from a file instead of hard-coding in Python (but don't wipe out comments)

def make_custom_rules(min_seg_len: int, max_seg_len: int) -> list[dict]:
    """Return the default custom rule set for the given *max_seg_len* and *min_seg_len*."""
    N = max_seg_len
    M = min_seg_len
    # cap matches 1 uppercase + min..(N-1) lowercase; needs at least N>=2 to be useful.
    cap_lower_min = max(1, M - 1)
    cap_lower_max = max(cap_lower_min, N - 1)
    return [
        {
            "name": "year",
            "regex": r"(?:19|20)\d\d",
            "order": 20,
            "enabled": True,
            "note": "4-digit years 1900-2099 (fixed length, unaffected by max_seg_len)",
        },
        {
            "name": "keyboard",
            "regex": r"qwert?y?|azert?y?|werty?u?|ertyu?|aqwert|asdfg?h?|zxcvb?n?m?|vbnhb|qaz|wsx|1q2w3?e?4?|1qaz|2wsx|3edc|4rfv|5tgb|!QAZ|!!11|@@22|##33|\$\$44|%%55|\^\^66|@WSX|#EDC|\$RFV|qazxd?r?|trewq|gfdsa|nbvcx|zaq1|xsw2|cde3|vfr4|bgt5|ZAQ!|XSW@|CDE#|VFR\$|BGT%|1q2w|#E\$R|tress|drews|qwertyuiop|ertyuiop",
            "order": 30,
            "enabled": True,
            "note": "Common keyboard walk patterns — forward 4-6 chars with optional extension, reverse 5-char bases, vertical walks qaz/wsx (work best with max_seg_len >= 4)",
        },
        {
            "name": "idiom",
            "regex": r"ik|42|69|101|007|777|xo|666|dc|jk|911|420|hf|imo|411|143|2b|gj|wb|#1|187|247|xp|xd|4u|wp|lel|4ever|--|lul|heh|fr|kek|1st|1337|haha|ikr|4eva|gg|omg|xor|hax|lol|brb|hii|!\?|bff|yo|hmu|idk|\?!|ftw|noob|hehe|idc|wth|gl|xoxo|1738|wtf|hihi|top1|ily2|ez|hahaha|afk|pls|srs|pwn|ix|ilyb|rofl|wsp|thx|faze|smurf|4real|2day",
               # 0wn, 1337, 1v1, 3xp, 411, leet are primarily leet/L33T/L33t, P4ss/p4ss but here for now
               # 4u is leet, 4U is idiom, but combined for now
               # 143 = I love you, [187 = murder,] 1738 = cognac/drinking, 247 = 24/7, 911 = emergency, 
            "order": 30,
            "enabled": True,
            "note": "Non-lexical idioms, slang, and leet, common across many passwords.",
        },
        {
            "name": "emoticon",
            "regex": "|".join(re.escape(s) for s in ["...", "QQ", "<3", "o/", "^^", "8)", ":3", ":)", "o_o", "=)", ":D", ":/", "~~", ":P", "._.", "B)", "UwU", "<33", ":|", "-.-", "=D", ":(", "^_^", "u_u", ";)"]),
            "order": 30,
            "enabled": True,
            "note": "Emoticons common across many passwords.",
        },
        {
            "name": "cap",
            "regex": f"[A-Z][a-z]{{{cap_lower_min},{cap_lower_max}}}",
            "order": 40,
            "enabled": True,
            "note": f"InitCap: 1 uppercase followed by {cap_lower_min}-{cap_lower_max} lowercase ({M}-{N} chars total)",
        },
        {
            "name": "alpha",
            "regex": f"[a-z]{{{M},{N}}}",
            "order": 50,
            "enabled": True,
            "note": f"Lowercase run ({M}-{N} chars)",
        },
        {
            "name": "ALPHA",
            "regex": f"[A-Z]{{{M},{N}}}",
            "order": 60,
            "enabled": True,
            "note": f"Uppercase run ({M}-{N} chars)",
        },
        {
            "name": "digit",
            "regex": f"#?[0-9]{{{M},{N}}}",
            "order": 70,
            "enabled": True,
            "note": f"Digit run ({M}-{N} chars), with optional leading #",
        },
        {
            "name": "other",
            "regex": f"[^a-zA-Z0-9]{{{M},{N}}}",
            "order": 80,
            "enabled": True,
            "note": f"Non-alphanumeric run ({M}-{N} chars) - catch-all for special characters",
        },
    ]


# ---------------------------------------------------------------------------
# Password corpus scanning
# ---------------------------------------------------------------------------
# Reads file (streaming to handle very large corpora), stores frequency counts of segments in memory

def scan_corpus(
    path: str,
    fmt: str,
    min_len: int,
    max_len: int,
    limit: int | None,
    compiled_rules: list,
    max_seg_len: int,
    max_ngram_len: int = 0,
    min_ngram_len: int = 2,
    max_mask_parts: int = 3,
) -> tuple[
    dict[str, Counter[str]],
    Counter[str],
    Counter[tuple],
    dict[str, Counter[str]],
    Counter[str],
    Counter[tuple],
    Counter[str],
    dict[tuple, Counter[str]],
    dict[tuple, Counter[str]],
    int,
    int,
]:
    """Read file line-by-line, segment each password, and return frequency counts.

    Two extraction processes run in a single iteration over the corpus:
    - Ngram extraction: raw substrings of length min_ngram_len..max_ngram_len
      (O(pw_len × N²) per password where N=max_ngram_len; disabled when max_ngram_len < 2).
    - Mask extraction: n-grams of RLE character-type runs, up to max_mask_parts parts
      (O(pw_len) per password; always runs).

    Returns:
        custom_counts       – per-custom-rule segment-string Counter
        substring_counts    – raw substring Counter (empty if max_ngram_len < 2)
        mask_counts         – Counter of RLE mask tuples (always populated)
        custom_pw_counts    – per-custom-rule per-segment password occurrence Counter
        substring_pw_counts – per-ngram password occurrence Counter
        mask_pw_counts      – per-mask password occurrence Counter
        custom_rule_pw_counts – per-custom-rule password occurrence Counter (any segment)
        mask_segment_counts – per-mask per-realized-segment occurrence Counter
        mask_segment_pw_counts – per-mask per-realized-segment password occurrence Counter
        total_passwords     – number of passwords processed after length filtering
        total_chars         – total character count of processed passwords
    """
    custom_counts: dict[str, Counter[str]] = defaultdict(Counter)
    substring_counts: Counter[str] = Counter()
    mask_counts: Counter[tuple] = Counter()
    custom_pw_counts: dict[str, Counter[str]] = defaultdict(Counter)
    substring_pw_counts: Counter[str] = Counter()
    mask_pw_counts: Counter[tuple] = Counter()
    custom_rule_pw_counts: Counter[str] = Counter()
    mask_segment_counts: dict[tuple, Counter[str]] = defaultdict(Counter)
    mask_segment_pw_counts: dict[tuple, Counter[str]] = defaultdict(Counter)
    total_passwords = 0
    total_chars = 0
    do_ngrams = max_ngram_len >= 2
    file_size = Path(path).stat().st_size
    PROGRESS_INTERVAL = 100_000

    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        while True:
            raw_line = fh.readline()
            if not raw_line:
                break
            line = raw_line.rstrip("\r\n")
            if not line:
                continue

            if fmt == "list":
                password = line
            elif fmt == "tsv":
                parts = line.split("\t")
                if not parts:
                    continue
                password = parts[0]
            else:
                raise ValueError(f"Unsupported format: {fmt!r}")

            if not (min_len <= len(password) <= max_len):
                continue

            total_passwords += 1
            total_chars += len(password)
            n = len(password)

            if total_passwords % PROGRESS_INTERVAL == 0:
                if limit is not None and limit > 0:
                    pct = 100.0 * total_passwords / limit
                    print(f"\r  {total_passwords:,} passwords ({pct:.1f}% of limit)...", end="", flush=True)
                else:
                    pct = 100.0 * fh.tell() / file_size if file_size else 0.0
                    print(f"\r  {total_passwords:,} passwords ({pct:.1f}% of file)...", end="", flush=True)

            # Greedy segmentation using custom rules.
            seen_custom: set[tuple[str, str]] = set()
            pos = 0
            while pos < n:
                matched_name: str | None = None
                matched_str: str | None = None
                for name, pattern, _ in compiled_rules:
                    m = pattern.match(password, pos)
                    if m:
                        raw = m.group(0)
                        matched_str = raw[:max_seg_len] if len(raw) > max_seg_len else raw
                        matched_name = name
                        break
                if matched_str and matched_name:
                    custom_counts[matched_name][matched_str] += 1
                    seen_custom.add((matched_name, matched_str))
                    pos += len(matched_str)
                else:
                    # Single-char fallback (should not occur if 'other' rule is enabled).
                    custom_counts["<fallback>"][password[pos]] += 1
                    seen_custom.add(("<fallback>", password[pos]))
                    pos += 1
            for seg_name, seg_str in seen_custom:
                custom_pw_counts[seg_name][seg_str] += 1
            for seg_name in {name for name, _ in seen_custom}:
                custom_rule_pw_counts[seg_name] += 1

            # Ngram extraction (O(pw_len × N²) where N=max_ngram_len); disabled when max_ngram_len < 2.
            if do_ngrams:
                seen_ngrams: set[str] = set()
                for start in range(n):
                    end = min(start + max_ngram_len, n) + 1
                    for stop in range(start + min_ngram_len, end):
                        s = password[start:stop]
                        substring_counts[s] += 1
                        seen_ngrams.add(s)
                for s in seen_ngrams:
                    substring_pw_counts[s] += 1

            # Mask extraction: RLE the password and count n-grams of runs (O(pw_len)).
            runs_with_spans = _rle_with_spans(password)
            runs = [(t, length) for t, length, _, _ in runs_with_spans]
            nr = len(runs)
            seen_masks: set[tuple] = set()
            seen_mask_segments: set[tuple[tuple, str]] = set()
            for start in range(nr):
                for parts in range(2, min(max_mask_parts, nr - start) + 1):
                    mask = tuple(runs[start : start + parts])
                    segment = "".join(
                        password[s:e]
                        for _, _, s, e in runs_with_spans[start : start + parts]
                    )
                    mask_counts[mask] += 1
                    mask_segment_counts[mask][segment] += 1
                    seen_masks.add(mask)
                    seen_mask_segments.add((mask, segment))
            for mask in seen_masks:
                mask_pw_counts[mask] += 1
            for mask, segment in seen_mask_segments:
                mask_segment_pw_counts[mask][segment] += 1

            if limit is not None and total_passwords >= limit:
                break

    if total_passwords >= PROGRESS_INTERVAL:
        print()  # newline after final progress line

    return (
        custom_counts,
        substring_counts,
        mask_counts,
        custom_pw_counts,
        substring_pw_counts,
        mask_pw_counts,
        custom_rule_pw_counts,
        mask_segment_counts,
        mask_segment_pw_counts,
        total_passwords,
        total_chars,
    )


def _mask_total_len(mask: tuple[tuple[str, int], ...]) -> int:
    return sum(n for _, n in mask)


def _mask_part_count(mask: tuple[tuple[str, int], ...]) -> int:
    return len(mask)


def _custom_regex_type(name: str) -> str:
    return {
        "year": "year",
        "keyboard": "keyboard",
        "cap": "initcap",
        "alpha": "lower_run",
        "ALPHA": "upper_run",
        "digit": "digit_run",
        "other": "symbol_run",
        "<fallback>": "fallback",
    }.get(name, "custom")


def _class_min_count(
    total_occurrences: int,
    min_abs_freq: int,
    min_rel_freq: float | None,
) -> int:
    min_count = min_abs_freq
    if min_rel_freq is not None and total_occurrences > 0:
        min_count = max(min_count, math.ceil(min_rel_freq / 100.0 * total_occurrences))
    return min_count


def _select_class_candidates(
    candidates: list[dict],
    budget: int,
    min_count: int,
    coverage_pct: float | None,
    total_occurrences: int,
) -> tuple[list[dict], dict]:
    coverage_target: float | None = None
    if coverage_pct is not None and total_occurrences > 0:
        coverage_target = coverage_pct / 100.0 * total_occurrences

    selected: list[dict] = []
    cumulative = 0.0
    stop_reason = "exhausted"

    for candidate in candidates:
        count = candidate["count"]
        if count < min_count:
            stop_reason = "threshold"
            break
        if len(selected) >= budget:
            stop_reason = "budget"
            break
        if coverage_target is not None and cumulative >= coverage_target:
            stop_reason = "coverage"
            break
        selected.append(candidate)
        cumulative += count

    if not candidates:
        stop_reason = "no_candidates"

    return selected, {
        "budget": budget,
        "min_count": min_count,
        "coverage_target": coverage_target,
        "selected_occurrences": int(cumulative),
        "stop_reason": stop_reason,
    }


def build_derived_rules(
    substring_counts: Counter[str],
    mask_counts: Counter[tuple],
    min_ngram_freq: int,
    min_mask_freq: int,
    min_rel_freq: float | None,
    max_ngram_rules: int,
    max_mask_rules: int,
    coverage_pct: float | None,
) -> tuple[list[dict], dict]:
    """Build derived rules from ngram and mask classes using separate budgets and thresholds."""
    budgets = {
        "ngram": max(0, max_ngram_rules),
        "mask": max(0, max_mask_rules),
    }
    ngram_min_freq = min_ngram_freq
    mask_min_freq = min_mask_freq

    ngram_candidates: list[dict] = []
    for string, count in substring_counts.items():
        ngram_candidates.append({
            "class": "ngram",
            "name": f"ngram:{string}",
            "regex": re.escape(string),
            "count": count,
            "segment": string,
            "segment_len": len(string),
            "mask_parts": 0,
            "regex_type": "literal_ngram",
        })

    mask_candidates: list[dict] = []
    for mask, count in mask_counts.items():
        mask_candidates.append({
            "class": "mask",
            "name": _mask_name(mask),
            "regex": _mask_to_regex(mask),
            "count": count,
            "segment": "",
            "segment_len": _mask_total_len(mask),
            "mask_parts": _mask_part_count(mask),
            "regex_type": "mask_pattern",
        })

    ngram_candidates.sort(key=lambda x: (-x["count"], x["segment_len"], x["name"]))
    mask_candidates.sort(key=lambda x: (-x["count"], x["mask_parts"], x["name"]))

    ngram_total_occurrences = sum(c["count"] for c in ngram_candidates)
    mask_total_occurrences = sum(c["count"] for c in mask_candidates)
    total_occurrences = ngram_total_occurrences + mask_total_occurrences

    ngram_min_count = _class_min_count(ngram_total_occurrences, ngram_min_freq, min_rel_freq)
    mask_min_count = _class_min_count(mask_total_occurrences, mask_min_freq, min_rel_freq)

    selected_ngrams, ngram_meta = _select_class_candidates(
        candidates=ngram_candidates,
        budget=budgets["ngram"],
        min_count=ngram_min_count,
        coverage_pct=coverage_pct,
        total_occurrences=ngram_total_occurrences,
    )
    selected_masks, mask_meta = _select_class_candidates(
        candidates=mask_candidates,
        budget=budgets["mask"],
        min_count=mask_min_count,
        coverage_pct=coverage_pct,
        total_occurrences=mask_total_occurrences,
    )

    selected_candidates = selected_ngrams + selected_masks
    selected_candidates.sort(
        key=lambda x: (-x["count"], 0 if x["class"] == "ngram" else 1, x["name"])
    )

    rules: list[dict] = []
    for candidate in selected_candidates:
        rel = candidate["count"] / total_occurrences * 100 if total_occurrences else 0.0
        if candidate["class"] == "ngram":
            display = candidate["segment"]
        else:
            display = candidate["name"][len("mask:"):]
        rules.append({
            "name": candidate["name"],
            "regex": candidate["regex"],
            "order": 10,
            "enabled": True,
            "note": (
                f"Derived {candidate['class']} '{display}' "
                f"(corpus count={candidate['count']}, rel_freq={rel:.4f}%). "
            ),
        })

    return rules, {
        "budgets": budgets,
        "candidates": {
            "ngram": ngram_candidates,
            "mask": mask_candidates,
        },
        "selected": {
            "ngram": selected_ngrams,
            "mask": selected_masks,
            "all": selected_candidates,
        },
        "totals": {
            "ngram_occurrences": ngram_total_occurrences,
            "mask_occurrences": mask_total_occurrences,
            "all_occurrences": total_occurrences,
        },
        "thresholds": {
            "ngram_min_freq": ngram_min_freq,
            "mask_min_freq": mask_min_freq,
            "ngram_min_count": ngram_min_count,
            "mask_min_count": mask_min_count,
        },
        "selection": {
            "ngram": ngram_meta,
            "mask": mask_meta,
        },
    }


# ---------------------------------------------------------------------------
# Stats report
# ---------------------------------------------------------------------------

def print_stats(
    total_passwords: int,
    total_chars: int,
    custom_counts: dict[str, Counter[str]],
    compiled_rules: list,
    top_n: int = 10,
    substring_counts: Counter[str] | None = None,
    mask_counts: Counter[tuple] | None = None,
) -> None:
    # Compute per-custom-rule char counts
    custom_char_counts: dict[str, int] = {
        name: sum(len(seg) * cnt for seg, cnt in counter.items())
        for name, counter in custom_counts.items()
    }
    total_covered = sum(
        v for k, v in custom_char_counts.items() if k != "<fallback>"
    )
    fallback_chars = custom_char_counts.get("<fallback>", 0)

    print(f"Scanned {total_passwords:,} passwords ({total_chars:,} chars total)")
    print()

    pct_covered = 100.0 * total_covered / total_chars if total_chars else 0.0
    print(f"Custom rule coverage ({total_covered:,}/{total_chars:,} chars, {pct_covered:.1f}%):")

    rule_names = [name for name, _, _ in compiled_rules] + (
        ["<fallback>"] if fallback_chars else []
    )
    max_name_len = max((len(n) for n in rule_names), default=8)

    for name, _, _ in compiled_rules:
        counts = custom_counts.get(name, Counter())
        seg_count = sum(counts.values())
        char_count = custom_char_counts.get(name, 0)
        pct = 100.0 * char_count / total_chars if total_chars else 0.0
        print(f"  {name:<{max_name_len}} : {seg_count:6,} tokens, {char_count:6,} chars ({pct:5.1f}%)")

    if fallback_chars:
        pct = 100.0 * fallback_chars / total_chars if total_chars else 0.0
        print(f"  {'<fallback>':<{max_name_len}} : {fallback_chars:6,} chars ({pct:5.1f}%) — not matched by any rule")

    print()
    print(f"Top-{top_n} segments per custom rule:")

    # Pre-pass: find rules that have both 1-char and 2+-char matches (show split lines).
    # Some top-N lists are cluttered with single-character matches, so it's interesting to see longer segments.
    split_names: set[str] = set()
    for name, _, _ in compiled_rules:
        counter = custom_counts.get(name, Counter())
        if any(len(s) == 1 for s in counter) and any(len(s) >= 2 for s in counter):
            split_names.add(name)

    label_width = max_name_len
    if split_names:
        label_width = max(label_width, max(len(n) + len(" (2+ chars)") for n in split_names))

    for name, _, _ in compiled_rules:
        counter = custom_counts.get(name, Counter())
        if not counter:
            continue
        if name in split_names:
            single = Counter({s: c for s, c in counter.items() if len(s) == 1})
            multi  = Counter({s: c for s, c in counter.items() if len(s) >= 2})
            label1 = f"{name} (1 char)"
            label2 = f"{name} (2+ chars)"
            items1 = ", ".join(f"'{s}' ({c})" for s, c in single.most_common(top_n))
            items2 = ", ".join(f"'{s}' ({c})" for s, c in multi.most_common(top_n))
            print(f"  {label1:<{label_width}} : {items1}")
            print(f"  {label2:<{label_width}} : {items2}")
        else:
            top = counter.most_common(top_n)
            items = ", ".join(f"'{s}' ({c})" for s, c in top)
            print(f"  {name:<{label_width}} : {items}")

    if fallback_chars:
        top = custom_counts.get("<fallback>", Counter()).most_common(top_n)
        items = ", ".join(f"'{s}' ({c})" for s, c in top)
        print(f"  {'<fallback>':<{label_width}} : {items}")

    if substring_counts or mask_counts:
        # Build merged preview (same sort as build_derived_rules, before any cutoff).
        preview: list[tuple[str, int]] = []
        if substring_counts:
            for s, c in substring_counts.items():
                preview.append((f"ngram:{s}", c))
        if mask_counts:
            for mask, c in mask_counts.items():
                preview.append((_mask_name(mask), c))
        preview.sort(key=lambda x: (-x[1], 0 if x[0].startswith("ngram:") else 1))
        print()
        print(f"Top-{top_n} derived candidates:")
        for name, count in preview[:top_n]:
            print(f"  {name!r} ({count})")


def summarize_rule_inventory(
    compiled_rules: list,
    custom_counts: dict[str, Counter[str]],
    total_chars: int,
    derived_analysis: dict,
    max_seg_len: int,
    max_ngram_len: int,
    max_mask_parts: int,
) -> dict:
    enabled_by_class = Counter({
        "custom": len(compiled_rules),
        "ngram": len(derived_analysis["selected"]["ngram"]),
        "mask": len(derived_analysis["selected"]["mask"]),
    })

    regex_type_counts = Counter()
    for name, _, _ in compiled_rules:
        regex_type_counts[_custom_regex_type(name)] += 1
    for candidate in derived_analysis["selected"]["all"]:
        regex_type_counts[candidate["regex_type"]] += 1

    ngram_lengths = Counter(c["segment_len"] for c in derived_analysis["selected"]["ngram"])
    mask_lengths = Counter(c["segment_len"] for c in derived_analysis["selected"]["mask"])
    mask_parts = Counter(c["mask_parts"] for c in derived_analysis["selected"]["mask"])

    custom_char_counts: dict[str, int] = {
        name: sum(len(seg) * cnt for seg, cnt in counter.items())
        for name, counter in custom_counts.items()
    }
    custom_covered_chars = sum(v for k, v in custom_char_counts.items() if k != "<fallback>")
    selected_occurrences = {
        "ngram": derived_analysis["selection"]["ngram"]["selected_occurrences"],
        "mask": derived_analysis["selection"]["mask"]["selected_occurrences"],
    }
    total_selected_occurrences = sum(selected_occurrences.values())

    class_coverage = []
    class_coverage.append({
        "class": "custom",
        "selected": custom_covered_chars,
        "total": total_chars,
        "coverage_pct": (100.0 * custom_covered_chars / total_chars) if total_chars else 0.0,
    })
    for rule_class in ("ngram", "mask"):
        total_occurrences = derived_analysis["totals"][f"{rule_class}_occurrences"]
        class_coverage.append({
            "class": rule_class,
            "selected": selected_occurrences[rule_class],
            "total": total_occurrences,
            "coverage_pct": (100.0 * selected_occurrences[rule_class] / total_occurrences) if total_occurrences else 0.0,
            "selected_share_pct": (100.0 * selected_occurrences[rule_class] / total_selected_occurrences) if total_selected_occurrences else 0.0,
        })
    class_coverage.sort(key=lambda x: x["coverage_pct"], reverse=True)

    warnings: list[str] = []
    recommendations: list[str] = []

    selected_ngram_count = enabled_by_class["ngram"]
    selected_mask_count = enabled_by_class["mask"]
    ngram_budget = derived_analysis["budgets"]["ngram"]
    mask_budget = derived_analysis["budgets"]["mask"]
    if selected_ngram_count and ngram_budget and selected_ngram_count >= ngram_budget:
        warnings.append("Derived ngram class hit its rule budget; more exact segments may have been left out.")
        recommendations.append("Raise --max-ngram-rules if you want to keep more exact substrings.")
    if selected_mask_count and mask_budget and selected_mask_count >= mask_budget:
        warnings.append("Derived mask class hit its rule budget; more structural patterns may have been left out.")
        recommendations.append("Raise --max-mask-rules if you want to keep more mask patterns.")

    long_ngram_cutoff = max(4, min(max_ngram_len, max_seg_len))
    long_ngram_count = sum(c for length, c in ngram_lengths.items() if length >= long_ngram_cutoff)
    if selected_ngram_count and long_ngram_count / selected_ngram_count >= 0.35:
        warnings.append(f"A large share of enabled ngrams are length {long_ngram_cutoff}+.")
        recommendations.append("Lower --max-ngram-len or raise --min-ngram-freq if long ngrams are making the inventory expensive.")

    short_ngram_count = sum(c for length, c in ngram_lengths.items() if length <= 2)
    if selected_ngram_count and short_ngram_count / selected_ngram_count >= 0.55:
        warnings.append("1- or 2-char ngrams make up a very large share of enabled ngram rules.")
        recommendations.append("Raise --min-ngram-len or --min-ngram-freq to suppress short ngrams if they look too noisy.")

    high_part_masks = sum(c for parts, c in mask_parts.items() if parts >= max_mask_parts)
    if selected_mask_count and high_part_masks / selected_mask_count >= 0.35:
        warnings.append("Many enabled masks use the maximum allowed number of parts.")
        recommendations.append("Lower --max-mask-parts or raise --min-mask-freq if mask patterns are getting too complex.")

    derived_total = selected_ngram_count + selected_mask_count
    total_budget = ngram_budget + mask_budget
    if (total_budget and derived_total >= max(50, math.ceil(total_budget * 0.9))) or derived_total >= 200:
        warnings.append("Large derived inventory; segmentation and review may become more expensive.")
        recommendations.append("If runtime or review cost is too high, lower --max-ngram-rules and/or --max-mask-rules.")

    max_len_hits = ngram_lengths.get(max_seg_len, 0) + mask_lengths.get(max_seg_len, 0)
    if derived_total and max_len_hits / derived_total >= 0.30:
        recommendations.append("Many enabled rules sit at max_seg_len; raise --max-seg-len if you want to allow longer reusable segments.")

    if selected_ngram_count and derived_total:
        ngram_rule_share = selected_ngram_count / derived_total
        if ngram_rule_share >= 0.80:
            recommendations.append("Inventory is ngram-heavy; consider lowering --max-ngram-rules or raising --min-ngram-freq if masks are underrepresented.")
        elif ngram_rule_share <= 0.20:
            recommendations.append("Inventory is mask-heavy; consider raising --max-ngram-rules or lowering --min-ngram-freq if you want more exact substrings.")

    if not recommendations:
        recommendations.append("Current rule inventory looks reasonably balanced; tune only if you want more exact segments or fewer expensive patterns.")

    balance_note = "balanced"
    if derived_total:
        ngram_rule_share = selected_ngram_count / derived_total
        if ngram_rule_share >= 0.65:
            balance_note = "ngram-heavy"
        elif ngram_rule_share <= 0.35:
            balance_note = "mask-heavy"

    return {
        "enabled_by_class": enabled_by_class,
        "regex_type_counts": regex_type_counts,
        "ngram_lengths": ngram_lengths,
        "mask_lengths": mask_lengths,
        "mask_parts": mask_parts,
        "class_coverage": class_coverage,
        "budgets": derived_analysis["budgets"],
        "thresholds": derived_analysis["thresholds"],
        "warnings": warnings,
        "recommendations": recommendations,
        "balance_note": balance_note,
    }


def print_rule_inventory_report(inventory: dict) -> None:
    print()
    print("Enabled rules by class:")
    for rule_class, count in inventory["enabled_by_class"].most_common():
        print(f"  {rule_class:<6} : {count}")

    print()
    print("Derived class budgets and thresholds:")
    print(
        f"  ngram  : budget={inventory['budgets']['ngram']}, "
        f"min_freq={inventory['thresholds']['ngram_min_freq']}, "
        f"effective_min_count={inventory['thresholds']['ngram_min_count']}"
    )
    print(
        f"  mask   : budget={inventory['budgets']['mask']}, "
        f"min_freq={inventory['thresholds']['mask_min_freq']}, "
        f"effective_min_count={inventory['thresholds']['mask_min_count']}"
    )

    print()
    print("Enabled rules by regex type:")
    for regex_type, count in inventory["regex_type_counts"].most_common():
        print(f"  {regex_type:<14} : {count}")

    if inventory["ngram_lengths"]:
        print()
        print("Enabled ngram rules by segment length:")
        for length, count in sorted(inventory["ngram_lengths"].items()):
            print(f"  len {length:<2} : {count}")

    if inventory["mask_lengths"]:
        print()
        print("Enabled mask rules by segment length:")
        for length, count in sorted(inventory["mask_lengths"].items()):
            print(f"  len {length:<2} : {count}")

    if inventory["mask_parts"]:
        print()
        print("Enabled mask rules by regex parts:")
        for parts, count in sorted(inventory["mask_parts"].items()):
            print(f"  parts {parts:<2} : {count}")

    print()
    print("Top classes contributing to coverage:")
    for entry in inventory["class_coverage"]:
        share = entry.get("selected_share_pct")
        if share is None:
            print(
                f"  {entry['class']:<6} : {entry['selected']:,}/{entry['total']:,} "
                f"({entry['coverage_pct']:.1f}% of available coverage)"
            )
        else:
            print(
                f"  {entry['class']:<6} : {entry['selected']:,}/{entry['total']:,} "
                f"({entry['coverage_pct']:.1f}% of class, {share:.1f}% of selected derived coverage)"
            )

    print()
    print(f"Inventory balance: {inventory['balance_note']}")

    if inventory["warnings"]:
        print()
        print("Warnings:")
        for warning in inventory["warnings"]:
            print(f"  - {warning}")

    if inventory["recommendations"]:
        print()
        print("Tuning recommendations:")
        for recommendation in inventory["recommendations"]:
            print(f"  - {recommendation}")


# ---------------------------------------------------------------------------
# Write JSON rules file
# ---------------------------------------------------------------------------

def write_rules_file(
    path: str,
    min_seg_len: int,
    max_seg_len: int,
    custom_rules: list[dict],
    derived_rules: list[dict],
    train_file: str,
) -> None:
    today = date.today().strftime("%Y-%m-%d")
    payload = {
        "_comment": f"PassTorch segmentation rules, generated {today} from {train_file} by make_seg_rules.py.",
        "min_seg_len": min_seg_len,
        "max_seg_len": max_seg_len,
        "rule_sets": {
            "custom": custom_rules,
            "derived": derived_rules,
        },
    }
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    print(f"\nWrote rules to {path}")


# ---------------------------------------------------------------------------
# Write stats TSV file
# ---------------------------------------------------------------------------

def write_stats_file(
    path: str,
    custom_counts: dict[str, Counter[str]],
    compiled_rules: list,
    derived_rules: list[dict],
    substring_counts: Counter[str],
    mask_counts: Counter[tuple],
    custom_pw_counts: dict[str, Counter[str]],
    substring_pw_counts: Counter[str],
    mask_pw_counts: Counter[tuple],
    custom_rule_pw_counts: Counter[str],
    mask_segment_counts: dict[tuple, Counter[str]],
    mask_segment_pw_counts: dict[tuple, Counter[str]],
    total_passwords: int,
    min_ngram_freq: int,
    min_mask_freq: int,
    stats_cap: float,
) -> None:
    """Write a TSV file with segment frequencies for custom and derived rules.

        Columns: class, rule, segment, len, occurrence_count, pw_count, pw_pct
        - Custom rules: one aggregate <total> row per rule, then expanded rows for top segments.
            Expansion is capped by --stats-cap cumulative occurrence coverage plus a hard row limit.
            On the <total> row, pw_count (and pw_pct) represent the total number of matches for the rule
            (passwords containing any segment for that rule), so they may be lower than the sum of the 
            expanded segment pw_count values when one password contains multiple segments for the same rule.
            A <remainder> row is added when rows are truncated.
          - <fallback>: not a JSON rule; it is the single-character catch-all bucket used when no
            custom rule matches at the current character during left-to-right scanning.
            This shows what custom rules are missing, which helps when deciding whether to add, 
            widen, reorder, or disable rules.
        - Derived ngram rules: one row per rule; rule = ngram string (no prefix); segment = same as rule.
            pw_count/pw_pct: number/fraction of passwords containing that ngram.
        - Derived mask rules: one aggregate <total> row per mask, then expanded realized-segment rows.
            On the <total> row, pw_count/pw_pct mean passwords containing that mask at least once.
            Expansion uses the same capping strategy as custom rows.
    - Any record with occurrence count below the class-specific minimum is omitted.
    """
    ngram_min_freq = min_ngram_freq
    mask_min_freq = min_mask_freq
    custom_min_freq = min(ngram_min_freq, mask_min_freq)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as fh:
        fh.write("class\trule\tsegment\tlen\toccurrence_count\tpw_count\tpw_pct\n")
        # Custom rules in rule-list order; expanded segment rows are sorted by count descending
        for name, _, _ in compiled_rules:
            counter = custom_counts.get(name, Counter())
            pw_counter = custom_pw_counts.get(name, Counter())
            expanded_rows = [
                (segment, count, pw_counter.get(segment, 0))
                for segment, count in counter.most_common()
                if count >= custom_min_freq
            ]
            if not expanded_rows:
                continue

            total_count = sum(count for _, count, _ in expanded_rows)
            total_pw_count = custom_rule_pw_counts.get(name, 0)
            total_pw_pct = total_pw_count / total_passwords if total_passwords else 0.0
            fh.write(
                f"custom\t{name}\t<total>\t\t{total_count}\t{total_pw_count}\t{total_pw_pct:.6f}\n"
            )

            kept_rows, remainder = _apply_stats_cap(
                expanded_rows,
                coverage_pct=stats_cap,
                hard_limit=_STATS_EXPANSION_HARD_LIMIT,
            )
            for segment, count, pw_count in kept_rows:
                pw_pct = pw_count / total_passwords if total_passwords else 0.0
                fh.write(
                    f"custom\t{name}\t{segment}\t{len(segment)}\t{count}\t{pw_count}\t{pw_pct:.6f}\n"
                )

            if remainder:
                rem_count, rem_pw_count = remainder
                rem_pw_pct = rem_pw_count / total_passwords if total_passwords else 0.0
                fh.write(
                    f"custom\t{name}\t<remainder>\t\t{rem_count}\t{rem_pw_count}\t{rem_pw_pct:.6f}\n"
                )

        fallback = custom_counts.get("<fallback>", Counter())
        fallback_pw = custom_pw_counts.get("<fallback>", Counter())
        fallback_rows = [
            (segment, count, fallback_pw.get(segment, 0))
            for segment, count in fallback.most_common()
            if count >= custom_min_freq
        ]
        if fallback_rows:
            fallback_total = sum(count for _, count, _ in fallback_rows)
            fallback_total_pw = custom_rule_pw_counts.get("<fallback>", 0)
            fallback_total_pw_pct = fallback_total_pw / total_passwords if total_passwords else 0.0
            fh.write(
                f"custom\t<fallback>\t<total>\t\t{fallback_total}\t{fallback_total_pw}\t{fallback_total_pw_pct:.6f}\n"
            )

            kept_rows, remainder = _apply_stats_cap(
                fallback_rows,
                coverage_pct=stats_cap,
                hard_limit=_STATS_EXPANSION_HARD_LIMIT,
            )
            for segment, count, pw_count in kept_rows:
                pw_pct = pw_count / total_passwords if total_passwords else 0.0
                fh.write(
                    f"custom\t<fallback>\t{segment}\t{len(segment)}\t{count}\t{pw_count}\t{pw_pct:.6f}\n"
                )

            if remainder:
                rem_count, rem_pw_count = remainder
                rem_pw_pct = rem_pw_count / total_passwords if total_passwords else 0.0
                fh.write(
                    f"custom\t<fallback>\t<remainder>\t\t{rem_count}\t{rem_pw_count}\t{rem_pw_pct:.6f}\n"
                )

        # Derived rules in the same order they appear in the JSON (frequency descending).
        for rule in derived_rules:
            name = rule["name"]
            if name.startswith("ngram:"):
                rule_class = "ngram"
                rule_name = ""
                segment = name[len("ngram:"):]
                count = substring_counts.get(segment, 0)
                pw_count = substring_pw_counts.get(segment, 0)
                segment_len = len(segment)
                min_count = ngram_min_freq
                if count < min_count:
                    continue
                pw_pct = pw_count / total_passwords if total_passwords else 0.0
                fh.write(
                    f"{rule_class}\t{rule_name}\t{segment}\t{segment_len}\t{count}\t{pw_count}\t{pw_pct:.6f}\n"
                )
            else:
                rule_class = "mask"
                rule_name = ""
                mask_key = tuple(
                    (part[0], int(part[1:]))
                    for part in re.findall(r'[a-z]\d+', name[len("mask:"):])
                )
                segment = name[len("mask:"):]
                count = mask_counts.get(mask_key, 0)
                pw_count = mask_pw_counts.get(mask_key, 0)
                segment_len = _mask_total_len(mask_key)
                min_count = mask_min_freq
                if count < min_count:
                    continue

                total_pw_pct = pw_count / total_passwords if total_passwords else 0.0
                fh.write(
                    f"{rule_class}\t{rule_name}\t<total>\t\t{count}\t{pw_count}\t{total_pw_pct:.6f}\n"
                )

                mask_counter = mask_segment_counts.get(mask_key, Counter())
                mask_pw_counter = mask_segment_pw_counts.get(mask_key, Counter())
                expanded_rows = [
                    (matched_segment, seg_count, mask_pw_counter.get(matched_segment, 0))
                    for matched_segment, seg_count in mask_counter.most_common()
                    if seg_count >= min_count
                ]
                kept_rows, remainder = _apply_stats_cap(
                    expanded_rows,
                    coverage_pct=stats_cap,
                    hard_limit=_STATS_EXPANSION_HARD_LIMIT,
                )
                for matched_segment, seg_count, seg_pw_count in kept_rows:
                    seg_pw_pct = seg_pw_count / total_passwords if total_passwords else 0.0
                    fh.write(
                        f"{rule_class}\t{rule_name}\t{matched_segment}\t{len(matched_segment)}\t{seg_count}\t{seg_pw_count}\t{seg_pw_pct:.6f}\n"
                    )

                if remainder:
                    rem_count, rem_pw_count = remainder
                    rem_pw_pct = rem_pw_count / total_passwords if total_passwords else 0.0
                    fh.write(
                        f"{rule_class}\t{rule_name}\t<remainder>\t\t{rem_count}\t{rem_pw_count}\t{rem_pw_pct:.6f}\n"
                    )
    print(f"Wrote stats to {path}")


def main() -> None:
    args = parse_args()

    if not (0.0 <= args.stats_cap <= 100.0):
        print("ERROR: --stats-cap must be between 0 and 100.", file=sys.stderr)
        sys.exit(1)

    # Resolve output paths: explicit args or auto-generated from the input stem.
    rules_out = args.rules_out if args.rules_out else f"{Path(args.train_file).stem}_rules.json"
    stats_out = args.stats_out if args.stats_out else f"{Path(rules_out).stem.replace('_rules', '')}_stats.tsv"

    # Determine custom rules: from --rules-in or freshly generated defaults.
    if args.rules_in:
        print(f"Loading existing rules from {args.rules_in} (custom section preserved)")
        with open(args.rules_in, "r", encoding="utf-8") as fh:
            existing = json.load(fh)
        custom_rules: list[dict] = existing.get("rule_sets", {}).get("custom", [])
        min_seg_len: int = existing.get("min_seg_len", args.min_seg_len)
        # Allow CLI override of min_seg_len even when loading an existing file.
        if args.min_seg_len != 2 or "min_seg_len" not in existing:
            min_seg_len = args.min_seg_len
        max_seg_len: int = existing.get("max_seg_len", args.max_seg_len)
        # Allow CLI override of max_seg_len even when loading an existing file.
        if args.max_seg_len != 5 or "max_seg_len" not in existing:
            max_seg_len = args.max_seg_len
    else:
        min_seg_len = args.min_seg_len
        max_seg_len = args.max_seg_len
        custom_rules = make_custom_rules(min_seg_len, max_seg_len)

    compiled_rules = compile_rules_data(custom_rules)
    if not compiled_rules:
        print(
            "WARNING: No enabled custom rules.",
            file=sys.stderr,
        )

    max_ngram_len = args.max_ngram_len if args.max_ngram_len is not None else max_seg_len

    print(
        f"Scanning {args.train_file} "
        f"(seg_len={min_seg_len}..{max_seg_len}, "
        f"ngram_len={args.min_ngram_len}..{max_ngram_len}, "
        f"mask_parts=2..{args.max_mask_parts})..."
    )

    t0 = time.monotonic()
    custom_counts, substring_counts, mask_counts, custom_pw_counts, substring_pw_counts, mask_pw_counts, custom_rule_pw_counts, mask_segment_counts, mask_segment_pw_counts, total_passwords, total_chars = scan_corpus(
        path=args.train_file,
        fmt=args.format,
        min_len=args.min_len,
        max_len=args.max_len,
        limit=args.max_input_lines,
        compiled_rules=compiled_rules,
        max_seg_len=max_seg_len,
        max_ngram_len=max_ngram_len,
        min_ngram_len=args.min_ngram_len,
        max_mask_parts=args.max_mask_parts,
    )

    elapsed = time.monotonic() - t0
    print(f"Scan complete in {int(elapsed//3600):02d}:{int((elapsed%3600)//60):02d}:{int(elapsed%60):02d}")

    if total_passwords == 0:
        print("ERROR: No passwords found.", file=sys.stderr)
        sys.exit(1)

    print_stats(
        total_passwords, total_chars, custom_counts, compiled_rules,
        top_n=10,
        substring_counts=substring_counts if substring_counts else None,
        mask_counts=mask_counts if mask_counts else None,
    )

    derived_rules, derived_analysis = build_derived_rules(
        substring_counts=substring_counts,
        mask_counts=mask_counts,
        min_ngram_freq=args.min_ngram_freq,
        min_mask_freq=args.min_mask_freq,
        min_rel_freq=args.min_rel_freq,
        max_ngram_rules=args.max_ngram_rules,
        max_mask_rules=args.max_mask_rules,
        coverage_pct=args.coverage_pct,
    )
    n_ngram = sum(1 for r in derived_rules if r["name"].startswith("ngram:"))
    n_mask = len(derived_rules) - n_ngram
    print(f"\nDerived {len(derived_rules)} rules ({n_ngram} ngram, {n_mask} mask)")

    inventory = summarize_rule_inventory(
        compiled_rules=compiled_rules,
        custom_counts=custom_counts,
        total_chars=total_chars,
        derived_analysis=derived_analysis,
        max_seg_len=max_seg_len,
        max_ngram_len=max_ngram_len,
        max_mask_parts=args.max_mask_parts,
    )
    print_rule_inventory_report(inventory)

    write_rules_file(
        path=rules_out,
        min_seg_len=min_seg_len,
        max_seg_len=max_seg_len,
        custom_rules=custom_rules,
        derived_rules=derived_rules,
        train_file=args.train_file,
    )

    write_stats_file(
        path=stats_out,
        custom_counts=custom_counts,
        compiled_rules=compiled_rules,
        derived_rules=derived_rules,
        substring_counts=substring_counts,
        mask_counts=mask_counts,
        custom_pw_counts=custom_pw_counts,
        substring_pw_counts=substring_pw_counts,
        mask_pw_counts=mask_pw_counts,
        custom_rule_pw_counts=custom_rule_pw_counts,
        mask_segment_counts=mask_segment_counts,
        mask_segment_pw_counts=mask_segment_pw_counts,
        total_passwords=total_passwords,
        min_ngram_freq=args.min_ngram_freq,
        min_mask_freq=args.min_mask_freq,
        stats_cap=args.stats_cap,
    )


if __name__ == "__main__":
    main()
