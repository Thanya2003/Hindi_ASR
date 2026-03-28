from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rapidfuzz import fuzz


PUNCT_RE = re.compile(r"[\.,!?;:\"'()\[\]{}<>]+")
NUMBER_WORDS = {
    "शून्य": 0, "सिफर": 0, "एक": 1, "दो": 2, "तीन": 3, "चार": 4, "पांच": 5, "पाँच": 5, "छह": 6, "सात": 7, "आठ": 8, "नौ": 9,
    "दस": 10, "ग्यारह": 11, "बारह": 12, "तेरह": 13, "चौदह": 14, "पंद्रह": 15, "पन्द्रह": 15, "सोलह": 16,
    "सत्रह": 17, "अठारह": 18, "उन्नीस": 19, "बीस": 20, "तीस": 30, "चालीस": 40, "पचास": 50, "साठ": 60,
    "सत्तर": 70, "अस्सी": 80, "नब्बे": 90, "सौ": 100, "हजार": 1000, "हज़ार": 1000,
}
VARIANT_SUFFIXES = ["ों", "ें", "े", "ो", "ी", "ा", "ं", "ँ"]


@dataclass
class Bin:
    position: str
    alternatives: list[str]
    source: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Step 12 lattice-based fair ASR evaluation.")
    parser.add_argument("--input", required=True, help="Path to row-wise comparison file with human reference and model outputs.")
    parser.add_argument("--output-dir", required=True, help="Directory for lattices and evaluation reports.")
    parser.add_argument("--reference-column", default="reference", help="Human reference column name.")
    parser.add_argument("--audio-id-column", default="audio_id", help="Audio id column name.")
    parser.add_argument("--model-columns", default="", help="Comma-separated list of model prediction columns. If omitted, auto-detects model* columns.")
    parser.add_argument("--agreement-threshold", type=int, default=2, help="Minimum agreeing models needed to trust an alternative over the reference.")
    return parser.parse_args()


def load_rows(path: Path) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        rows: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8-sig") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows
    if suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        if isinstance(payload, list):
            return payload
        if isinstance(payload, dict) and isinstance(payload.get("records"), list):
            return payload["records"]
        raise ValueError("JSON input must be a list or contain a top-level records list.")
    if suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            return list(csv.DictReader(handle))
    raise ValueError(f"Unsupported input format: {path.suffix}")


def normalize_text(text: str) -> str:
    return " ".join((text or "").strip().split())


def tokenize(text: str) -> list[str]:
    return [token for token in normalize_text(text).split() if token]


def normalize_token(token: str) -> str:
    token = PUNCT_RE.sub("", token.strip())
    return token.lower()


def token_numeric_value(token: str) -> int | None:
    raw = normalize_token(token)
    if raw.isdigit():
        return int(raw)
    if token in NUMBER_WORDS:
        return NUMBER_WORDS[token]
    if raw in NUMBER_WORDS:
        return NUMBER_WORDS[raw]
    return None


def strip_suffixes(token: str) -> str:
    for suffix in VARIANT_SUFFIXES:
        if token.endswith(suffix) and len(token) > len(suffix) + 1:
            return token[: -len(suffix)]
    return token


def equivalent_token(a: str, b: str) -> bool:
    if a == b:
        return True
    na = normalize_token(a)
    nb = normalize_token(b)
    if not na or not nb:
        return False
    if na == nb:
        return True
    va = token_numeric_value(a)
    vb = token_numeric_value(b)
    if va is not None and vb is not None and va == vb:
        return True
    if strip_suffixes(a) == strip_suffixes(b):
        return True
    if fuzz.ratio(a, b) >= 90:
        return True
    return False


def levenshtein_alignment(reference_tokens: list[str], hypothesis_tokens: list[str]) -> list[tuple[int | None, int | None]]:
    n = len(reference_tokens)
    m = len(hypothesis_tokens)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    back: list[list[tuple[int, int, str] | None]] = [[None] * (m + 1) for _ in range(n + 1)]

    for i in range(1, n + 1):
        dp[i][0] = i
        back[i][0] = (i - 1, 0, "del")
    for j in range(1, m + 1):
        dp[0][j] = j
        back[0][j] = (0, j - 1, "ins")

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            sub_cost = 0 if equivalent_token(reference_tokens[i - 1], hypothesis_tokens[j - 1]) else 1
            choices = [
                (dp[i - 1][j - 1] + sub_cost, i - 1, j - 1, "match" if sub_cost == 0 else "sub"),
                (dp[i - 1][j] + 1, i - 1, j, "del"),
                (dp[i][j - 1] + 1, i, j - 1, "ins"),
            ]
            best = min(choices, key=lambda item: item[0])
            dp[i][j] = best[0]
            back[i][j] = (best[1], best[2], best[3])

    alignment: list[tuple[int | None, int | None]] = []
    i, j = n, m
    while i > 0 or j > 0:
        prev = back[i][j]
        if prev is None:
            break
        pi, pj, op = prev
        if op in {"match", "sub"}:
            alignment.append((i - 1, j - 1))
        elif op == "del":
            alignment.append((i - 1, None))
        else:
            alignment.append((None, j - 1))
        i, j = pi, pj
    alignment.reverse()
    return alignment


def rigid_wer(reference_tokens: list[str], hypothesis_tokens: list[str]) -> float:
    if not reference_tokens:
        return 0.0 if not hypothesis_tokens else 1.0
    alignment = levenshtein_alignment(reference_tokens, hypothesis_tokens)
    errors = 0
    for ref_idx, hyp_idx in alignment:
        if ref_idx is None or hyp_idx is None:
            errors += 1
        elif not equivalent_token(reference_tokens[ref_idx], hypothesis_tokens[hyp_idx]):
            errors += 1
    return errors / len(reference_tokens)


def choose_model_columns(row: dict[str, Any], explicit: str) -> list[str]:
    if explicit:
        return [column.strip() for column in explicit.split(",") if column.strip()]
    candidates = []
    for key in row.keys():
        lowered = key.lower()
        if lowered.startswith("model") or lowered.startswith("asr"):
            candidates.append(key)
    return candidates


def finalize_bin_alternatives(reference_token: str, alt_counter: Counter[str], agreement_threshold: int) -> list[str]:
    alternatives = [reference_token]
    for candidate, count in alt_counter.most_common():
        if equivalent_token(reference_token, candidate):
            if candidate not in alternatives:
                alternatives.append(candidate)
            continue
        if count >= agreement_threshold:
            alternatives.append(candidate)
    return alternatives


def build_lattice_for_row(row: dict[str, Any], reference_column: str, model_columns: list[str], agreement_threshold: int) -> dict[str, Any]:
    reference = normalize_text(str(row.get(reference_column, "")))
    reference_tokens = tokenize(reference)
    alt_counts: dict[int, Counter[str]] = {idx: Counter() for idx in range(len(reference_tokens))}
    insertion_counts: dict[int, Counter[str]] = defaultdict(Counter)
    model_predictions: dict[str, list[str]] = {}

    for model_column in model_columns:
        prediction = normalize_text(str(row.get(model_column, "")))
        hypothesis_tokens = tokenize(prediction)
        model_predictions[model_column] = hypothesis_tokens
        alignment = levenshtein_alignment(reference_tokens, hypothesis_tokens)
        boundary = 0
        for ref_idx, hyp_idx in alignment:
            if ref_idx is not None and hyp_idx is not None:
                token = hypothesis_tokens[hyp_idx]
                alt_counts[ref_idx][token] += 1
                boundary = ref_idx + 1
            elif ref_idx is not None:
                boundary = ref_idx + 1
            elif hyp_idx is not None:
                insertion_counts[boundary][hypothesis_tokens[hyp_idx]] += 1

    bins: list[Bin] = []
    for idx, reference_token in enumerate(reference_tokens):
        agreed_insertions = [token for token, count in insertion_counts.get(idx, Counter()).items() if count >= agreement_threshold]
        if agreed_insertions:
            bins.append(Bin(position=f"ins_before_{idx}", alternatives=agreed_insertions, source="model_agreement_insertion"))
        bins.append(
            Bin(
                position=f"ref_{idx}",
                alternatives=finalize_bin_alternatives(reference_token, alt_counts[idx], agreement_threshold),
                source="reference_plus_variants",
            )
        )
    tail_insertions = [token for token, count in insertion_counts.get(len(reference_tokens), Counter()).items() if count >= agreement_threshold]
    if tail_insertions:
        bins.append(Bin(position="ins_after_end", alternatives=tail_insertions, source="model_agreement_insertion"))

    return {
        "reference": reference,
        "reference_tokens": reference_tokens,
        "model_predictions": {name: " ".join(tokens) for name, tokens in model_predictions.items()},
        "bins": [
            {
                "position": item.position,
                "alternatives": item.alternatives,
                "source": item.source,
            }
            for item in bins
        ],
    }


def lattice_wer(bins: list[dict[str, Any]], hypothesis_tokens: list[str]) -> float:
    if not bins:
        return 0.0 if not hypothesis_tokens else 1.0
    n = len(bins)
    m = len(hypothesis_tokens)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        alternatives = bins[i - 1]["alternatives"]
        for j in range(1, m + 1):
            token = hypothesis_tokens[j - 1]
            match_cost = 0 if any(equivalent_token(alt, token) for alt in alternatives) else 1
            dp[i][j] = min(
                dp[i - 1][j - 1] + match_cost,
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
            )
    return dp[n][m] / max(1, len(bins))


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parse_args()
    input_path = Path(args.input).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = load_rows(input_path)
    if not rows:
        raise ValueError("No rows found in lattice evaluation input.")
    model_columns = choose_model_columns(rows[0], args.model_columns)
    if not model_columns:
        raise ValueError("No model columns found. Pass --model-columns explicitly, e.g. model_1,model_2,...")

    lattices: list[dict[str, Any]] = []
    per_model_scores: dict[str, list[tuple[float, float]]] = {column: [] for column in model_columns}
    row_summaries: list[dict[str, Any]] = []
    agreement_override_rows = 0

    for row_index, row in enumerate(rows):
        lattice = build_lattice_for_row(
            row=row,
            reference_column=args.reference_column,
            model_columns=model_columns,
            agreement_threshold=args.agreement_threshold,
        )
        audio_id = str(row.get(args.audio_id_column, row.get("recording_id", row_index)))
        lattice["audio_id"] = audio_id
        lattices.append(lattice)

        rigid_reference_tokens = lattice["reference_tokens"]
        lattice_bins = lattice["bins"]
        row_summary = {"audio_id": audio_id}
        row_improved = False
        for model_column in model_columns:
            hypothesis_tokens = tokenize(str(row.get(model_column, "")))
            rigid = rigid_wer(rigid_reference_tokens, hypothesis_tokens)
            fair = lattice_wer(lattice_bins, hypothesis_tokens)
            per_model_scores[model_column].append((rigid, fair))
            row_summary[f"{model_column}_rigid_wer"] = rigid
            row_summary[f"{model_column}_lattice_wer"] = fair
            if fair < rigid:
                row_improved = True
        if row_improved:
            agreement_override_rows += 1
        row_summaries.append(row_summary)

    comparison_rows = []
    for model_column in model_columns:
        rigid_scores = [item[0] for item in per_model_scores[model_column]]
        fair_scores = [item[1] for item in per_model_scores[model_column]]
        rigid_mean = sum(rigid_scores) / len(rigid_scores) if rigid_scores else None
        fair_mean = sum(fair_scores) / len(fair_scores) if fair_scores else None
        comparison_rows.append(
            {
                "model": model_column,
                "rigid_wer": rigid_mean,
                "lattice_wer": fair_mean,
                "absolute_improvement": (rigid_mean - fair_mean) if rigid_mean is not None and fair_mean is not None else None,
            }
        )

    summary = {
        "input_rows": len(rows),
        "model_columns": model_columns,
        "agreement_threshold": args.agreement_threshold,
        "agreement_override_rows": agreement_override_rows,
        "comparison": comparison_rows,
        "interpretation": {
            "when_reference_may_be_wrong": "If multiple model outputs agree on a variant that is accepted into the same lattice bin, the rigid reference is no longer treated as the only correct form.",
            "when_model_agreement_overrides_reference": f"Alternatives are trusted when at least {args.agreement_threshold} models align to the same lexical variant or insertion boundary.",
            "when_alternatives_are_equally_valid": "Numeric variants, close spelling variants, and phonetic variants can all match the same lattice bin during fair scoring.",
        },
    }

    write_jsonl(output_dir / "lattice_bins.jsonl", lattices)
    write_csv(output_dir / "lattice_wer_comparison.csv", comparison_rows)
    write_jsonl(output_dir / "lattice_row_scores.jsonl", row_summaries)
    (output_dir / "lattice_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    report_lines = [
        "# Step 12 Lattice-Based Evaluation Report",
        "",
        f"- Input rows: {len(rows)}",
        f"- Models evaluated: {', '.join(model_columns)}",
        f"- Agreement threshold: {args.agreement_threshold}",
        f"- Rows where lattice scoring reduced penalty for at least one model: {agreement_override_rows}",
        "",
        "| Model | Rigid WER | Lattice WER | Improvement |",
        "|---|---:|---:|---:|",
    ]
    for row in comparison_rows:
        report_lines.append(f"| {row['model']} | {row['rigid_wer']} | {row['lattice_wer']} | {row['absolute_improvement']} |")
    report_lines.extend([
        "",
        "## Interpretation",
        "",
        f"- When the human reference may be wrong: {summary['interpretation']['when_reference_may_be_wrong']}",
        f"- When model agreement overrides the reference: {summary['interpretation']['when_model_agreement_overrides_reference']}",
        f"- When alternatives are equally valid: {summary['interpretation']['when_alternatives_are_equally_valid']}",
    ])
    (output_dir / "lattice_report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
