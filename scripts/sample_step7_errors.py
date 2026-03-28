from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

from jiwer import process_words, wer


HINDI_FUNCTION_WORDS = {
    "है", "हैं", "था", "थी", "थे", "हो", "हूँ", "को", "की", "के", "का", "में", "ने", "से", "पर", "तो", "भी", "नहीं", "ना", "और"
}
HINDI_NUMBER_WORDS = {
    "शून्य", "एक", "दो", "तीन", "चार", "पांच", "पाँच", "छह", "सात", "आठ", "नौ", "दस", "ग्यारह", "बारह", "तेरह", "चौदह", "पंद्रह", "सोलह", "सत्रह", "अठारह", "उन्नीस", "बीस", "तीस", "चालीस", "पचास", "सौ", "हजार", "हज़ार"
}
COMMON_ROMAN_ENGLISH = {
    "interview", "job", "computer", "mobile", "phone", "problem", "solve", "office", "meeting", "project", "bank", "college"
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sample Step 7 ASR error cases from model predictions.")
    parser.add_argument("--predictions", required=True, help="Path to predictions jsonl or json file.")
    parser.add_argument("--output-dir", required=True, help="Directory for sampled error outputs.")
    parser.add_argument("--sample-size", type=int, default=25, help="Number of error utterances to sample.")
    parser.add_argument(
        "--strategy",
        default="stratified_every_nth",
        choices=("stratified_every_nth",),
        help="Sampling strategy label to include in the report.",
    )
    return parser.parse_args()


def normalize_text(text: str) -> str:
    return " ".join((text or "").strip().split())


def tokenize(text: str) -> list[str]:
    return [token for token in normalize_text(text).replace("|", " ").split() if token]


def contains_ascii_word(tokens: list[str]) -> bool:
    for token in tokens:
        lowered = token.lower()
        if any("a" <= ch <= "z" for ch in lowered):
            return True
        if lowered in COMMON_ROMAN_ENGLISH:
            return True
    return False


def load_predictions(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        rows: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8-sig") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows

    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict) and isinstance(payload.get("predictions"), list):
        return payload["predictions"]
    raise ValueError("Predictions file must be jsonl, a list json, or a json object with a predictions list.")


def severity_bucket(score: float) -> str:
    if score <= 0.25:
        return "low"
    if score <= 0.50:
        return "medium"
    return "high"


def infer_error_type(reference: str, prediction: str, substitutions: int, deletions: int, insertions: int) -> tuple[str, str, str]:
    ref_tokens = tokenize(reference)
    pred_tokens = tokenize(prediction)
    ref_set = set(ref_tokens)
    pred_set = set(pred_tokens)
    missing_function_words = sorted((ref_set - pred_set) & HINDI_FUNCTION_WORDS)

    if any(any(ch.isdigit() for ch in token) for token in ref_tokens + pred_tokens) or any(token in HINDI_NUMBER_WORDS for token in ref_tokens + pred_tokens):
        return (
            "number_recognition_errors",
            "Reference/prediction contains digits or Hindi number words, so the error likely comes from numeric recognition or normalization.",
            "Numbers in conversational speech are often confused between spoken-word and digit forms or between nearby quantities.",
        )

    if contains_ascii_word(ref_tokens) or contains_ascii_word(pred_tokens):
        return (
            "hindi_english_code_mixing_errors",
            "At least one side contains Roman-script English tokens, indicating code-mixed speech that Whisper may segment or spell inconsistently.",
            "Code-mixed Hindi-English speech often causes unstable script handling and tokenization.",
        )

    if missing_function_words and deletions >= 1:
        return (
            "deletion_of_short_function_words",
            f"Short function words are missing in the prediction: {', '.join(missing_function_words[:3])}.",
            "Short, low-acoustic-energy function words are commonly dropped in conversational ASR.",
        )

    if insertions > deletions and insertions >= max(1, substitutions):
        return (
            "insertion_noise",
            "The prediction adds extra material relative to the reference, which looks like insertion noise.",
            "Background noise, hesitation speech, or decoder over-generation can add tokens that were not spoken clearly.",
        )

    if substitutions >= 1 and len(ref_tokens) == len(pred_tokens):
        return (
            "homophone_or_phonetic_confusion",
            "The utterance mainly differs by substitutions while token counts stay similar, which is consistent with phonetic confusion.",
            "Acoustically similar Hindi words or similar-sounding syllables are easy for ASR to confuse.",
        )

    if substitutions >= 1 and abs(len(ref_tokens) - len(pred_tokens)) <= 1:
        return (
            "morphology_or_inflection_mistakes",
            "The prediction is close to the reference length but differs in lexical form, which suggests morphology or inflection mismatch.",
            "Hindi inflections and surface-form variations can be confused when the acoustic evidence is weak.",
        )

    return (
        "named_entity_or_content_word_mistakes",
        "The error does not fit the simpler numeric/function-word patterns, so it is treated as a content-word or entity mistake.",
        "Rare words, names, and domain-specific vocabulary are harder for a general ASR model to recover correctly.",
    )


def utterance_metrics(reference: str, prediction: str) -> dict[str, Any]:
    reference = normalize_text(reference)
    prediction = normalize_text(prediction)
    measures = process_words(reference, prediction)
    score = float(wer(reference, prediction)) if reference else 0.0
    error_type, notes, likely_cause = infer_error_type(
        reference,
        prediction,
        getattr(measures, "substitutions", 0),
        getattr(measures, "deletions", 0),
        getattr(measures, "insertions", 0),
    )
    return {
        "reference": reference,
        "prediction": prediction,
        "wer": score,
        "substitutions": getattr(measures, "substitutions", 0),
        "deletions": getattr(measures, "deletions", 0),
        "insertions": getattr(measures, "insertions", 0),
        "hits": getattr(measures, "hits", 0),
        "severity": severity_bucket(score),
        "error_type": error_type,
        "notes": notes,
        "likely_cause": likely_cause,
    }


def sort_key(item: dict[str, Any]) -> tuple[str, str, str]:
    return (
        str(item.get("speaker_id", "")),
        str(item.get("recording_id", item.get("id", ""))),
        str(item.get("audio_path", item.get("path", ""))),
    )


def every_nth_sample(items: list[dict[str, Any]], take: int) -> list[dict[str, Any]]:
    if take <= 0 or not items:
        return []
    ordered = sorted(items, key=sort_key)
    if len(ordered) <= take:
        return ordered
    step = max(1, math.floor(len(ordered) / take))
    sampled = ordered[::step][:take]
    if len(sampled) < take:
        for item in ordered:
            if item not in sampled:
                sampled.append(item)
                if len(sampled) >= take:
                    break
    return sampled[:take]


def stratified_sample(errors: list[dict[str, Any]], sample_size: int) -> list[dict[str, Any]]:
    if len(errors) <= sample_size:
        return sorted(errors, key=sort_key)

    bins = {
        "low": [item for item in errors if item["severity"] == "low"],
        "medium": [item for item in errors if item["severity"] == "medium"],
        "high": [item for item in errors if item["severity"] == "high"],
    }
    total = len(errors)
    allocations: dict[str, int] = {}
    for name, items in bins.items():
        allocations[name] = min(len(items), max(1 if items else 0, round(sample_size * len(items) / total)))

    while sum(allocations.values()) > sample_size:
        largest = max((name for name in allocations if allocations[name] > 0), key=lambda name: allocations[name])
        allocations[largest] -= 1

    while sum(allocations.values()) < sample_size:
        candidates = [name for name, items in bins.items() if allocations[name] < len(items)]
        if not candidates:
            break
        candidates.sort(key=lambda name: len(bins[name]) - allocations[name], reverse=True)
        allocations[candidates[0]] += 1

    sampled: list[dict[str, Any]] = []
    for name in ("low", "medium", "high"):
        sampled.extend(every_nth_sample(bins[name], allocations[name]))

    unique_sampled: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for item in sorted(sampled, key=sort_key):
        key = sort_key(item)
        if key not in seen:
            seen.add(key)
            unique_sampled.append(item)

    if len(unique_sampled) < sample_size:
        for item in sorted(errors, key=sort_key):
            key = sort_key(item)
            if key not in seen:
                seen.add(key)
                unique_sampled.append(item)
                if len(unique_sampled) >= sample_size:
                    break

    return unique_sampled[:sample_size]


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
    predictions_path = Path(args.predictions).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_rows = load_predictions(predictions_path)
    enriched_rows: list[dict[str, Any]] = []
    for row in raw_rows:
        reference = str(row.get("reference", row.get("transcript", "")))
        prediction = str(row.get("prediction", row.get("hypothesis", "")))
        metrics = utterance_metrics(reference, prediction)
        enriched_rows.append(
            {
                "speaker_id": row.get("speaker_id", ""),
                "recording_id": row.get("recording_id", row.get("id", "")),
                "audio_path": row.get("audio_path", row.get("path", "")),
                **metrics,
            }
        )

    error_rows = [row for row in enriched_rows if row["wer"] > 0.0]
    sampled_rows = stratified_sample(error_rows, args.sample_size)

    severity_counts = Counter(row["severity"] for row in error_rows)
    sampled_severity_counts = Counter(row["severity"] for row in sampled_rows)
    summary = {
        "predictions_path": str(predictions_path),
        "total_predictions": len(enriched_rows),
        "total_errors": len(error_rows),
        "sample_size_requested": args.sample_size,
        "sample_size_returned": len(sampled_rows),
        "sampling_strategy": args.strategy,
        "sampling_description": "Stratified by utterance WER severity buckets (low/medium/high), then every Nth example within each bucket after sorting by speaker_id and recording_id.",
        "error_severity_distribution": dict(severity_counts),
        "sampled_severity_distribution": dict(sampled_severity_counts),
    }

    write_jsonl(output_dir / "all_errors.jsonl", error_rows)
    write_jsonl(output_dir / "sampled_error_examples.jsonl", sampled_rows)
    write_csv(output_dir / "sampled_error_examples.csv", sampled_rows)
    (output_dir / "sampling_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    report_lines = [
        "# Step 7 Error Sampling Report",
        "",
        f"- Predictions file: {predictions_path}",
        f"- Total predictions scored: {len(enriched_rows)}",
        f"- Total utterances with errors: {len(error_rows)}",
        f"- Requested sample size: {args.sample_size}",
        f"- Returned sample size: {len(sampled_rows)}",
        f"- Sampling strategy: {args.strategy}",
        f"- Strategy detail: {summary['sampling_description']}",
        "",
        "## Error Severity Distribution",
        "",
    ]
    for key in ("low", "medium", "high"):
        report_lines.append(f"- {key}: {severity_counts.get(key, 0)}")

    report_lines.extend(["", "## Sampled Examples", ""])
    if sampled_rows:
        for row in sampled_rows[: min(10, len(sampled_rows))]:
            report_lines.append(
                f"- {row['recording_id']} | severity={row['severity']} | type={row['error_type']} | wer={row['wer']:.4f} | ref={row['reference']} | pred={row['prediction']}"
            )
    else:
        report_lines.append("- No error examples found.")

    (output_dir / "sampling_report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
