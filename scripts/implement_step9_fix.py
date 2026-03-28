from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any

from jiwer import wer


NUMBER_WORDS = {
    "शून्य": 0, "सिफर": 0,
    "एक": 1, "दो": 2, "तीन": 3, "चार": 4, "पांच": 5, "पाँच": 5, "छह": 6, "सात": 7, "आठ": 8, "नौ": 9,
    "दस": 10, "ग्यारह": 11, "बारह": 12, "तेरह": 13, "चौदह": 14, "पंद्रह": 15, "पन्द्रह": 15, "सोलह": 16,
    "सत्रह": 17, "अठारह": 18, "उन्नीस": 19,
    "बीस": 20, "इक्कीस": 21, "बाईस": 22, "तेईस": 23, "चौबीस": 24, "पच्चीस": 25, "छब्बीस": 26, "सत्ताईस": 27,
    "अट्ठाईस": 28, "उनतीस": 29,
    "तीस": 30, "इकतीस": 31, "बत्तीस": 32, "तैंतीस": 33, "चौंतीस": 34, "पैंतीस": 35, "छत्तीस": 36, "सैंतीस": 37,
    "अड़तीस": 38, "उनतालीस": 39,
    "चालीस": 40, "इकतालीस": 41, "बयालीस": 42, "तैंतालीस": 43, "चवालीस": 44, "पैंतालीस": 45, "छियालीस": 46,
    "सैंतालीस": 47, "अड़तालीस": 48, "उनचास": 49,
    "पचास": 50, "इक्यावन": 51, "बावन": 52, "तिरेपन": 53, "चौवन": 54, "पचपन": 55, "छप्पन": 56, "सत्तावन": 57,
    "अट्ठावन": 58, "उनसठ": 59,
    "साठ": 60, "इकसठ": 61, "बासठ": 62, "तिरसठ": 63, "चौंसठ": 64, "पैंसठ": 65, "छियासठ": 66, "सड़सठ": 67,
    "अड़सठ": 68, "उनहत्तर": 69,
    "सत्तर": 70, "इकहत्तर": 71, "बहत्तर": 72, "तिहत्तर": 73, "चौहत्तर": 74, "पचहत्तर": 75, "छिहत्तर": 76,
    "सतहत्तर": 77, "अठहत्तर": 78, "उन्नासी": 79,
    "अस्सी": 80, "इक्यासी": 81, "बयासी": 82, "तिरासी": 83, "चौरासी": 84, "पचासी": 85, "छियासी": 86,
    "सतासी": 87, "अट्ठासी": 88, "नवासी": 89,
    "नब्बे": 90, "इक्यानवे": 91, "बानवे": 92, "तिरानवे": 93, "चौरानवे": 94, "पचानवे": 95, "छियानवे": 96,
    "सतानवे": 97, "अट्ठानवे": 98, "निन्यानवे": 99,
}
MULTIPLIERS = {"सौ": 100, "हजार": 1000, "हज़ार": 1000}
SKIP_PATTERNS = re.compile(r"\d+-\d+|[\u0900-\u097F]+-[\u0900-\u097F]+")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Implement one Step 9 fix and compare before/after on a targeted subset.")
    parser.add_argument("--errors", required=True, help="Path to Step 7 sampled_error_examples.jsonl")
    parser.add_argument("--output-dir", required=True, help="Directory for Step 9 outputs")
    parser.add_argument("--fix-type", default="number_recognition_errors")
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def normalize_text(text: str) -> str:
    return " ".join((text or "").strip().split())


def parse_number_phrase(tokens: list[str]) -> tuple[int | None, int]:
    total = 0
    current = 0
    consumed = 0
    seen = False
    for token in tokens:
        if token in NUMBER_WORDS:
            current += NUMBER_WORDS[token]
            consumed += 1
            seen = True
            continue
        if token in MULTIPLIERS:
            multiplier = MULTIPLIERS[token]
            if not seen:
                current = 1
            current *= multiplier
            total += current
            current = 0
            consumed += 1
            seen = True
            continue
        break
    if not seen:
        return None, 0
    return total + current, consumed


def normalize_hindi_numbers(text: str) -> str:
    text = normalize_text(text)
    if not text:
        return text
    tokens = text.split()
    output: list[str] = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if SKIP_PATTERNS.fullmatch(token):
            output.append(token)
            index += 1
            continue
        value, consumed = parse_number_phrase(tokens[index:])
        if consumed > 0 and value is not None:
            output.append(str(value))
            index += consumed
            continue
        output.append(token)
        index += 1
    return " ".join(output)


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
    rows = load_jsonl(Path(args.errors).expanduser().resolve())
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    targeted = [row for row in rows if str(row.get("error_type", "")) == args.fix_type]
    before_refs = [normalize_text(str(row.get("reference", ""))) for row in targeted]
    before_preds = [normalize_text(str(row.get("prediction", ""))) for row in targeted]
    after_refs = [normalize_hindi_numbers(text) for text in before_refs]
    after_preds = [normalize_hindi_numbers(text) for text in before_preds]

    before_wer = float(wer(before_refs, before_preds)) if targeted else None
    after_wer = float(wer(after_refs, after_preds)) if targeted else None

    comparison_rows = []
    for row, before_ref, before_pred, after_ref, after_pred in zip(targeted, before_refs, before_preds, after_refs, after_preds):
        comparison_rows.append(
            {
                "recording_id": row.get("recording_id", ""),
                "audio_path": row.get("audio_path", ""),
                "error_type": row.get("error_type", ""),
                "before_reference": before_ref,
                "before_prediction": before_pred,
                "after_reference": after_ref,
                "after_prediction": after_pred,
                "changed": after_pred != before_pred,
                "improved_exact_match": before_pred != before_ref and after_pred == after_ref,
                "notes": row.get("notes", ""),
            }
        )

    summary = {
        "implemented_fix": args.fix_type,
        "targeted_subset_size": len(targeted),
        "before_wer": before_wer,
        "after_wer": after_wer,
        "absolute_wer_improvement": (before_wer - after_wer) if before_wer is not None and after_wer is not None else None,
        "rows_changed_by_fix": sum(1 for row in comparison_rows if row["changed"]),
        "rows_with_exact_match_after_fix": sum(1 for row in comparison_rows if row["improved_exact_match"]),
    }

    write_jsonl(output_dir / "implemented_fix_target_subset.jsonl", comparison_rows)
    write_csv(output_dir / "implemented_fix_target_subset.csv", comparison_rows)
    (output_dir / "implemented_fix_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    report_lines = [
        "# Step 9 Implemented Fix Report",
        "",
        f"- Implemented fix: {args.fix_type}",
        f"- Targeted subset size: {len(targeted)}",
        f"- Before WER: {before_wer}",
        f"- After WER: {after_wer}",
        f"- Absolute WER improvement: {summary['absolute_wer_improvement']}",
        f"- Rows changed by fix: {summary['rows_changed_by_fix']}",
        f"- Rows with exact match after fix: {summary['rows_with_exact_match_after_fix']}",
        "",
        "## Before / After Examples",
        "",
    ]
    for row in comparison_rows[: min(10, len(comparison_rows))]:
        report_lines.append(f"- Recording ID: {row['recording_id']}")
        report_lines.append(f"- Before reference: {row['before_reference']}")
        report_lines.append(f"- Before prediction: {row['before_prediction']}")
        report_lines.append(f"- After reference: {row['after_reference']}")
        report_lines.append(f"- After prediction: {row['after_prediction']}")
        report_lines.append(f"- Notes: {row['notes']}")
        report_lines.append("")

    (output_dir / "implemented_fix_report.md").write_text("\n".join(report_lines), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
