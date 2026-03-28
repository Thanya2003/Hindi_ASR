from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any

from rapidfuzz import fuzz


NUMBER_WORDS = {
    "शून्य": 0, "सिफर": 0,
    "एक": 1, "दो": 2, "तीन": 3, "चार": 4, "पांच": 5, "पाँच": 5, "छह": 6, "सात": 7, "आठ": 8, "नौ": 9,
    "दस": 10, "ग्यारह": 11, "बारह": 12, "तेरह": 13, "चौदह": 14, "पंद्रह": 15, "पन्द्रह": 15, "सोलह": 16,
    "सत्रह": 17, "अठारह": 18, "उन्नीस": 19,
    "बीस": 20, "इक्कीस": 21, "बाईस": 22, "तेईस": 23, "चौबीस": 24, "पच्चीस": 25, "छब्बीस": 26, "सत्ताईस": 27,
    "अट्ठाईस": 28, "उनतीस": 29, "तीस": 30, "चालीस": 40, "पचास": 50, "साठ": 60, "सत्तर": 70, "अस्सी": 80,
    "नब्बे": 90,
}
MULTIPLIERS = {"सौ": 100, "हजार": 1000, "हज़ार": 1000}
IDIOM_PATTERNS = {
    "दो-चार", "चार-पांच", "चार-पाँच", "एक-दो", "दो-तीन"
}

ENGLISH_ROMAN_WORDS = {
    "interview", "job", "computer", "mobile", "phone", "problem", "solve", "office", "meeting", "project", "bank", "college",
    "market", "doctor", "train", "bus", "film", "online", "payment", "form", "test", "result", "school", "class"
}
ENGLISH_DEVANAGARI_FORMS = {
    "इंटरव्यू": "interview",
    "जॉब": "job",
    "कंप्यूटर": "computer",
    "कम्प्यूटर": "computer",
    "मोबाइल": "mobile",
    "फोन": "phone",
    "प्रॉब्लम": "problem",
    "प्राब्लम": "problem",
    "सॉल्व": "solve",
    "ऑफिस": "office",
    "मीटिंग": "meeting",
    "प्रोजेक्ट": "project",
    "बैंक": "bank",
    "कॉलेज": "college",
    "मार्केट": "market",
    "डॉक्टर": "doctor",
    "ट्रेन": "train",
    "बस": "bus",
    "फिल्म": "film",
    "ऑनलाइन": "online",
    "पेमेंट": "payment",
    "फॉर्म": "form",
    "टेस्ट": "test",
    "रिजल्ट": "result",
    "स्कूल": "school",
    "क्लास": "class",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the Step 10 transcript cleanup pipeline.")
    parser.add_argument("--input", required=True, help="Path to raw ASR predictions json/jsonl/csv.")
    parser.add_argument("--output-dir", required=True, help="Directory for cleaned/tagged outputs.")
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
        if isinstance(payload, dict) and isinstance(payload.get("predictions"), list):
            return payload["predictions"]
        raise ValueError("JSON input must be a list or contain a top-level predictions list.")
    if suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            return list(csv.DictReader(handle))
    raise ValueError(f"Unsupported input format: {path.suffix}")


def normalize_text(text: str) -> str:
    return " ".join((text or "").strip().split())


def tokenize(text: str) -> list[str]:
    return [token for token in normalize_text(text).split() if token]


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


def normalize_numbers(text: str) -> tuple[str, list[dict[str, str]], list[dict[str, str]]]:
    tokens = tokenize(text)
    output: list[str] = []
    conversions: list[dict[str, str]] = []
    edge_cases: list[dict[str, str]] = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token in IDIOM_PATTERNS or re.fullmatch(r"[\u0900-\u097F]+-[\u0900-\u097F]+", token or ""):
            edge_cases.append({
                "original": token,
                "decision": "kept_as_is",
                "reason": "Hyphenated phrase may be idiomatic; skipped normalization to avoid incorrect numeric conversion.",
            })
            output.append(token)
            index += 1
            continue

        value, consumed = parse_number_phrase(tokens[index:])
        if consumed > 0 and value is not None:
            original = " ".join(tokens[index:index + consumed])
            output.append(str(value))
            conversions.append({
                "original": original,
                "normalized": str(value),
            })
            index += consumed
            continue

        output.append(token)
        index += 1

    return " ".join(output), conversions, edge_cases


def detect_english_token(token: str) -> tuple[bool, str | None]:
    lowered = token.lower()
    if any("a" <= ch <= "z" for ch in lowered):
        return True, lowered
    if token in ENGLISH_DEVANAGARI_FORMS:
        return True, ENGLISH_DEVANAGARI_FORMS[token]
    best_match = None
    best_score = 0
    for dev_form, english_word in ENGLISH_DEVANAGARI_FORMS.items():
        score = fuzz.ratio(token, dev_form)
        if score > best_score:
            best_score = score
            best_match = english_word
    if best_score >= 88:
        return True, best_match
    return False, None


def tag_english_words(text: str) -> tuple[str, list[dict[str, str]]]:
    tokens = tokenize(text)
    tagged_tokens: list[str] = []
    detected: list[dict[str, str]] = []
    for token in tokens:
        is_english, canonical = detect_english_token(token)
        if is_english:
            tagged_tokens.append(f"[EN]{token}[/EN]")
            detected.append({"token": token, "canonical_english": canonical or token})
        else:
            tagged_tokens.append(token)
    return " ".join(tagged_tokens), detected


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
    cleaned_rows: list[dict[str, Any]] = []
    all_number_examples: list[dict[str, str]] = []
    all_edge_cases: list[dict[str, str]] = []
    all_english_examples: list[dict[str, str]] = []

    for row in rows:
        raw_text = normalize_text(str(row.get("prediction", row.get("text", row.get("transcript", "")))))
        cleaned_text, conversions, edge_cases = normalize_numbers(raw_text)
        tagged_text, detected_english = tag_english_words(cleaned_text)
        cleaned_rows.append(
            {
                "recording_id": row.get("recording_id", row.get("id", "")),
                "raw_transcript": raw_text,
                "cleaned_transcript": cleaned_text,
                "tagged_transcript": tagged_text,
                "number_conversions": conversions,
                "english_detections": detected_english,
            }
        )
        for item in conversions:
            all_number_examples.append({
                "recording_id": str(row.get("recording_id", row.get("id", ""))),
                "before": raw_text,
                "after": cleaned_text,
                "conversion": f"{item['original']} -> {item['normalized']}",
            })
        for item in edge_cases:
            all_edge_cases.append({
                "recording_id": str(row.get("recording_id", row.get("id", ""))),
                "text": raw_text,
                "decision": item["decision"],
                "reason": item["reason"],
            })
        for item in detected_english:
            all_english_examples.append({
                "recording_id": str(row.get("recording_id", row.get("id", ""))),
                "before": cleaned_text,
                "after": tagged_text,
                "token": item["token"],
                "canonical_english": item["canonical_english"],
            })

    summary = {
        "input_rows": len(rows),
        "rows_with_number_conversions": len({item['recording_id'] for item in all_number_examples}),
        "rows_with_english_tags": len({item['recording_id'] for item in all_english_examples}),
        "number_conversion_examples": all_number_examples[:5],
        "edge_case_examples": all_edge_cases[:3],
        "english_tag_examples": all_english_examples[:5],
    }

    write_jsonl(output_dir / "cleanup_pipeline_output.jsonl", cleaned_rows)
    write_csv(output_dir / "cleanup_pipeline_output.csv", cleaned_rows)
    (output_dir / "cleanup_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    report_lines = [
        "# Step 10 Cleanup Pipeline Report",
        "",
        "## Pipeline",
        "",
        "Raw ASR -> tokenize -> detect number phrases -> normalize if safe -> detect English/code-mixed words -> tag output",
        "",
        f"- Input rows: {len(rows)}",
        f"- Rows with number conversions: {summary['rows_with_number_conversions']}",
        f"- Rows with English tags: {summary['rows_with_english_tags']}",
        "",
        "## Number Normalization Examples",
        "",
    ]
    for item in summary["number_conversion_examples"]:
        report_lines.append(f"- Recording ID: {item['recording_id']}")
        report_lines.append(f"- Before: {item['before']}")
        report_lines.append(f"- After: {item['after']}")
        report_lines.append(f"- Conversion: {item['conversion']}")
        report_lines.append("")

    report_lines.extend(["## Tricky Edge Cases", ""])
    if summary["edge_case_examples"]:
        for item in summary["edge_case_examples"]:
            report_lines.append(f"- Recording ID: {item['recording_id']}")
            report_lines.append(f"- Text: {item['text']}")
            report_lines.append(f"- Decision: {item['decision']}")
            report_lines.append(f"- Reason: {item['reason']}")
            report_lines.append("")
    else:
        report_lines.append("- No edge-case examples found.")
        report_lines.append("")

    report_lines.extend(["## English Tagging Examples", ""])
    for item in summary["english_tag_examples"]:
        report_lines.append(f"- Recording ID: {item['recording_id']}")
        report_lines.append(f"- Before: {item['before']}")
        report_lines.append(f"- After: {item['after']}")
        report_lines.append(f"- Detected token: {item['token']} -> {item['canonical_english']}")
        report_lines.append("")

    (output_dir / "cleanup_report.md").write_text("\n".join(report_lines), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
