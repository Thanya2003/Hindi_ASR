from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a Step 8 error taxonomy from sampled ASR errors.")
    parser.add_argument("--sampled-errors", required=True, help="Path to sampled_error_examples.jsonl from Step 7.")
    parser.add_argument("--output-dir", required=True, help="Directory for taxonomy outputs.")
    parser.add_argument("--examples-per-category", type=int, default=5, help="Maximum examples per category.")
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def taxonomy_title(error_type: str) -> str:
    mapping = {
        "number_recognition_errors": "Number Recognition Errors",
        "hindi_english_code_mixing_errors": "Hindi-English Code-Mixing Errors",
        "named_entity_or_content_word_mistakes": "Named Entity or Content Word Mistakes",
        "morphology_or_inflection_mistakes": "Morphology / Inflection Mistakes",
        "homophone_or_phonetic_confusion": "Homophone / Phonetic Confusion",
        "deletion_of_short_function_words": "Deletion of Short Function Words",
        "insertion_noise": "Insertion Noise",
    }
    return mapping.get(error_type, error_type.replace("_", " ").title())


def main() -> int:
    args = parse_args()
    sampled_errors = load_jsonl(Path(args.sampled_errors).expanduser().resolve())
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in sampled_errors:
        grouped[str(row.get("error_type", "uncategorized"))].append(row)

    frequencies = Counter(row.get("error_type", "uncategorized") for row in sampled_errors)
    taxonomy = []
    for error_type, count in frequencies.most_common():
        examples = []
        for row in grouped[error_type][: args.examples_per_category]:
            examples.append(
                {
                    "audio_id": row.get("recording_id", ""),
                    "reference": row.get("reference", ""),
                    "prediction": row.get("prediction", ""),
                    "reason": row.get("notes", ""),
                    "likely_cause": row.get("likely_cause", ""),
                    "wer": row.get("wer"),
                }
            )
        taxonomy.append(
            {
                "error_type": error_type,
                "title": taxonomy_title(error_type),
                "count": count,
                "examples": examples,
            }
        )

    summary = {
        "total_sampled_errors": len(sampled_errors),
        "taxonomy_categories": len(taxonomy),
        "category_frequencies": dict(frequencies.most_common()),
        "top_3_error_types": [item["error_type"] for item in taxonomy[:3]],
        "taxonomy": taxonomy,
    }
    (output_dir / "error_taxonomy.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    report_lines = [
        "# Step 8 Error Taxonomy",
        "",
        f"- Total sampled errors analysed: {len(sampled_errors)}",
        f"- Number of taxonomy categories: {len(taxonomy)}",
        "",
    ]
    for item in taxonomy:
        report_lines.append(f"## {item['title']}")
        report_lines.append("")
        report_lines.append(f"- Frequency: {item['count']}")
        report_lines.append("")
        for example in item["examples"]:
            report_lines.append(f"- Audio ID: {example['audio_id']}")
            report_lines.append(f"- Reference: {example['reference']}")
            report_lines.append(f"- Prediction: {example['prediction']}")
            report_lines.append(f"- Reason: {example['reason']}")
            report_lines.append(f"- Likely cause: {example['likely_cause']}")
            report_lines.append("")

    (output_dir / "error_taxonomy_report.md").write_text("\n".join(report_lines), encoding="utf-8")

    print(json.dumps({
        "total_sampled_errors": len(sampled_errors),
        "taxonomy_categories": len(taxonomy),
        "top_3_error_types": summary["top_3_error_types"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
