from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


FIX_LIBRARY = {
    "number_recognition_errors": {
        "title": "Number normalization post-processing",
        "proposal": "Add a safe Hindi number normalization pass that converts spoken number words into canonical digits after ASR decoding, while skipping idioms and hyphenated expressions.",
        "why": "A large share of numeric mistakes come from inconsistent spoken-word vs digit rendering, which can often be fixed without retraining the acoustic model.",
        "implementation_status": "implemented_in_step9",
    },
    "hindi_english_code_mixing_errors": {
        "title": "Code-mixed lexicon and English tagging",
        "proposal": "Add a code-mixed lexicon plus English-word tagging so Roman-script or English-origin words in Hindi conversation are normalized consistently before downstream use.",
        "why": "Code-mixed speech causes unstable script choices and token boundaries; a lexicon/tagger can reduce these errors even when the acoustic model is unchanged.",
        "implementation_status": "proposed_only",
    },
    "named_entity_or_content_word_mistakes": {
        "title": "Named-entity hotword biasing",
        "proposal": "Build a hotword list from frequent names, places, and domain vocabulary, then use decoder biasing or targeted rescoring for those tokens.",
        "why": "Rare content words and named entities are often low-frequency for the base model and benefit from explicit lexical support.",
        "implementation_status": "proposed_only",
    },
    "morphology_or_inflection_mistakes": {
        "title": "Morphology-aware rescoring",
        "proposal": "Add a lightweight Hindi language-model or confusion-set rescoring layer to prefer grammatically plausible inflections when acoustics are ambiguous.",
        "why": "Inflection errors often survive acoustic fine-tuning because the issue is decoder preference rather than raw speech recognition.",
        "implementation_status": "proposed_only",
    },
    "homophone_or_phonetic_confusion": {
        "title": "Confusion-set rescoring",
        "proposal": "Create phonetic confusion sets and rescore near-homophone alternatives using local lexical context.",
        "why": "Similar-sounding Hindi words often need context-aware rescoring instead of more audio alone.",
        "implementation_status": "proposed_only",
    },
    "deletion_of_short_function_words": {
        "title": "Short-word preservation bias",
        "proposal": "Tune decoding or add a lightweight correction pass that restores likely dropped function words when the surrounding context strongly implies them.",
        "why": "Short grammatical words are often low-energy and dropped by ASR despite otherwise correct content recognition.",
        "implementation_status": "proposed_only",
    },
    "insertion_noise": {
        "title": "Insertion suppression and confidence filtering",
        "proposal": "Use confidence-aware filtering or beam rescoring to suppress extra tokens that appear in low-confidence regions.",
        "why": "Insertion-heavy errors often come from decoder over-generation or noisy segments rather than missing vocabulary.",
        "implementation_status": "proposed_only",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Propose Step 9 fixes for the top 3 error types.")
    parser.add_argument("--taxonomy", required=True, help="Path to Step 8 error_taxonomy.json")
    parser.add_argument("--output-dir", required=True, help="Directory for fix proposal outputs")
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def main() -> int:
    args = parse_args()
    taxonomy = load_json(Path(args.taxonomy).expanduser().resolve())
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    frequencies = taxonomy.get("category_frequencies", {})
    ordered_types = list(frequencies.keys())[:3]
    proposals = []
    for error_type in ordered_types:
        template = FIX_LIBRARY.get(error_type, {
            "title": error_type.replace("_", " ").title(),
            "proposal": "Add a targeted post-processing or rescoring step specific to this error pattern.",
            "why": "This category appears frequently enough to justify a focused fix.",
            "implementation_status": "proposed_only",
        })
        proposals.append(
            {
                "error_type": error_type,
                "frequency": frequencies.get(error_type, 0),
                **template,
            }
        )

    summary = {
        "top_3_error_types": ordered_types,
        "proposals": proposals,
        "implemented_fix": next((item["error_type"] for item in proposals if item["implementation_status"] == "implemented_in_step9"), None),
    }
    (output_dir / "step9_fix_proposals.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    report_lines = [
        "# Step 9 Fix Proposals",
        "",
    ]
    for item in proposals:
        report_lines.append(f"## {item['title']}")
        report_lines.append("")
        report_lines.append(f"- Error type: {item['error_type']}")
        report_lines.append(f"- Frequency: {item['frequency']}")
        report_lines.append(f"- Proposed fix: {item['proposal']}")
        report_lines.append(f"- Why this should help: {item['why']}")
        report_lines.append(f"- Status: {item['implementation_status']}")
        report_lines.append("")

    (output_dir / "step9_fix_proposals.md").write_text("\n".join(report_lines), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
