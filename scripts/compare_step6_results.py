from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create the Step 6 WER comparison table.")
    parser.add_argument("--baseline-summary", required=True)
    parser.add_argument("--finetuned-summary", required=True)
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def main() -> int:
    args = parse_args()
    baseline_summary = load_json(Path(args.baseline_summary).expanduser().resolve())
    finetuned_summary = load_json(Path(args.finetuned_summary).expanduser().resolve())
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    baseline_wer = baseline_summary.get("fleurs_hi_wer")
    finetuned_wer = finetuned_summary.get("fleurs_hi_wer")
    absolute_improvement = None
    relative_improvement = None
    if baseline_wer is not None and finetuned_wer is not None:
        absolute_improvement = baseline_wer - finetuned_wer
        relative_improvement = ((baseline_wer - finetuned_wer) / baseline_wer * 100.0) if baseline_wer else None

    rows = [
        {
            "model": "Whisper-small baseline",
            "dataset": "FLEURS Hindi test",
            "wer": baseline_wer,
        },
        {
            "model": "Whisper-small fine-tuned",
            "dataset": "FLEURS Hindi test",
            "wer": finetuned_wer,
        },
    ]

    with (output_dir / "wer_comparison_table.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["model", "dataset", "wer"])
        writer.writeheader()
        writer.writerows(rows)

    comparison = {
        "rows": rows,
        "absolute_wer_improvement": absolute_improvement,
        "relative_wer_improvement_percent": relative_improvement,
        "baseline_summary_path": str(Path(args.baseline_summary).resolve()),
        "finetuned_summary_path": str(Path(args.finetuned_summary).resolve()),
    }
    (output_dir / "wer_comparison_summary.json").write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    markdown_lines = [
        "# Step 6 Evaluation Report",
        "",
        "| Model | Dataset | WER |",
        "|---|---|---:|",
        f"| Whisper-small baseline | FLEURS Hindi test | {baseline_wer} |",
        f"| Whisper-small fine-tuned | FLEURS Hindi test | {finetuned_wer} |",
        "",
        f"- Absolute WER improvement: {absolute_improvement}",
        f"- Relative WER improvement (%): {relative_improvement}",
    ]
    (output_dir / "wer_comparison_report.md").write_text("\n".join(markdown_lines) + "\n", encoding="utf-8")

    print(json.dumps(comparison, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
