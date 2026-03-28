from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import unicodedata
from pathlib import Path
from typing import Any


# Avoid noisy Windows cache warnings when symlinks are unavailable.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run pretrained Whisper-small on the local dataset and FLEURS Hindi test split."
    )
    parser.add_argument("--clean-manifest", required=True, help="Path to Step 3 clean manifest jsonl/csv/json.")
    parser.add_argument("--output-dir", required=True, help="Directory for predictions and reports.")
    parser.add_argument("--model-name", default="small", help="Whisper model name. Default: small")
    parser.add_argument("--language", default="Hindi", help="Whisper language hint.")
    parser.add_argument("--task", default="transcribe", choices=("transcribe", "translate"))
    parser.add_argument("--dataset-limit", type=int, default=None, help="Optional cap for local manifest rows.")
    parser.add_argument("--fleurs-limit", type=int, default=None, help="Optional cap for FLEURS test rows.")
    parser.add_argument("--fleurs-config", default="hi_in", help="Hugging Face FLEURS config. Default: hi_in")
    return parser.parse_args()


def load_rows(path: Path) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            return list(csv.DictReader(handle))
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
        raise ValueError("JSON manifest must contain a list of rows.")
    raise ValueError(f"Unsupported manifest format: {path.suffix}")


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text or "")
    text = text.replace("\ufeff", " ")
    text = " ".join(text.split())
    return text.strip()


def load_dependencies() -> tuple[Any, Any, Any, Any, Any, Any, Any]:
    try:
        import numpy as np
        import soundfile as sf
        import whisper
        from datasets import Audio, load_dataset
        from jiwer import wer
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "The environment must include numpy, soundfile, whisper, datasets, and jiwer to run Step 4."
        ) from exc
    return np, sf, whisper, load_dataset, Audio, wer, None


def transcribe_local_dataset(
    model: Any,
    rows: list[dict[str, Any]],
    language: str,
    task: str,
    fp16: bool,
) -> list[dict[str, Any]]:
    predictions: list[dict[str, Any]] = []
    for row in rows:
        audio_path = normalize_text(str(row.get("audio_path", "")))
        reference = normalize_text(str(row.get("transcript", "")))
        result = model.transcribe(audio_path, language=language, task=task, fp16=fp16)
        predictions.append(
            {
                "speaker_id": row.get("speaker_id", ""),
                "recording_id": row.get("recording_id", ""),
                "audio_path": audio_path,
                "reference": reference,
                "prediction": normalize_text(result.get("text", "")),
                "duration": row.get("duration", ""),
            }
        )
    return predictions


def load_fleurs_test_split(load_dataset: Any, fleurs_config: str) -> Any:
    dataset_name = "google/fleurs"
    try:
        return load_dataset(dataset_name, fleurs_config, split="test")
    except Exception:
        return load_dataset(dataset_name, split="test", data_dir=fleurs_config, revision="refs/convert/parquet")


def resample_audio(np: Any, audio: Any, source_rate: int, target_rate: int = 16000) -> Any:
    if source_rate == target_rate:
        return audio.astype("float32")
    duration = len(audio) / float(source_rate)
    target_length = max(1, int(round(duration * target_rate)))
    source_positions = np.linspace(0.0, 1.0, num=len(audio), endpoint=False)
    target_positions = np.linspace(0.0, 1.0, num=target_length, endpoint=False)
    return np.interp(target_positions, source_positions, audio).astype("float32")


def load_audio_array(np: Any, sf: Any, audio_source: dict[str, Any]) -> tuple[Any, str]:
    audio_path = audio_source.get("path") or ""
    if not audio_path:
        raise ValueError("Audio path missing from FLEURS row.")
    audio, sample_rate = sf.read(audio_path, dtype="float32")
    if getattr(audio, "size", 0) == 0:
        raise ValueError(f"Audio file has no samples: {audio_path}")
    if getattr(audio, "ndim", 1) > 1:
        audio = audio.mean(axis=1)
    if sample_rate != 16000:
        audio = resample_audio(np, audio, sample_rate, 16000)
    return audio, audio_path


def transcribe_fleurs(
    model: Any,
    np: Any,
    sf: Any,
    load_dataset: Any,
    audio_feature: Any,
    wer_metric: Any,
    language: str,
    task: str,
    fleurs_config: str,
    fleurs_limit: int | None,
    fp16: bool,
) -> tuple[list[dict[str, Any]], float]:
    dataset = load_fleurs_test_split(load_dataset, fleurs_config)
    dataset = dataset.cast_column("audio", audio_feature(sampling_rate=16000, decode=False))
    if fleurs_limit is not None:
        dataset = dataset.select(range(min(fleurs_limit, len(dataset))))

    predictions: list[dict[str, Any]] = []
    references: list[str] = []
    hypotheses: list[str] = []

    for item in dataset:
        audio, audio_path = load_audio_array(np, sf, item["audio"])
        result = model.transcribe(audio, language=language, task=task, fp16=fp16)
        reference = normalize_text(str(item.get("transcription", "")))
        hypothesis = normalize_text(result.get("text", ""))
        references.append(reference)
        hypotheses.append(hypothesis)
        predictions.append(
            {
                "id": item.get("id", ""),
                "reference": reference,
                "prediction": hypothesis,
                "path": audio_path,
            }
        )

    return predictions, float(wer_metric(references, hypotheses))


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    args = parse_args()
    clean_manifest = Path(args.clean_manifest).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = load_rows(clean_manifest)
    if args.dataset_limit is not None:
        rows = rows[: args.dataset_limit]

    np, sf, whisper, load_dataset, audio_feature, wer_metric, _ = load_dependencies()
    model = whisper.load_model(args.model_name)
    use_fp16 = False

    dataset_predictions = transcribe_local_dataset(
        model=model,
        rows=rows,
        language=args.language,
        task=args.task,
        fp16=use_fp16,
    )

    fleurs_predictions, fleurs_wer = transcribe_fleurs(
        model=model,
        np=np,
        sf=sf,
        load_dataset=load_dataset,
        audio_feature=audio_feature,
        wer_metric=wer_metric,
        language=args.language,
        task=args.task,
        fleurs_config=args.fleurs_config,
        fleurs_limit=args.fleurs_limit,
        fp16=use_fp16,
    )

    write_jsonl(output_dir / "baseline_dataset_predictions.jsonl", dataset_predictions)
    write_jsonl(output_dir / "baseline_fleurs_hi_predictions.jsonl", fleurs_predictions)

    summary = {
        "model_name": args.model_name,
        "task": args.task,
        "language": args.language,
        "local_dataset_rows": len(dataset_predictions),
        "fleurs_test_rows": len(fleurs_predictions),
        "fleurs_hi_wer": round(fleurs_wer, 6),
        "fp16_available": use_fp16,
    }
    (output_dir / "baseline_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    report_lines = [
        "# Baseline Whisper-small Report",
        "",
        f"- Model: {args.model_name}",
        f"- Task: {args.task}",
        f"- Language hint: {args.language}",
        f"- Local dataset predictions: {len(dataset_predictions)}",
        f"- FLEURS Hindi test predictions: {len(fleurs_predictions)}",
        f"- Baseline WER on FLEURS Hindi: {round(fleurs_wer, 6)}",
        f"- CUDA available: {use_fp16}",
    ]
    (output_dir / "baseline_report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    print(f"Local dataset predictions: {len(dataset_predictions)}")
    print(f"FLEURS Hindi test predictions: {len(fleurs_predictions)}")
    print(f"Baseline WER on FLEURS Hindi: {round(fleurs_wer, 6)}")
    print(f"Summary: {output_dir / 'baseline_summary.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
