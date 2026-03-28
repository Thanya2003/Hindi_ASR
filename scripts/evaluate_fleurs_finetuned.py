from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from datasets import Audio, load_dataset
from jiwer import wer
from transformers import WhisperForConditionalGeneration, WhisperProcessor


os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a fine-tuned Whisper checkpoint on Hindi FLEURS.")
    parser.add_argument("--model-dir", required=True, help="Path to the fine-tuned checkpoint directory.")
    parser.add_argument("--output-dir", required=True, help="Directory for predictions and summary files.")
    parser.add_argument("--fleurs-config", default="hi_in")
    parser.add_argument("--language", default="hindi")
    parser.add_argument("--task", default="transcribe", choices=("transcribe", "translate"))
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def normalize_text(text: str) -> str:
    return " ".join((text or "").strip().split())


def load_fleurs_test_split(fleurs_config: str):
    dataset_name = "google/fleurs"
    try:
        return load_dataset(dataset_name, fleurs_config, split="test")
    except Exception:
        return load_dataset(dataset_name, split="test", data_dir=fleurs_config, revision="refs/convert/parquet")


def resample_audio(audio: np.ndarray, source_rate: int, target_rate: int = 16000) -> np.ndarray:
    if source_rate == target_rate:
        return audio.astype(np.float32)
    duration = len(audio) / float(source_rate)
    target_length = max(1, int(round(duration * target_rate)))
    source_positions = np.linspace(0.0, 1.0, num=len(audio), endpoint=False)
    target_positions = np.linspace(0.0, 1.0, num=target_length, endpoint=False)
    return np.interp(target_positions, source_positions, audio).astype(np.float32)


def load_audio_array(audio_source: dict[str, Any]) -> tuple[np.ndarray, str]:
    audio_path = audio_source.get("path") or ""
    if not audio_path:
        raise ValueError("Audio path missing from FLEURS row.")
    audio, sample_rate = sf.read(audio_path, dtype="float32")
    if getattr(audio, "size", 0) == 0:
        raise ValueError(f"Audio file has no samples: {audio_path}")
    if getattr(audio, "ndim", 1) > 1:
        audio = audio.mean(axis=1)
    if sample_rate != 16000:
        audio = resample_audio(audio, sample_rate, 16000)
    return audio, audio_path


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    processor = WhisperProcessor.from_pretrained(args.model_dir)
    model = WhisperForConditionalGeneration.from_pretrained(args.model_dir)
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)

    dataset = load_fleurs_test_split(args.fleurs_config)
    dataset = dataset.cast_column("audio", Audio(sampling_rate=16000, decode=False))
    if args.limit is not None:
        dataset = dataset.select(range(min(args.limit, len(dataset))))

    references: list[str] = []
    hypotheses: list[str] = []
    predictions: list[dict[str, Any]] = []

    for item in dataset:
        audio, audio_path = load_audio_array(item["audio"])
        inputs = processor(audio=audio, sampling_rate=16000, return_tensors="pt").input_features.to(model.device)
        generated_ids = model.generate(inputs=inputs)
        prediction = normalize_text(processor.batch_decode(generated_ids, skip_special_tokens=True)[0])
        reference = normalize_text(str(item.get("transcription", "")))
        references.append(reference)
        hypotheses.append(prediction)
        predictions.append(
            {
                "id": item.get("id", ""),
                "reference": reference,
                "prediction": prediction,
                "path": audio_path,
            }
        )

    fleurs_wer = float(wer(references, hypotheses)) if predictions else None
    write_jsonl(output_dir / "finetuned_fleurs_hi_predictions.jsonl", predictions)

    summary = {
        "model_dir": str(Path(args.model_dir).resolve()),
        "fleurs_config": args.fleurs_config,
        "language": args.language,
        "task": args.task,
        "fleurs_test_rows": len(predictions),
        "fleurs_hi_wer": fleurs_wer,
        "device": device,
    }
    (output_dir / "finetuned_fleurs_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    report_lines = [
        "# Fine-Tuned Whisper FLEURS Report",
        "",
        f"- Model dir: {summary['model_dir']}",
        f"- FLEURS config: {args.fleurs_config}",
        f"- Test rows: {len(predictions)}",
        f"- WER on FLEURS Hindi: {fleurs_wer}",
        f"- Device: {device}",
    ]
    (output_dir / "finetuned_fleurs_report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
