from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from jiwer import wer
from transformers import WhisperForConditionalGeneration, WhisperProcessor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a fine-tuned Whisper checkpoint on a local manifest.")
    parser.add_argument("--model-dir", required=True, help="Path to the fine-tuned checkpoint directory.")
    parser.add_argument("--manifest", required=True, help="Path to validation or test jsonl manifest.")
    parser.add_argument("--output-path", required=True, help="Where to write the evaluation summary JSON.")
    parser.add_argument("--language", default="hindi")
    parser.add_argument("--task", default="transcribe", choices=("transcribe", "translate"))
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


def resample_audio(audio: np.ndarray, source_rate: int, target_rate: int = 16000) -> np.ndarray:
    if source_rate == target_rate:
        return audio.astype(np.float32)
    duration = len(audio) / float(source_rate)
    target_length = max(1, int(round(duration * target_rate)))
    source_positions = np.linspace(0.0, 1.0, num=len(audio), endpoint=False)
    target_positions = np.linspace(0.0, 1.0, num=target_length, endpoint=False)
    return np.interp(target_positions, source_positions, audio).astype(np.float32)


def load_audio(path: str) -> np.ndarray:
    audio, source_rate = sf.read(path, dtype="float32")
    if getattr(audio, "ndim", 1) > 1:
        audio = audio.mean(axis=1)
    if source_rate != 16000:
        audio = resample_audio(audio, source_rate, 16000)
    return audio


def main() -> int:
    args = parse_args()
    manifest_path = Path(args.manifest).expanduser().resolve()
    output_path = Path(args.output_path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    processor = WhisperProcessor.from_pretrained(args.model_dir)
    model = WhisperForConditionalGeneration.from_pretrained(args.model_dir)
    model.eval()
    if torch.cuda.is_available():
        model = model.to("cuda")

    rows = load_jsonl(manifest_path)
    refs: list[str] = []
    preds: list[str] = []
    predictions: list[dict[str, Any]] = []

    for row in rows:
        audio = load_audio(str(row["audio_path"]))
        result = model.generate(
            inputs=processor(audio=audio, sampling_rate=16000, return_tensors="pt").input_features.to(model.device),
            language=args.language,
            task=args.task,
        )
        pred_text = normalize_text(processor.batch_decode(result, skip_special_tokens=True)[0])
        ref_text = normalize_text(str(row.get("transcript", "")))
        refs.append(ref_text)
        preds.append(pred_text)
        predictions.append({
            "recording_id": row.get("recording_id", ""),
            "reference": ref_text,
            "prediction": pred_text,
            "audio_path": row.get("audio_path", ""),
        })

    summary = {
        "model_dir": str(Path(args.model_dir).resolve()),
        "manifest": str(manifest_path),
        "examples": len(predictions),
        "wer": float(wer(refs, preds)) if predictions else None,
    }
    output_path.write_text(json.dumps({"summary": summary, "predictions": predictions}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
