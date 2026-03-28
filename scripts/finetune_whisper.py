from __future__ import annotations

import argparse
import json
import math
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from datasets import Dataset
from jiwer import wer
from transformers import (
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    WhisperFeatureExtractor,
    WhisperForConditionalGeneration,
    WhisperProcessor,
    WhisperTokenizer,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune Whisper-small on the cleaned Hindi dataset.")
    parser.add_argument("--train-manifest", required=True, help="Path to train.jsonl produced by Step 3.")
    parser.add_argument("--validation-manifest", required=True, help="Path to validation.jsonl produced by Step 3.")
    parser.add_argument("--output-dir", required=True, help="Directory for checkpoints, logs, and the final model.")
    parser.add_argument("--model-name", default="openai/whisper-small", help="Base Whisper checkpoint.")
    parser.add_argument("--language", default="hindi", help="Whisper language token.")
    parser.add_argument("--task", default="transcribe", choices=("transcribe", "translate"))
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--max-duration", type=float, default=30.0)
    parser.add_argument("--per-device-train-batch-size", type=int, default=4)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--eval-steps", type=int, default=100)
    parser.add_argument("--save-steps", type=int, default=100)
    parser.add_argument("--logging-steps", type=int, default=25)
    parser.add_argument("--save-total-limit", type=int, default=2)
    parser.add_argument("--generation-max-length", type=int, default=225)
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


def resample_audio(audio: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    if source_rate == target_rate:
        return audio.astype(np.float32)
    duration = len(audio) / float(source_rate)
    target_length = max(1, int(round(duration * target_rate)))
    source_positions = np.linspace(0.0, 1.0, num=len(audio), endpoint=False)
    target_positions = np.linspace(0.0, 1.0, num=target_length, endpoint=False)
    return np.interp(target_positions, source_positions, audio).astype(np.float32)


def load_audio(path: str, sample_rate: int) -> np.ndarray:
    audio, source_rate = sf.read(path, dtype="float32")
    if getattr(audio, "ndim", 1) > 1:
        audio = audio.mean(axis=1)
    if source_rate != sample_rate:
        audio = resample_audio(audio, source_rate, sample_rate)
    return audio


def build_dataset(manifest_path: Path) -> Dataset:
    rows = load_jsonl(manifest_path)
    usable_rows = []
    for row in rows:
        audio_path = str(row.get("audio_path", "")).strip()
        transcript = normalize_text(str(row.get("transcript", "")))
        if audio_path and transcript:
            usable_rows.append(
                {
                    "audio_path": audio_path,
                    "transcript": transcript,
                    "duration": float(row.get("duration", 0.0) or 0.0),
                    "recording_id": row.get("recording_id", ""),
                    "speaker_id": row.get("speaker_id", ""),
                }
            )
    return Dataset.from_list(usable_rows)


@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: WhisperProcessor

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        input_features = [{"input_features": feature["input_features"]} for feature in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

        label_features = [{"input_ids": feature["labels"]} for feature in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)

        if (labels[:, 0] == self.processor.tokenizer.bos_token_id).all():
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch


def prepare_dataset(
    dataset: Dataset,
    feature_extractor: WhisperFeatureExtractor,
    tokenizer: WhisperTokenizer,
    sample_rate: int,
    max_duration: float,
) -> Dataset:
    max_samples = int(max_duration * sample_rate)

    def _prepare(example: dict[str, Any]) -> dict[str, Any]:
        audio = load_audio(example["audio_path"], sample_rate)
        if len(audio) > max_samples:
            audio = audio[:max_samples]
        example["input_features"] = feature_extractor(audio, sampling_rate=sample_rate).input_features[0]
        example["labels"] = tokenizer(example["transcript"]).input_ids
        example["input_length"] = len(audio)
        return example

    prepared = dataset.map(_prepare, remove_columns=dataset.column_names)
    prepared = prepared.filter(lambda length: length > 0, input_columns=["input_length"])
    return prepared


def compute_metrics_factory(processor: WhisperProcessor):
    def compute_metrics(pred) -> dict[str, float]:
        pred_ids = pred.predictions
        label_ids = pred.label_ids
        label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
        pred_text = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        label_text = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)
        pred_text = [normalize_text(text) for text in pred_text]
        label_text = [normalize_text(text) for text in label_text]
        return {"wer": float(wer(label_text, pred_text))}

    return compute_metrics


def main() -> int:
    args = parse_args()
    train_manifest = Path(args.train_manifest).expanduser().resolve()
    validation_manifest = Path(args.validation_manifest).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    processor = WhisperProcessor.from_pretrained(args.model_name, language=args.language, task=args.task)
    feature_extractor = processor.feature_extractor
    tokenizer = processor.tokenizer
    model = WhisperForConditionalGeneration.from_pretrained(args.model_name)
    model.generation_config.language = args.language
    model.generation_config.task = args.task
    model.generation_config.forced_decoder_ids = None
    model.config.use_cache = False

    train_raw = build_dataset(train_manifest)
    validation_raw = build_dataset(validation_manifest)
    train_dataset = prepare_dataset(train_raw, feature_extractor, tokenizer, args.sample_rate, args.max_duration)
    validation_dataset = prepare_dataset(validation_raw, feature_extractor, tokenizer, args.sample_rate, args.max_duration)

    data_collator = DataCollatorSpeechSeq2SeqWithPadding(processor=processor)
    compute_metrics = compute_metrics_factory(processor)

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        max_steps=args.max_steps,
        evaluation_strategy="steps",
        eval_steps=args.eval_steps,
        save_steps=args.save_steps,
        logging_steps=args.logging_steps,
        predict_with_generate=True,
        generation_max_length=args.generation_max_length,
        save_total_limit=args.save_total_limit,
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        fp16=torch.cuda.is_available(),
        dataloader_num_workers=0,
        report_to=[],
        remove_unused_columns=False,
        label_names=["labels"],
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        tokenizer=processor.feature_extractor,
    )

    train_result = trainer.train()
    trainer.save_model(str(output_dir / "best_model"))
    processor.save_pretrained(str(output_dir / "best_model"))

    eval_metrics = trainer.evaluate(metric_key_prefix="validation")
    history = trainer.state.log_history
    training_losses = [item["loss"] for item in history if "loss" in item]
    eval_losses = [item["eval_loss"] for item in history if "eval_loss" in item]
    eval_wers = [item["eval_wer"] for item in history if "eval_wer" in item]

    summary = {
        "model_name": args.model_name,
        "language": args.language,
        "task": args.task,
        "train_examples": len(train_dataset),
        "validation_examples": len(validation_dataset),
        "max_steps": args.max_steps,
        "learning_rate": args.learning_rate,
        "fp16_enabled": bool(torch.cuda.is_available()),
        "best_metric": trainer.state.best_metric,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "train_runtime_seconds": train_result.metrics.get("train_runtime", 0.0),
        "train_samples_per_second": train_result.metrics.get("train_samples_per_second", 0.0),
        "final_validation_loss": eval_metrics.get("validation_loss"),
        "final_validation_wer": eval_metrics.get("validation_wer"),
        "mean_training_loss": statistics.mean(training_losses) if training_losses else None,
        "mean_eval_loss": statistics.mean(eval_losses) if eval_losses else None,
        "best_logged_eval_wer": min(eval_wers) if eval_wers else None,
    }
    (output_dir / "training_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "training_history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")

    report_lines = [
        "# Whisper Fine-Tuning Report",
        "",
        f"- Base model: {args.model_name}",
        f"- Language: {args.language}",
        f"- Task: {args.task}",
        f"- Train examples: {len(train_dataset)}",
        f"- Validation examples: {len(validation_dataset)}",
        f"- Best checkpoint: {trainer.state.best_model_checkpoint}",
        f"- Best metric (WER): {trainer.state.best_metric}",
        f"- Final validation loss: {eval_metrics.get('validation_loss')}",
        f"- Final validation WER: {eval_metrics.get('validation_wer')}",
    ]
    (output_dir / "training_report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    print(f"Train examples: {len(train_dataset)}")
    print(f"Validation examples: {len(validation_dataset)}")
    print(f"Best checkpoint: {trainer.state.best_model_checkpoint}")
    print(f"Best WER: {trainer.state.best_metric}")
    print(f"Summary: {output_dir / 'training_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
