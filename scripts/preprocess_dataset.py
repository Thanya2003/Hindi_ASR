from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import statistics
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any


DEVANAGARI_RANGES = (
    ("\u0900", "\u097F"),
    ("\uA8E0", "\uA8FF"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Preprocess a normalized ASR manifest into a Whisper-ready dataset."
    )
    parser.add_argument("--input-manifest", required=True, help="Path to normalized manifest csv/json/jsonl.")
    parser.add_argument("--output-dir", required=True, help="Directory for cleaned audio, manifests, and reports.")
    parser.add_argument("--min-duration", type=float, default=0.7, help="Reject clips shorter than this many seconds.")
    parser.add_argument("--max-duration", type=float, default=30.0, help="Reject clips longer than this many seconds.")
    parser.add_argument("--min-chars", type=int, default=2, help="Reject transcripts shorter than this many chars.")
    parser.add_argument(
        "--validation-ratio",
        type=float,
        default=0.1,
        help="Fraction of accepted records assigned to validation.",
    )
    parser.add_argument(
        "--target-format",
        choices=("wav", "flac"),
        default="wav",
        help="Converted audio format.",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=16000,
        help="Target sample rate for converted audio.",
    )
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
        raise ValueError("JSON manifest must contain a list of records.")
    raise ValueError(f"Unsupported manifest format: {path.suffix}")


def normalize_string(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return str(value).strip()


def looks_like_devanagari(char: str) -> bool:
    return any(start <= char <= end for start, end in DEVANAGARI_RANGES)


def clean_transcript(text: str) -> str:
    normalized = unicodedata.normalize("NFC", text)
    normalized = normalized.replace("\ufeff", " ")
    normalized = normalized.replace("’", "'").replace("‘", "'")
    normalized = normalized.replace("“", '"').replace("”", '"')
    normalized = re.sub(r"[\x00-\x1F\x7F]", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized


def transcript_stats(text: str) -> dict[str, float]:
    chars = len(text)
    words = len(text.split())
    devanagari_chars = sum(1 for ch in text if looks_like_devanagari(ch))
    ratio = (devanagari_chars / chars) if chars else 0.0
    return {
        "char_count": chars,
        "word_count": words,
        "devanagari_ratio": ratio,
    }


def parse_duration(value: Any) -> float | None:
    raw = normalize_string(value)
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def import_audio_libs() -> tuple[Any, Any]:
    try:
        import torch
        import torchaudio
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "torchaudio/torch are required in the project environment to run preprocessing."
        ) from exc
    return torch, torchaudio


def convert_audio(
    source_path: Path,
    destination_path: Path,
    sample_rate: int,
) -> tuple[float | None, str | None]:
    torch, torchaudio = import_audio_libs()
    try:
        waveform, src_rate = torchaudio.load(str(source_path))
    except Exception as exc:
        return None, f"Failed to load audio: {exc}"

    try:
        if waveform.numel() == 0:
            return None, "Audio file contained no samples."

        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)

        if src_rate != sample_rate:
            waveform = torchaudio.functional.resample(waveform, src_rate, sample_rate)

        duration_seconds = waveform.shape[-1] / float(sample_rate)
        destination_path.parent.mkdir(parents=True, exist_ok=True)
        torchaudio.save(str(destination_path), waveform, sample_rate)
        return duration_seconds, None
    except Exception as exc:
        return None, f"Failed to convert audio: {exc}"


def stable_split(speaker_id: str, recording_id: str, validation_ratio: float) -> str:
    key = f"{speaker_id}:{recording_id}".encode("utf-8")
    bucket = int(hashlib.sha1(key).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "validation" if bucket < validation_ratio else "train"


def alignment_flag(duration: float, word_count: int) -> str:
    if duration <= 0:
        return "invalid_duration"
    words_per_second = word_count / duration if duration else 0.0
    if word_count == 0:
        return "empty_transcript"
    if words_per_second < 0.35:
        return "too_few_words_for_duration"
    if words_per_second > 4.0:
        return "too_many_words_for_duration"
    return "ok"


def reason_join(parts: list[str]) -> str:
    return "; ".join(part for part in parts if part)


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


def write_report_markdown(path: Path, report: dict[str, Any], rejected_examples: list[dict[str, Any]]) -> None:
    lines = [
        "# Preprocessing Report",
        "",
        f"- Input rows: {report['input_rows']}",
        f"- Accepted rows: {report['accepted_rows']}",
        f"- Rejected rows: {report['rejected_rows']}",
        f"- Train rows: {report['train_rows']}",
        f"- Validation rows: {report['validation_rows']}",
        f"- Mean accepted duration: {report['mean_duration_seconds']}",
        f"- Median accepted duration: {report['median_duration_seconds']}",
        f"- Mean accepted transcript chars: {report['mean_transcript_chars']}",
        "",
        "## Rejection Reasons",
        "",
    ]
    for reason, count in report["rejection_breakdown"].items():
        lines.append(f"- {reason}: {count}")

    lines.extend(["", "## Sample Rejections", ""])
    if rejected_examples:
        for item in rejected_examples:
            lines.append(
                f"- {item['recording_id']} ({item['speaker_id']}): {item['rejection_reason']}"
            )
    else:
        lines.append("- None")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    input_manifest = Path(args.input_manifest).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = load_rows(input_manifest)
    accepted_rows: list[dict[str, Any]] = []
    rejected_rows: list[dict[str, Any]] = []
    rejection_counter: Counter[str] = Counter()

    cleaned_audio_dir = output_dir / "audio"

    for row in rows:
        speaker_id = normalize_string(row.get("speaker_id") or row.get("user_id")) or "unknown_user"
        recording_id = normalize_string(row.get("recording_id")) or "unknown_recording"
        transcript = clean_transcript(normalize_string(row.get("transcript")))
        transcript_info = transcript_stats(transcript)
        raw_duration = parse_duration(row.get("duration"))
        audio_path_value = normalize_string(row.get("audio_path"))
        audio_status = normalize_string(row.get("audio_status"))

        reasons: list[str] = []
        if not audio_path_value:
            reasons.append("missing_audio_path")
        if audio_status and audio_status not in {"downloaded", "reused"}:
            reasons.append("audio_not_downloaded")
        if transcript_info["char_count"] < args.min_chars:
            reasons.append("transcript_too_short")

        source_audio_path = Path(audio_path_value) if audio_path_value else None
        if source_audio_path and not source_audio_path.exists():
            reasons.append("audio_file_missing")

        converted_path = cleaned_audio_dir / f"{speaker_id}_{recording_id}.{args.target_format}"
        converted_duration = None
        audio_error = None
        if not reasons and source_audio_path is not None:
            converted_duration, audio_error = convert_audio(
                source_path=source_audio_path,
                destination_path=converted_path,
                sample_rate=args.sample_rate,
            )
            if audio_error:
                reasons.append("audio_conversion_failed")

        final_duration = converted_duration if converted_duration is not None else raw_duration
        if final_duration is None:
            reasons.append("missing_duration")
        else:
            if final_duration < args.min_duration:
                reasons.append("duration_too_short")
            if final_duration > args.max_duration:
                reasons.append("duration_too_long")

        if not transcript:
            reasons.append("empty_transcript")

        alignment = alignment_flag(final_duration or 0.0, int(transcript_info["word_count"]))
        if alignment != "ok":
            reasons.append(f"alignment_{alignment}")

        if reasons:
            rejection_reason = reason_join(reasons)
            rejection_counter.update(reasons)
            rejected_rows.append(
                {
                    **row,
                    "speaker_id": speaker_id,
                    "recording_id": recording_id,
                    "normalized_transcript": transcript,
                    "rejection_reason": rejection_reason,
                    "audio_error": audio_error or normalize_string(row.get("audio_error")),
                }
            )
            continue

        split = stable_split(speaker_id, recording_id, args.validation_ratio)
        accepted_rows.append(
            {
                "speaker_id": speaker_id,
                "recording_id": recording_id,
                "audio_path": str(converted_path),
                "transcript": transcript,
                "duration": round(final_duration or 0.0, 4),
                "split": split,
                "language": normalize_string(row.get("language")) or "hi",
                "char_count": int(transcript_info["char_count"]),
                "word_count": int(transcript_info["word_count"]),
                "devanagari_ratio": round(transcript_info["devanagari_ratio"], 4),
                "source_audio_path": audio_path_value,
                "audio_url": normalize_string(row.get("audio_url")),
                "transcription_url": normalize_string(row.get("transcription_url")),
                "metadata_url": normalize_string(row.get("metadata_url")),
            }
        )

    train_rows = [row for row in accepted_rows if row["split"] == "train"]
    validation_rows = [row for row in accepted_rows if row["split"] == "validation"]

    durations = [float(row["duration"]) for row in accepted_rows]
    transcript_chars = [int(row["char_count"]) for row in accepted_rows]

    report = {
        "input_rows": len(rows),
        "accepted_rows": len(accepted_rows),
        "rejected_rows": len(rejected_rows),
        "train_rows": len(train_rows),
        "validation_rows": len(validation_rows),
        "sample_rate": args.sample_rate,
        "target_format": args.target_format,
        "mean_duration_seconds": round(statistics.mean(durations), 4) if durations else 0.0,
        "median_duration_seconds": round(statistics.median(durations), 4) if durations else 0.0,
        "mean_transcript_chars": round(statistics.mean(transcript_chars), 2) if transcript_chars else 0.0,
        "rejection_breakdown": dict(rejection_counter.most_common()),
    }

    write_jsonl(output_dir / "clean_manifest.jsonl", accepted_rows)
    write_jsonl(output_dir / "train.jsonl", train_rows)
    write_jsonl(output_dir / "validation.jsonl", validation_rows)
    write_csv(output_dir / "clean_manifest.csv", accepted_rows)
    write_jsonl(output_dir / "rejected_manifest.jsonl", rejected_rows)
    (output_dir / "preprocessing_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_report_markdown(
        output_dir / "preprocessing_report.md",
        report,
        rejected_rows[:10],
    )

    print(f"Input rows: {len(rows)}")
    print(f"Accepted rows: {len(accepted_rows)}")
    print(f"Rejected rows: {len(rejected_rows)}")
    print(f"Train rows: {len(train_rows)}")
    print(f"Validation rows: {len(validation_rows)}")
    print(f"Clean manifest: {output_dir / 'clean_manifest.jsonl'}")
    print(f"Report: {output_dir / 'preprocessing_report.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
