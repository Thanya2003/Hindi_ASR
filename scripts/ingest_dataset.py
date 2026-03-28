from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import urlopen


TEXT_KEYS = (
    "transcript",
    "transcription",
    "text",
    "label",
    "sentence",
    "reference",
    "normalized_text",
)


@dataclass
class DownloadResult:
    path: str | None
    status: str
    error: str | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download Josh Talks ASR assets and create a normalized manifest."
    )
    parser.add_argument("--input", required=True, help="Path to source csv/json/jsonl manifest.")
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory where audio, transcripts, metadata, and normalized manifests will be stored.",
    )
    parser.add_argument(
        "--language",
        default="hi",
        help="Optional language filter. Pass empty string to keep all rows.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on processed rows.")
    parser.add_argument(
        "--audio-template",
        default="",
        help="URL template used when rec_url_gcp is missing. Supports {user_id} and {recording_id}.",
    )
    parser.add_argument(
        "--transcript-template",
        default="",
        help="URL template used when transcription_url is missing. Supports {user_id} and {recording_id}.",
    )
    parser.add_argument(
        "--metadata-template",
        default="",
        help="URL template used when metadata_url is missing. Supports {user_id} and {recording_id}.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Reuse existing downloaded files instead of downloading again.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=60,
        help="HTTP timeout in seconds for each download.",
    )
    return parser.parse_args()


def load_records(path: Path) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            return list(csv.DictReader(handle))
    if suffix == ".jsonl":
        records: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8-sig") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return records
    if suffix == ".json":
        with path.open("r", encoding="utf-8-sig") as handle:
            payload = json.load(handle)
        if isinstance(payload, list):
            return payload
        if isinstance(payload, dict):
            for key in ("records", "data", "items", "rows"):
                value = payload.get(key)
                if isinstance(value, list):
                    return value
        raise ValueError("JSON input must be a list or contain a top-level records/data/items/rows list.")
    raise ValueError(f"Unsupported input format: {path.suffix}")


def normalize_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return str(value).strip()


def file_extension_from_url(url: str, default: str) -> str:
    parsed = urlparse(url)
    suffix = Path(parsed.path).suffix
    return suffix if suffix else default


def safe_name(value: str, fallback: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_")
    return cleaned or fallback


def resolve_url(record: dict[str, Any], direct_key: str, template: str) -> str:
    direct_value = normalize_value(record.get(direct_key))
    if direct_value:
        return direct_value
    if not template:
        return ""
    return template.format(
        user_id=normalize_value(record.get("user_id")),
        recording_id=normalize_value(record.get("recording_id")),
    )


def fetch_to_file(url: str, destination: Path, timeout: int, skip_existing: bool) -> DownloadResult:
    if not url:
        return DownloadResult(path=None, status="missing_url", error="No URL available.")

    if skip_existing and destination.exists():
        return DownloadResult(path=str(destination), status="reused")

    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urlopen(url, timeout=timeout) as response:
            destination.write_bytes(response.read())
        return DownloadResult(path=str(destination), status="downloaded")
    except HTTPError as exc:
        return DownloadResult(path=None, status="http_error", error=f"{exc.code} {exc.reason}")
    except URLError as exc:
        return DownloadResult(path=None, status="url_error", error=str(exc.reason))
    except Exception as exc:  # pragma: no cover
        return DownloadResult(path=None, status="download_error", error=str(exc))


def find_transcript_text(payload: Any) -> str:
    if isinstance(payload, dict):
        for key in TEXT_KEYS:
            value = payload.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        for value in payload.values():
            text = find_transcript_text(value)
            if text:
                return text
    elif isinstance(payload, list):
        for item in payload:
            text = find_transcript_text(item)
            if text:
                return text
    elif isinstance(payload, str) and payload.strip():
        return payload.strip()
    return ""


def extract_transcript(transcript_file: Path) -> tuple[str, str | None]:
    if not transcript_file.exists():
        return "", "Transcript file not found."
    try:
        payload = json.loads(transcript_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        text = transcript_file.read_text(encoding="utf-8", errors="replace").strip()
        return text, None if text else "Transcript file was empty."

    text = find_transcript_text(payload)
    if text:
        return text, None
    return "", "Unable to locate transcript text in JSON payload."


def build_output_paths(output_dir: Path, user_id: str, recording_id: str, audio_url: str) -> dict[str, Path]:
    stem = f"{safe_name(user_id, 'unknown_user')}_{safe_name(recording_id, 'unknown_recording')}"
    audio_ext = file_extension_from_url(audio_url, ".bin")
    return {
        "audio": output_dir / "audio" / f"{stem}{audio_ext}",
        "transcript": output_dir / "transcripts" / f"{stem}.json",
        "metadata": output_dir / "metadata" / f"{stem}.json",
    }


def normalize_record(
    record: dict[str, Any],
    output_dir: Path,
    audio_template: str,
    transcript_template: str,
    metadata_template: str,
    timeout: int,
    skip_existing: bool,
) -> dict[str, Any]:
    user_id = normalize_value(record.get("user_id")) or "unknown_user"
    recording_id = normalize_value(record.get("recording_id")) or "unknown_recording"
    language = normalize_value(record.get("language"))
    duration = normalize_value(record.get("duration"))

    audio_url = resolve_url(record, "rec_url_gcp", audio_template)
    transcript_url = resolve_url(record, "transcription_url", transcript_template)
    metadata_url = resolve_url(record, "metadata_url", metadata_template)

    paths = build_output_paths(output_dir, user_id, recording_id, audio_url)

    audio_result = fetch_to_file(audio_url, paths["audio"], timeout, skip_existing)
    transcript_result = fetch_to_file(transcript_url, paths["transcript"], timeout, skip_existing)
    metadata_result = fetch_to_file(metadata_url, paths["metadata"], timeout, skip_existing)

    transcript_text = ""
    transcript_error = None
    if transcript_result.path:
        transcript_text, transcript_error = extract_transcript(Path(transcript_result.path))

    return {
        "speaker_id": user_id,
        "recording_id": recording_id,
        "language": language,
        "duration": duration,
        "audio_path": audio_result.path or "",
        "transcript": transcript_text,
        "audio_url": audio_url,
        "transcription_url": transcript_url,
        "metadata_url": metadata_url,
        "audio_status": audio_result.status,
        "transcript_status": transcript_result.status,
        "metadata_status": metadata_result.status,
        "audio_error": audio_result.error or "",
        "transcript_error": transcript_error or transcript_result.error or "",
        "metadata_error": metadata_result.error or "",
    }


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

    records = load_records(input_path)
    normalized_rows: list[dict[str, Any]] = []

    for record in records:
        record_language = normalize_value(record.get("language"))
        if args.language and record_language and record_language != args.language:
            continue
        normalized_rows.append(
            normalize_record(
                record=record,
                output_dir=output_dir,
                audio_template=args.audio_template,
                transcript_template=args.transcript_template,
                metadata_template=args.metadata_template,
                timeout=args.timeout,
                skip_existing=args.skip_existing,
            )
        )
        if args.limit is not None and len(normalized_rows) >= args.limit:
            break

    jsonl_path = output_dir / "normalized_manifest.jsonl"
    csv_path = output_dir / "normalized_manifest.csv"
    write_jsonl(jsonl_path, normalized_rows)
    write_csv(csv_path, normalized_rows)

    downloaded = sum(row["audio_status"] == "downloaded" for row in normalized_rows)
    reused = sum(row["audio_status"] == "reused" for row in normalized_rows)
    print(f"Processed rows: {len(normalized_rows)}")
    print(f"Audio downloaded: {downloaded}")
    print(f"Audio reused: {reused}")
    print(f"Manifest JSONL: {jsonl_path}")
    print(f"Manifest CSV: {csv_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
