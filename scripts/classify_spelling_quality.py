from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

from rapidfuzz import fuzz


DEVANAGARI_RE = re.compile(r'^[\u0900-\u097F]+$')
TOKEN_RE = re.compile(r'[\u0900-\u097F]+|[A-Za-z]+')
NUKTA_CHARS = set('क़ख़ग़ज़ड़ढ़फ़य़')
ENGLISH_ROMAN_WORDS = {
    'interview', 'job', 'computer', 'mobile', 'phone', 'problem', 'solve', 'office', 'meeting', 'project', 'bank', 'college',
    'market', 'doctor', 'train', 'bus', 'film', 'online', 'payment', 'form', 'test', 'result', 'school', 'class'
}
ENGLISH_DEVANAGARI_FORMS = {
    'इंटरव्यू': 'interview', 'जॉब': 'job', 'कंप्यूटर': 'computer', 'कम्प्यूटर': 'computer', 'मोबाइल': 'mobile', 'फोन': 'phone',
    'प्रॉब्लम': 'problem', 'सॉल्व': 'solve', 'ऑफिस': 'office', 'मीटिंग': 'meeting', 'प्रोजेक्ट': 'project', 'बैंक': 'bank',
    'कॉलेज': 'college', 'मार्केट': 'market', 'डॉक्टर': 'doctor', 'ट्रेन': 'train', 'बस': 'bus', 'फिल्म': 'film',
    'ऑनलाइन': 'online', 'पेमेंट': 'payment', 'फॉर्म': 'form', 'टेस्ट': 'test', 'रिजल्ट': 'result', 'स्कूल': 'school', 'क्लास': 'class'
}
COMMON_HINDI_WORDS = {
    'मैं', 'हम', 'आप', 'वह', 'ये', 'यह', 'और', 'लेकिन', 'अगर', 'क्योंकि', 'मेरा', 'मेरी', 'मेरे', 'तुम', 'उसका', 'उनका',
    'है', 'हैं', 'था', 'थी', 'थे', 'हो', 'हूँ', 'को', 'की', 'के', 'का', 'में', 'से', 'पर', 'तो', 'भी', 'नहीं', 'ना', 'या',
    'एक', 'दो', 'तीन', 'चार', 'पांच', 'पाँच', 'छह', 'सात', 'आठ', 'नौ', 'दस', 'आज', 'कल', 'घर', 'काम', 'बात', 'लोग',
    'समय', 'जीवन', 'पानी', 'खाना', 'स्कूल', 'गांव', 'शहर', 'परिवार', 'बच्चे', 'महिला', 'पुरुष', 'सवाल', 'जवाब', 'दुनिया',
    'कहानी', 'वीडियो', 'मुझे', 'तुम्हें', 'उसने', 'हमने', 'किया', 'करना', 'होना', 'जाना', 'आना', 'देखा', 'सुनो', 'बोलो'
}
VALID_BIGRAMS = {'क्र', 'त्र', 'प्र', 'ब्र', 'ग्र', 'श्र', 'क्त', 'ज्ञ', 'त्त', 'द्ध', 'क्क', 'ग्य', 'क्ष'}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Build the Step 11 spelling-quality classifier.')
    parser.add_argument('--input', required=True, help='Path to a word list, transcript manifest, json/jsonl/csv, or plain text file.')
    parser.add_argument('--output-dir', required=True, help='Directory for classifier outputs.')
    parser.add_argument('--low-confidence-review-size', type=int, default=50, help='How many low-confidence words to export for manual review.')
    return parser.parse_args()


def normalize_text(text: str) -> str:
    return ' '.join((text or '').strip().split())


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text or '')


def load_input_words(path: Path) -> list[str]:
    suffix = path.suffix.lower()
    words: list[str] = []
    if suffix in {'.jsonl', '.json', '.csv'}:
        rows = load_rows(path)
        if rows and all(isinstance(row, dict) for row in rows):
            if any('word' in row for row in rows):
                for row in rows:
                    word = normalize_text(str(row.get('word', '')))
                    if word:
                        words.append(word)
            else:
                for row in rows:
                    text = str(row.get('transcript', row.get('reference', row.get('prediction', row.get('text', '')))))
                    words.extend(tokenize(text))
        return words

    content = path.read_text(encoding='utf-8-sig')
    if suffix == '.txt':
        lines = [normalize_text(line) for line in content.splitlines() if normalize_text(line)]
        if all(' ' not in line for line in lines):
            return lines
        for line in lines:
            words.extend(tokenize(line))
        return words

    for line in content.splitlines():
        words.extend(tokenize(line))
    return words


def load_rows(path: Path) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == '.jsonl':
        rows: list[dict[str, Any]] = []
        with path.open('r', encoding='utf-8-sig') as handle:
            for line in handle:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows
    if suffix == '.json':
        payload = json.loads(path.read_text(encoding='utf-8-sig'))
        if isinstance(payload, list):
            return payload
        if isinstance(payload, dict) and isinstance(payload.get('records'), list):
            return payload['records']
        if isinstance(payload, dict) and isinstance(payload.get('predictions'), list):
            return payload['predictions']
        return []
    if suffix == '.csv':
        with path.open('r', encoding='utf-8-sig', newline='') as handle:
            return list(csv.DictReader(handle))
    return []


def detect_english_devanagari(word: str) -> tuple[bool, str | None, float]:
    if word in ENGLISH_DEVANAGARI_FORMS:
        return True, ENGLISH_DEVANAGARI_FORMS[word], 100.0
    best_match = None
    best_score = 0.0
    for dev_word, english_word in ENGLISH_DEVANAGARI_FORMS.items():
        score = fuzz.ratio(word, dev_word)
        if score > best_score:
            best_score = score
            best_match = english_word
    return best_score >= 88.0, best_match, best_score


def devanagari_validity_reason(word: str) -> tuple[bool, str]:
    if word.isascii():
        return False, 'Roman-script token; outside Hindi spelling target unless treated as English/code-mixed.'
    if not DEVANAGARI_RE.fullmatch(word):
        return False, 'Contains characters outside the Devanagari block.'
    if '््' in word or 'ा़' in word or 'िि' in word:
        return False, 'Contains repeated or suspicious Devanagari marks.'
    if len(word) >= 3 and any(pair in word for pair in VALID_BIGRAMS):
        return True, 'Contains a common Devanagari conjunct pattern.'
    return True, 'Word is structurally valid Devanagari.'


def classify_word(word: str, frequency: int) -> dict[str, Any]:
    normalized = normalize_text(word)
    roman = normalized.lower()

    if roman in ENGLISH_ROMAN_WORDS:
        return {
            'word': normalized,
            'label': 'correct spelling',
            'confidence': 'high',
            'reason': 'Known English/code-mixed word in Roman script.',
            'canonical_form': roman,
            'frequency': frequency,
        }

    is_english_deva, canonical_english, english_score = detect_english_devanagari(normalized)
    if is_english_deva:
        confidence = 'high' if english_score >= 96 else 'medium'
        return {
            'word': normalized,
            'label': 'correct spelling',
            'confidence': confidence,
            'reason': f'Detected as an English-origin word written in Devanagari ({canonical_english}).',
            'canonical_form': canonical_english,
            'frequency': frequency,
        }

    valid_deva, validity_reason = devanagari_validity_reason(normalized)
    if not valid_deva:
        return {
            'word': normalized,
            'label': 'incorrect spelling',
            'confidence': 'high',
            'reason': validity_reason,
            'canonical_form': '',
            'frequency': frequency,
        }

    if normalized in COMMON_HINDI_WORDS:
        return {
            'word': normalized,
            'label': 'correct spelling',
            'confidence': 'high',
            'reason': 'Matches the built-in high-frequency Hindi lexicon.',
            'canonical_form': normalized,
            'frequency': frequency,
        }

    best_hindi_match = None
    best_hindi_score = 0.0
    for candidate in COMMON_HINDI_WORDS:
        score = fuzz.ratio(normalized, candidate)
        if score > best_hindi_score:
            best_hindi_score = score
            best_hindi_match = candidate

    if best_hindi_score >= 94 and frequency <= 2:
        return {
            'word': normalized,
            'label': 'incorrect spelling',
            'confidence': 'medium',
            'reason': f'Close to common Hindi word "{best_hindi_match}" with low observed frequency, suggesting a likely typo.',
            'canonical_form': best_hindi_match or '',
            'frequency': frequency,
        }

    if frequency >= 5:
        return {
            'word': normalized,
            'label': 'correct spelling',
            'confidence': 'medium',
            'reason': 'Structurally valid Devanagari token with repeated occurrence in the dataset.',
            'canonical_form': normalized,
            'frequency': frequency,
        }

    confidence = 'low'
    reason = 'Structurally valid token, but not found in the built-in lexicon and not frequent enough for a confident decision.'
    label = 'correct spelling' if best_hindi_score < 90 else 'incorrect spelling'
    if label == 'incorrect spelling':
        reason = f'Looks close to Hindi word "{best_hindi_match}", but the evidence is not strong enough for a confident correction.'

    return {
        'word': normalized,
        'label': label,
        'confidence': confidence,
        'reason': reason,
        'canonical_form': best_hindi_match or normalized,
        'frequency': frequency,
    }


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text('', encoding='utf-8')
        return
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parse_args()
    input_path = Path(args.input).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    words = [word for word in load_input_words(input_path) if normalize_text(word)]
    frequency_counter = Counter(words)
    unique_words = sorted(frequency_counter.keys())

    classified_rows = [classify_word(word, frequency_counter[word]) for word in unique_words]
    low_confidence_rows = [row for row in classified_rows if row['confidence'] == 'low']
    low_confidence_review = low_confidence_rows[: args.low_confidence_review_size]

    correct_count = sum(1 for row in classified_rows if row['label'] == 'correct spelling')
    incorrect_count = sum(1 for row in classified_rows if row['label'] == 'incorrect spelling')
    confidence_counts = Counter(row['confidence'] for row in classified_rows)

    summary = {
        'input_path': str(input_path),
        'total_tokens_seen': sum(frequency_counter.values()),
        'unique_words': len(unique_words),
        'correct_spelling_count': correct_count,
        'incorrect_spelling_count': incorrect_count,
        'confidence_distribution': dict(confidence_counts),
        'low_confidence_review_count': len(low_confidence_review),
    }

    write_jsonl(output_dir / 'spelling_classification.jsonl', classified_rows)
    write_csv(output_dir / 'spelling_classification.csv', classified_rows)
    write_jsonl(output_dir / 'low_confidence_review.jsonl', low_confidence_review)
    write_csv(output_dir / 'low_confidence_review.csv', low_confidence_review)
    (output_dir / 'spelling_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')

    sheet_rows = [
        {'word': row['word'], 'label': row['label']}
        for row in classified_rows
    ]
    write_csv(output_dir / 'spelling_sheet.csv', sheet_rows)

    report_lines = [
        '# Step 11 Spelling Quality Report',
        '',
        f'- Input path: {input_path}',
        f'- Unique words classified: {len(unique_words)}',
        f'- Correct spelling count: {correct_count}',
        f'- Incorrect spelling count: {incorrect_count}',
        f'- Low-confidence review count: {len(low_confidence_review)}',
        '',
        '## Confidence Distribution',
        '',
    ]
    for key in ('high', 'medium', 'low'):
        report_lines.append(f'- {key}: {confidence_counts.get(key, 0)}')

    report_lines.extend(['', '## Sample Low-Confidence Words', ''])
    if low_confidence_review:
        for row in low_confidence_review[: min(10, len(low_confidence_review))]:
            report_lines.append(f'- {row["word"]} | label={row["label"]} | reason={row["reason"]}')
    else:
        report_lines.append('- No low-confidence words found.')

    (output_dir / 'spelling_report.md').write_text('\n'.join(report_lines) + '\n', encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
