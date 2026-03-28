# Hindi Conversational ASR Improvement Suite

## Product Positioning

A speech data quality and ASR evaluation platform for Hindi that improves conversational transcription quality from raw data ingestion through fair scoring.

## Architecture

### `data_pipeline/`

- dataset ingestion
- transcript/audio/metadata download
- preprocessing and manifest generation

### `asr_training/`

- Whisper-small baseline inference
- fine-tuning
- checkpoint evaluation
- FLEURS benchmark comparison

### `cleanup_pipeline/`

- number normalization
- English word detection/tagging
- cleaned transcript generation

### `quality_audit/`

- spelling-quality classification
- error sampling
- taxonomy generation
- targeted fixes and before/after evaluation
- lattice-based fair scoring

## Deliverables Checklist

- cleaned dataset and preprocessing report
- fine-tuned Whisper-small model
- WER comparison table
- 25+ sampled error cases
- error taxonomy with examples
- one implemented fix with before/after results
- cleanup pipeline outputs
- correct/incorrect spelling sheet
- lattice evaluation method and WER comparison
