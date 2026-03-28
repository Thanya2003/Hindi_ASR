# Product Workflow

## Goal

Build an end-to-end Hindi speech data improvement system, not just a single ASR model.

## Workflow

`Audio dataset -> preprocessing -> Whisper baseline -> fine-tuning -> evaluation -> error analysis -> cleanup pipeline -> spelling checker -> lattice evaluation`

## Product Modules

### 1. Data ingestion

- Read source metadata from `csv`, `json`, or `jsonl`.
- Resolve asset URLs from the given fields or from URL templates.
- Download audio, transcription JSON, and metadata JSON.
- Create one normalized manifest for training and evaluation.

### 2. Dataset preprocessing

- Validate file integrity.
- Normalize transcript text.
- Prepare audio format for training.
- Remove unusable samples.

### 3. Baseline ASR

- Run pretrained Whisper-small.
- Save raw predictions for analysis.

### 4. Fine-tuning

- Train Whisper-small on the cleaned Hindi dataset.
- Track checkpoints and validation metrics.

### 5. Evaluation

- Compute WER on Hindi FLEURS.
- Compare baseline vs fine-tuned models.

### 6. Error analysis

- Sample failures systematically.
- Build an error taxonomy.
- Propose and test targeted fixes.

### 7. Transcript cleanup

- Normalize spoken Hindi numbers into digits when safe.
- Detect English words in Hindi conversation and tag them.

### 8. Spelling quality audit

- Classify unique words as correct or incorrect.
- Add confidence and failure analysis for uncertain cases.

### 9. Lattice-based scoring

- Build flexible reference bins from multiple valid alternatives.
- Re-score model outputs more fairly than rigid string matching.
