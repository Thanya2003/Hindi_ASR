# Hindi Speech Intelligence Platform

This workspace contains the first ten product-building steps from the Josh Talks speech assignment.

## Key Step 10 Pipeline

Step 10 implements the transcript cleanup pipeline for Question 2:

`Raw ASR -> tokenize -> detect number phrases -> normalize if safe -> detect English/code-mixed words -> tag output`

Files:

- `scripts/cleanup_transcripts.py`
- `run_step10_cleanup.ps1`

Example run:

```powershell
.\run_step10_cleanup.ps1 `
  -Input .\data\baseline\baseline_dataset_predictions.jsonl `
  -OutputDir .\data\step10
```

Accepted input formats:

- `jsonl` with `prediction` or `text`
- `json` list
- `json` with top-level `predictions`
- `csv`

Step 10 outputs:

- `cleanup_pipeline_output.jsonl`
- `cleanup_pipeline_output.csv`
- `cleanup_summary.json`
- `cleanup_report.md`

Each cleaned row contains:

- `raw_transcript`
- `cleaned_transcript`
- `tagged_transcript`
- `number_conversions`
- `english_detections`
