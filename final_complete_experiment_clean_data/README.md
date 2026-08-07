# Final Complete Experiment Clean Data

This folder contains the GitHub-friendly official data release for the completed
English full-generation Ekphrasis / VCI benchmark experiment.

## Included Files

- `clean_generation_dataset.xlsx`: spreadsheet view of official outputs.
- `official_extracted_all.jsonl`: 5,600 official extracted outputs, one per model-task pair.
- `official_extracted_index.csv`: index for official extracted outputs.
- `idea_samples_index.csv`: index of all generated idea samples.
- `model_completion_summary.csv`: completion summary for all 14 subject models.
- `clean_data_manifest.json`: sanitized validation manifest.
- `summaries/`: extraction and length audit summaries.
- `config/`: final run model config and 20-shard manifest.
- `data/runs/final_primary_activebt_400/`: final leaderboard, score summary, run config, and reliability diagnostics.

## Validation Summary

- Tasks: 400/400 unique tasks.
- Models: 14.
- Idea samples: 16,800/16,800 valid.
- Official extracted outputs: 5,600/5,600 valid.
- Raw official outputs: 5,600/5,600 valid.
- Bad or missing official records: 0.

## Excluded From This GitHub Package

The full local archive also contains large TIG caches, shard-level raw output
trees, and raw pairwise comparison JSONL logs. These are excluded here to keep
the anonymous repository practical while preserving the official extracted
dataset and final reproducible results.
