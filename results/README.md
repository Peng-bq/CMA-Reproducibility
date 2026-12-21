# Result categories

- **Archived experimental results**: `archived/`. Existing numeric CSVs and manuscript table transcriptions. Some tables describe protocols/literature rather than performance; they remain paper-source records.
- **Development validation results**: `development/`. P0/B5-derived records and NewPaired-v1, including negative differences. They are not extra formal test evidence.
- **Newly executed smoke-test results**: `smoke/`. Synthetic engineering checks only; no real dataset or historical weight was loaded.

`index.json` records each original CSV path, hash, row count and any metadata-only column projection. `manuscript_table_index.json` records the original manuscript table source hashes. The copies do not overwrite original results. Future training/evaluation outputs belong to a separate workspace, not these archives.
