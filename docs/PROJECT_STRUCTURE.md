# Project structure

- `src/`: application source, separated into ingestion, streaming, preprocessing, inference, training, database, and schemas.
- `configs/`: shared and run-specific YAML configuration. Run IDs remain in per-run filenames for provenance.
- `data/`: raw/interim/processed inputs, dictionaries, and fixed train/validation/test splits.
- `models/`: training artifacts and deployment-ready model packages. Transformer source folders retain manifest-referenced casing.
- `experiments/`: benchmark runners, validation, and common measurement utilities.
- `notebooks/`: experiment analysis notebooks.
- `output/`: experiment outputs, archived results, and cleanup audit records.
- `docs/`: experiment procedures and project guidance.
- `tests/`: unit and integration tests.
- `docker/` and `docker-compose.yml`: image definitions and local service orchestration.
- `sql/`: database initialization SQL.
- `checkpoints/`: training checkpoints.

Naming choices retain semantic CLI values such as `in-domain` and `cross-domain`, run-specific config IDs, and artifact paths referenced by manifests. The legacy `src/streaming/preProcessing.py` wrapper remains pending confirmation that no external caller imports it.
