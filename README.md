# Which Product Are These Reviews About?

DATA304 Big Data Analysis (2026 Fall) final project. Given five reviews of the same product, retrieve the top-10 candidate product IDs from a 50,000-item catalog. Evaluated by Recall@10.

## Setup

```bash
pip install -r requirements.txt
```

Place the provided files under `data/project_release/` (or set `DATA_DIR`):

```
data/project_release/
├── catalog.json
├── train_gold.json
├── test_queries.json
└── category_taxonomy.txt
```

## Reproduce

To be filled in: `bash scripts/run.sh` will run the full pipeline and write `outputs/studentID_final.csv`.

## Repository layout

| Path | Contents |
|---|---|
| `src/common.py` | Seeding, data loading, submission writer |
| `scripts/` | Entry-point shell scripts |
| `notebooks/aws.ipynb` | Runner for the SageMaker notebook: sync, run, push results |
| `results/` | Metrics, logs, and submission CSVs (tracked) |
| `llm_logs/` | All GPT-4o mini prompts and outputs, if any are used |
