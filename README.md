# Book Recommendation

This project is set up with:

- `FastAPI` for the backend recommendation API
- `Streamlit` for the frontend
- a matrix factorization training pipeline with explicit `train/test` split setup

## API

Run the backend from the project root:

```bash
uvicorn backend.main:app --reload
```

Available endpoints:

- `GET /health`
- `GET /books?query=harry`
- `POST /recommendations`
- `GET /evaluation?top_k=10`

Example recommendation request:

```json
{
  "selected_isbns": ["0439136350", "0439554934"],
  "top_k": 10
}
```

## Frontend

Run the Streamlit app from the project root:

```bash
streamlit run frontend/frontend.py
```

The frontend searches the books catalog through the API and submits the selected ISBNs to the recommendation endpoint.
It also includes a button to run offline `precision@k` and `recall@k` evaluation against the deterministic test split.

## Training Setup

The training code has been refactored so nothing runs automatically on import.

Training entrypoint:

```bash
python3 -m backend.scripts.train
```

What it prepares:

- filters to explicit ratings
- builds user and book index mappings
- creates `train` and `test` splits
- saves model artifacts and split CSVs into `backend/artifacts/`

Artifacts expected by the API:

- `backend/artifacts/factorization_model.pt`
- `backend/artifacts/metadata.json`

Fallback support:

- if local artifacts do not exist, the backend will also try to load the latest saved MLflow model under `backend/mlartifacts/`

Important evaluation note:

- if you evaluate using an older MLflow model that was trained on the full dataset, the reported precision/recall are useful for smoke testing the system but are optimistic because the model has already seen the held-out interactions.
