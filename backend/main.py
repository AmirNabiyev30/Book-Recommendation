from fastapi import FastAPI, HTTPException, Query

from backend.schemas.recommendations import RecommendationRequest
from backend.services.catalog import catalog_service
from backend.services.evaluation import evaluation_service
from backend.services.recommender import recommender_service


app = FastAPI(title="Book Recommendation API", version="0.1.0")


@app.get("/health")
def health_check() -> dict[str, str]:
    status = "ready" if recommender_service.is_ready else "artifacts-missing"
    return {"status": status, "model_source": recommender_service.model_source}


@app.get("/books")
def list_books(
    query: str | None = Query(default=None, min_length=1),
    limit: int = Query(default=20, ge=1, le=100),
) -> dict[str, list[dict[str, str | int | None]]]:
    return {"books": catalog_service.search_books(query=query, limit=limit)}


@app.post("/recommendations")
def recommend_books(payload: RecommendationRequest) -> dict[str, object]:
    if not recommender_service.is_ready:
        raise HTTPException(
            status_code=503,
            detail=(
                "Recommendation model artifacts are not available yet. "
                "Run the training pipeline first to generate them."
            ),
        )

    try:
        recommendations = recommender_service.recommend(
            selected_isbns=payload.selected_isbns,
            top_k=payload.top_k,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "selected_isbns": payload.selected_isbns,
        "recommendations": recommendations,
    }


@app.get("/evaluation")
def evaluate_model(
    top_k: int = Query(default=10, ge=1, le=50),
    relevance_threshold: int = Query(default=7, ge=1, le=10),
    max_users: int = Query(default=200, ge=10, le=5000),
) -> dict[str, object]:
    if not recommender_service.is_ready:
        raise HTTPException(
            status_code=503,
            detail="Recommendation model artifacts are not available.",
        )

    try:
        return evaluation_service.evaluate_precision_recall(
            top_k=top_k,
            relevance_threshold=relevance_threshold,
            max_users=max_users,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
