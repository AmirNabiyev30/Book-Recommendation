from pydantic import BaseModel, Field


class RecommendationRequest(BaseModel):
    selected_isbns: list[str] = Field(min_length=1, max_length=20)
    top_k: int = Field(default=10, ge=1, le=50)
