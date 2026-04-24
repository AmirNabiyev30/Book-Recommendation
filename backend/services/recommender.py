import json
from pathlib import Path
from typing import Any

import mlflow.pytorch
import torch

from backend.models import FactorizationModel
from backend.services.catalog import catalog_service


BASE_DIR = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = BASE_DIR / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "factorization_model.pt"
METADATA_PATH = ARTIFACTS_DIR / "metadata.json"
MLFLOW_ARTIFACT_ROOT = BASE_DIR / "mlartifacts"
ISBN_MAPPING_PATH = BASE_DIR / "isbn_to_bookid_mapping.json"


def _normalize_isbn(isbn: str) -> str:
    return str(isbn).strip()


class RecommenderService:
    def __init__(self) -> None:
        self.device = torch.device("cpu")
        self.model: Any | None = None
        self.metadata: dict[str, Any] | None = None
        self.is_ready = False
        self.model_source = "missing"
        self._load_artifacts()

    def _load_artifacts(self) -> None:
        if MODEL_PATH.exists() and METADATA_PATH.exists():
            self._load_local_artifacts()
            return

        mlflow_path = self._find_latest_mlflow_model_path()
        if mlflow_path is not None and ISBN_MAPPING_PATH.exists():
            self._load_mlflow_artifacts(mlflow_path)
            return

        self.is_ready = False

    def _load_local_artifacts(self) -> None:
        with METADATA_PATH.open("r", encoding="utf-8") as metadata_file:
            self.metadata = json.load(metadata_file)

        config = self.metadata["model_config"]
        checkpoint = torch.load(MODEL_PATH, map_location=self.device)
        model = FactorizationModel(
            num_users=config["num_users"],
            num_items=config["num_items"],
            num_factors=config["num_factors"],
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()

        self.model = model
        self.is_ready = True
        self.model_source = "local-artifacts"

    def _find_latest_mlflow_model_path(self) -> Path | None:
        model_paths = sorted(MLFLOW_ARTIFACT_ROOT.glob("*/models/*/artifacts/MLmodel"))
        if not model_paths:
            return None
        return model_paths[-1].parent

    def _load_mlflow_artifacts(self, model_path: Path) -> None:
        with ISBN_MAPPING_PATH.open("r", encoding="utf-8") as mapping_file:
            raw_mapping = json.load(mapping_file)

        normalized_mapping = {
            _normalize_isbn(isbn): int(item_idx) for isbn, item_idx in raw_mapping.items()
        }

        model = mlflow.pytorch.load_model(str(model_path), map_location=self.device)
        model.eval()
        self.model = model

        item_count = self._get_item_embeddings().shape[0]
        idx_to_isbn = {
            str(item_idx): isbn for isbn, item_idx in normalized_mapping.items() if item_idx < item_count
        }

        self.metadata = {
            "model_config": {
                "num_items": item_count,
            },
            "isbn_to_idx": normalized_mapping,
            "idx_to_isbn": idx_to_isbn,
        }
        self.is_ready = True
        self.model_source = f"mlflow:{model_path}"

    def _get_item_embeddings(self) -> torch.Tensor:
        if self.model is None:
            raise ValueError("Recommendation model is not loaded.")

        if hasattr(self.model, "item_factors"):
            return self.model.item_factors.weight
        if hasattr(self.model, "V"):
            return self.model.V.weight
        raise ValueError("Loaded model does not expose item embeddings.")

    def get_user_embeddings(self) -> torch.Tensor:
        if self.model is None:
            raise ValueError("Recommendation model is not loaded.")

        if hasattr(self.model, "user_factors"):
            return self.model.user_factors.weight
        if hasattr(self.model, "U"):
            return self.model.U.weight
        raise ValueError("Loaded model does not expose user embeddings.")

    def get_item_biases(self) -> torch.Tensor | None:
        if self.model is None:
            raise ValueError("Recommendation model is not loaded.")
        if hasattr(self.model, "item_bias"):
            return self.model.item_bias.weight.squeeze(1)
        return None

    def get_user_biases(self) -> torch.Tensor | None:
        if self.model is None:
            raise ValueError("Recommendation model is not loaded.")
        if hasattr(self.model, "user_bias"):
            return self.model.user_bias.weight.squeeze(1)
        return None

    def get_global_bias(self) -> float:
        if self.model is None:
            raise ValueError("Recommendation model is not loaded.")
        if hasattr(self.model, "global_bias"):
            return float(self.model.global_bias.item())
        return 0.0

    def _build_preference_vector(self, item_indices: torch.Tensor) -> torch.Tensor:
        if self.model is None:
            raise ValueError("Recommendation model is not loaded.")

        if hasattr(self.model, "build_preference_vector"):
            return self.model.build_preference_vector(item_indices)

        item_vectors = self._get_item_embeddings()[item_indices]
        return item_vectors.mean(dim=0)

    def score_items_for_user(self, user_indices: torch.Tensor, item_indices: torch.Tensor) -> torch.Tensor:
        if self.model is None:
            raise ValueError("Recommendation model is not loaded.")

        with torch.no_grad():
            return self.model(user_indices.to(self.device), item_indices.to(self.device))

    def recommend(self, selected_isbns: list[str], top_k: int) -> list[dict[str, object]]:
        if not self.is_ready or self.model is None or self.metadata is None:
            raise ValueError("Recommendation model artifacts are not available.")

        isbn_to_idx = self.metadata["isbn_to_idx"]
        normalized_selected = [_normalize_isbn(isbn) for isbn in selected_isbns]
        known_selected = [isbn for isbn in normalized_selected if isbn in isbn_to_idx]
        if not known_selected:
            raise ValueError("None of the selected books exist in the trained model metadata.")

        item_indices = torch.tensor(
            [isbn_to_idx[isbn] for isbn in known_selected],
            dtype=torch.long,
            device=self.device,
        )

        with torch.no_grad():
            preference_vector = self._build_preference_vector(item_indices)
            all_item_vectors = self._get_item_embeddings()
            scores = torch.matmul(all_item_vectors, preference_vector)

        ranked_indices = torch.argsort(scores, descending=True).tolist()
        recommendations: list[dict[str, object]] = []
        selected_set = set(normalized_selected)
        idx_to_isbn = self.metadata["idx_to_isbn"]

        for item_idx in ranked_indices:
            isbn = idx_to_isbn.get(str(item_idx))
            if isbn is None or isbn in selected_set:
                continue

            book = catalog_service.get_book_by_isbn(isbn)
            if book is None:
                continue

            recommendations.append(
                {
                    **book,
                    "score": round(float(scores[item_idx].item()), 4),
                }
            )
            if len(recommendations) >= top_k:
                break

        return recommendations


recommender_service = RecommenderService()
