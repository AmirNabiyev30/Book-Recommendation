from collections import defaultdict

import torch

from backend.scripts.train import load_explicit_ratings, split_ratings
from backend.services.recommender import recommender_service


def _normalize_isbn(isbn: str) -> str:
    return str(isbn).strip()


class EvaluationService:
    def evaluate_precision_recall(
        self,
        top_k: int = 10,
        relevance_threshold: int = 7,
        max_users: int = 200,
    ) -> dict[str, object]:
        if not recommender_service.is_ready or recommender_service.metadata is None:
            raise ValueError("Recommendation model artifacts are not available.")

        ratings = load_explicit_ratings()
        ratings["isbn"] = ratings["isbn"].astype(str).map(_normalize_isbn)
        train_df, test_df = split_ratings(ratings)

        train_df = train_df[train_df["rating"] >= relevance_threshold].copy()
        test_df = test_df[test_df["rating"] >= relevance_threshold].copy()

        isbn_to_idx = recommender_service.metadata["isbn_to_idx"]

        train_df = train_df[train_df["isbn"].isin(isbn_to_idx)].copy()
        test_df = test_df[test_df["isbn"].isin(isbn_to_idx)].copy()

        train_by_user: dict[int, set[str]] = defaultdict(set)
        test_by_user: dict[int, set[str]] = defaultdict(set)

        for row in train_df.itertuples(index=False):
            train_by_user[int(row.user_id)].add(row.isbn)

        for row in test_df.itertuples(index=False):
            test_by_user[int(row.user_id)].add(row.isbn)

        eligible_user_ids = sorted(user_id for user_id in test_by_user.keys() if train_by_user.get(user_id))
        if not eligible_user_ids:
            raise ValueError("No eligible users were found for evaluation.")

        sampled_user_ids = eligible_user_ids[:max_users]
        item_embeddings = recommender_service._get_item_embeddings().cpu()
        user_embeddings = recommender_service.get_user_embeddings().cpu()
        item_biases = recommender_service.get_item_biases()
        user_biases = recommender_service.get_user_biases()
        item_biases_cpu = item_biases.cpu() if item_biases is not None else None
        user_biases_cpu = user_biases.cpu() if user_biases is not None else None
        global_bias = recommender_service.get_global_bias()

        precisions: list[float] = []
        recalls: list[float] = []
        evaluated_user_count = 0

        for user_id in sampled_user_ids:
            train_isbns = train_by_user[user_id]
            test_isbns = test_by_user[user_id]
            if not test_isbns:
                continue

            user_idx = user_id - 1
            if user_idx >= user_embeddings.shape[0]:
                continue

            scores = torch.matmul(item_embeddings, user_embeddings[user_idx])
            if item_biases_cpu is not None:
                scores = scores + item_biases_cpu
            if user_biases_cpu is not None and user_idx < user_biases_cpu.shape[0]:
                scores = scores + user_biases_cpu[user_idx]
            scores = scores + global_bias
            ranked_indices = torch.argsort(scores, descending=True).tolist()
            recommendations: list[str] = []

            for item_idx in ranked_indices:
                isbn = recommender_service.metadata["idx_to_isbn"].get(str(item_idx))
                if isbn is None or isbn in train_isbns:
                    continue
                recommendations.append(isbn)
                if len(recommendations) >= top_k:
                    break

            hits = len(set(recommendations) & test_isbns)
            precisions.append(hits / top_k)
            recalls.append(hits / len(test_isbns))
            evaluated_user_count += 1

        if not precisions or not recalls:
            raise ValueError("No users could be evaluated with the current settings.")

        precision_at_k = sum(precisions) / len(precisions)
        recall_at_k = sum(recalls) / len(recalls)

        return {
            "top_k": top_k,
            "relevance_threshold": relevance_threshold,
            "precision_at_k": round(precision_at_k, 4),
            "recall_at_k": round(recall_at_k, 4),
            "evaluated_users": evaluated_user_count,
            "eligible_users": len(eligible_user_ids),
            "sampled_users": len(sampled_user_ids),
            "max_users": max_users,
            "train_interactions": int(len(train_df)),
            "test_interactions": int(len(test_df)),
            "model_source": recommender_service.model_source,
            "note": (
                "This evaluation uses a deterministic holdout split and a bounded user sample "
                "for speed. If the loaded MLflow model was trained on the full dataset, the "
                "reported precision/recall are optimistic and should be treated as a system smoke test."
            ),
        }


evaluation_service = EvaluationService()
