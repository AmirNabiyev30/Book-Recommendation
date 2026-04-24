import torch
import torch.nn as nn


class FactorizationModel(nn.Module):
    def __init__(self, num_users: int, num_items: int, num_factors: int) -> None:
        super().__init__()
        self.user_factors = nn.Embedding(num_users, num_factors)
        self.item_factors = nn.Embedding(num_items, num_factors)
        self.user_bias = nn.Embedding(num_users, 1)
        self.item_bias = nn.Embedding(num_items, 1)
        self.global_bias = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        user_indices: torch.Tensor,
        item_indices: torch.Tensor,
    ) -> torch.Tensor:
        user_vectors = self.user_factors(user_indices)
        item_vectors = self.item_factors(item_indices)
        interaction = (user_vectors * item_vectors).sum(dim=1)
        bias = self.user_bias(user_indices).squeeze(1) + self.item_bias(item_indices).squeeze(1)
        return interaction + bias + self.global_bias

    def build_preference_vector(self, item_indices: torch.Tensor) -> torch.Tensor:
        item_vectors = self.item_factors(item_indices)
        return item_vectors.mean(dim=0)
