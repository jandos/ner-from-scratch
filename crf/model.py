"""
Linear-chain CRF model — Lafferty et al. 2001, Section 3, Eq. 1.

Uses arbitrary feature functions instead of HMM-style emission lookup.
Feature weights are learned: emission(t, y) = sum_{f active at t} w[f, y].
"""

import torch
import torch.nn as nn


class LinearChainCRF(nn.Module):
    def __init__(self, num_labels: int, num_features: int):
        super().__init__()
        self.num_labels = num_labels
        self.num_features = num_features

        self.transitions = nn.Parameter(torch.randn(num_labels, num_labels))
        self.feature_weights = nn.Parameter(torch.zeros(num_features, num_labels))
        self.start_transitions = nn.Parameter(torch.randn(num_labels))
        self.end_transitions = nn.Parameter(torch.randn(num_labels))

    def compute_emissions(self, feature_ids: list[list[int]]) -> torch.Tensor:
        """
        Given sparse feature IDs per position, compute emission scores.

        Args:
            feature_ids: list of T lists, each containing active feature indices
        Returns:
            (T, num_labels) emission scores
        """
        T = len(feature_ids)
        emit = torch.zeros(T, self.num_labels, device=self.feature_weights.device)
        for t, fids in enumerate(feature_ids):
            if fids:
                emit[t] = self.feature_weights[fids].sum(dim=0)
        return emit

    def score_sequence(self, feature_ids: list[list[int]], y: torch.LongTensor) -> torch.Tensor:
        T = len(feature_ids)
        emit = self.compute_emissions(feature_ids)

        score = self.start_transitions[y[0]] + emit[0, y[0]]
        for t in range(1, T):
            score = score + self.transitions[y[t - 1], y[t]] + emit[t, y[t]]
        score = score + self.end_transitions[y[T - 1]]
        return score
