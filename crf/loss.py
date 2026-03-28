"""
CRF negative log-likelihood loss
    NLL(x, y) = log Z(x) - score(x, y)
"""

import torch

from crf.inference import forward_algorithm
from crf.model import LinearChainCRF


def crf_nll(crf: LinearChainCRF, feature_ids: list[list[int]], y: torch.LongTensor) -> torch.Tensor:
    log_Z = forward_algorithm(crf, feature_ids)
    score = crf.score_sequence(feature_ids, y)
    return log_Z - score
