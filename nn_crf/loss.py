"""
Sentence-level NLL loss (Collobert et al. 2011, Eq. 13).
    NLL = log Z(x) - score(x, y)
"""

import torch

from nn_crf.inference import forward_algorithm
from nn_crf.model import WindowNNCRF


def nn_crf_nll(
    model: WindowNNCRF,
    word_ids: torch.LongTensor,
    caps_ids: torch.LongTensor,
    y: torch.LongTensor,
) -> torch.Tensor:
    emissions = model.compute_emissions(word_ids, caps_ids)
    log_Z = forward_algorithm(emissions, model.transitions, model.start_transitions, model.end_transitions)
    score = model.score_sequence(emissions, y)
    return log_Z - score
