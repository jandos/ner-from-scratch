"""
Inference algorithms — Lafferty et al. 2001, Section 4.

Forward algorithm computes log Z(x) (partition function).
Viterbi decoding finds argmax_y p(y|x).
"""

import torch

from crf.model import LinearChainCRF


def forward_algorithm(crf: LinearChainCRF, feature_ids: list[list[int]]) -> torch.Tensor:
    """
    Compute log Z(x) via the forward algorithm in log-space.
    Optimised version of the naive sum-over-all-sequences definition of Z(x).
    Basically magic.
    """
    emit = crf.compute_emissions(feature_ids)
    T = len(feature_ids)

    alpha = crf.start_transitions + emit[0]

    for t in range(1, T):
        alpha = torch.logsumexp(alpha.unsqueeze(1) + crf.transitions, dim=0) + emit[t]

    log_Z = torch.logsumexp(alpha + crf.end_transitions, dim=0)
    return log_Z


def viterbi_decode(crf: LinearChainCRF, feature_ids: list[list[int]]) -> list[int]:
    """
    Find the most likely label sequence: argmax_y p(y|x).
    This is the Viterbi algorithm, which is like the forward algorithm but with max instead of sum.
    Also magic.
    """
    emit = crf.compute_emissions(feature_ids)
    T = len(feature_ids)

    viterbi = crf.start_transitions + emit[0]
    backpointers: list[torch.Tensor] = []

    for t in range(1, T):
        scores = viterbi.unsqueeze(1) + crf.transitions
        best_scores, best_prev = scores.max(dim=0)
        viterbi = best_scores + emit[t]
        backpointers.append(best_prev)

    final_scores = viterbi + crf.end_transitions
    best_last = final_scores.argmax().item()

    best_path = [best_last]
    for bp in reversed(backpointers):
        best_path.append(bp[best_path[-1]].item())
    best_path.reverse()

    return best_path
