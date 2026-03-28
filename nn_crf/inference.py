"""
Forward algorithm & Viterbi decoding on raw emission tensors.
Decoupled from model class for reuse.
"""

import torch


def forward_algorithm(
    emissions: torch.Tensor,
    transitions: torch.Tensor,
    start_transitions: torch.Tensor,
    end_transitions: torch.Tensor,
) -> torch.Tensor:
    """Compute log Z(x) via forward algorithm in log-space."""
    T = emissions.shape[0]
    alpha = start_transitions + emissions[0]

    for t in range(1, T):
        alpha = torch.logsumexp(alpha.unsqueeze(1) + transitions, dim=0) + emissions[t]

    return torch.logsumexp(alpha + end_transitions, dim=0)


def viterbi_decode(
    emissions: torch.Tensor,
    transitions: torch.Tensor,
    start_transitions: torch.Tensor,
    end_transitions: torch.Tensor,
) -> list[int]:
    """Find argmax_y p(y|x) via Viterbi."""
    T = emissions.shape[0]
    viterbi = start_transitions + emissions[0]
    backpointers: list[torch.Tensor] = []

    for t in range(1, T):
        scores = viterbi.unsqueeze(1) + transitions
        best_scores, best_prev = scores.max(dim=0)
        viterbi = best_scores + emissions[t]
        backpointers.append(best_prev)

    best_last = (viterbi + end_transitions).argmax().item()
    best_path = [best_last]
    for bp in reversed(backpointers):
        best_path.append(bp[best_path[-1]].item())
    best_path.reverse()
    return best_path
