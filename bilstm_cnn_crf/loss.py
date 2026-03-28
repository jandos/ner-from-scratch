"""
Batch CRF NLL loss for BiLSTM-CNN-CRF.
    NLL = mean_i [ log Z(x_i) - score(x_i, y_i) ]
"""

import torch

from bilstm_cnn_crf.inference import forward_algorithm
from bilstm_cnn_crf.model import BiLSTMCNNCRF


def bilstm_cnn_crf_nll(
    model: BiLSTMCNNCRF,
    word_ids: torch.LongTensor,
    char_ids: torch.LongTensor,
    labels: torch.LongTensor,
    lengths: torch.LongTensor,
) -> torch.Tensor:
    """Compute mean CRF NLL over a batch.

    Emissions computed in batch (efficient for LSTM), CRF loss per sentence.
    """
    emissions = model.compute_emissions(word_ids, char_ids, lengths)

    batch_loss = torch.tensor(0.0, device=emissions.device)
    for i in range(len(lengths)):
        T = lengths[i].item()
        emit_i = emissions[i, :T]
        y_i = labels[i, :T]
        log_Z = forward_algorithm(
            emit_i, model.transitions,
            model.start_transitions, model.end_transitions,
        )
        score = model.score_sequence(emit_i, y_i)
        batch_loss = batch_loss + (log_Z - score)

    return batch_loss / len(lengths)
