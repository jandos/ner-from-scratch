"""
BiLSTM-CNN-CRF model (Ma & Hovy 2016).

Architecture:
  CharCNN(30) ∥ WordEmb(100) = 130
  → BiLSTM(200) → concat(400) → Linear(num_labels) → CRF
"""

import math

import torch
import torch.nn as nn


class CharCNN(nn.Module):
    """Character-level CNN (Section 2.1, Figure 1).

    Per-word: char_emb → dropout → Conv1d → max_pool → (num_filters,)
    """

    def __init__(self, char_vocab_size: int, char_dim: int = 30,
                 num_filters: int = 30, kernel_size: int = 3, dropout: float = 0.5):
        super().__init__()
        self.char_emb = nn.Embedding(char_vocab_size, char_dim, padding_idx=0)
        # Init: uniform [-sqrt(3/dim), sqrt(3/dim)] per Section 3.1
        bound = math.sqrt(3.0 / char_dim)
        nn.init.uniform_(self.char_emb.weight, -bound, bound)
        self.char_emb.weight.data[0].zero_()  # PAD

        self.conv = nn.Conv1d(char_dim, num_filters, kernel_size, padding=kernel_size // 2)
        self.dropout = nn.Dropout(dropout)

    def forward(self, char_ids: torch.LongTensor) -> torch.Tensor:
        """
        Args:
            char_ids: (B, S, W) padded character ids
        Returns:
            (B, S, num_filters)
        """
        B, S, W = char_ids.shape
        x = char_ids.view(B * S, W)           # (B*S, W)
        x = self.char_emb(x)                  # (B*S, W, char_dim)
        x = self.dropout(x)                   # dropout before CNN
        x = x.transpose(1, 2)                 # (B*S, char_dim, W)
        x = self.conv(x)                      # (B*S, num_filters, W)
        x = x.max(dim=2).values               # (B*S, num_filters)
        return x.view(B, S, -1)               # (B, S, num_filters)


class BiLSTMCNNCRF(nn.Module):
    def __init__(self, vocab_size: int, char_vocab_size: int, num_labels: int,
                 word_dim: int = 100, char_dim: int = 30, num_filters: int = 30,
                 hidden_size: int = 200, dropout: float = 0.5,
                 pretrained_embeddings: torch.Tensor | None = None):
        super().__init__()
        self.num_labels = num_labels

        self.char_cnn = CharCNN(char_vocab_size, char_dim, num_filters, dropout=dropout)

        self.word_emb = nn.Embedding(vocab_size, word_dim, padding_idx=0)
        if pretrained_embeddings is not None:
            self.word_emb.weight.data.copy_(pretrained_embeddings)

        self.lstm = nn.LSTM(
            input_size=word_dim + num_filters,  # 130
            hidden_size=hidden_size,             # 200
            bidirectional=True,
            batch_first=True,
        )
        # Init LSTM forget gate bias to 1.0 (Section 3.1)
        for name, param in self.lstm.named_parameters():
            if "bias" in name:
                n = param.shape[0]
                # forget gate is the second quarter of the bias vector
                param.data[n // 4 : n // 2].fill_(1.0)

        self.dropout = nn.Dropout(dropout)
        self.projection = nn.Linear(hidden_size * 2, num_labels)

        self.transitions = nn.Parameter(torch.randn(num_labels, num_labels))
        self.start_transitions = nn.Parameter(torch.randn(num_labels))
        self.end_transitions = nn.Parameter(torch.randn(num_labels))

    def compute_emissions(self, word_ids: torch.LongTensor,
                          char_ids: torch.LongTensor,
                          lengths: torch.LongTensor) -> torch.Tensor:
        """
        Args:
            word_ids: (B, S) padded word ids
            char_ids: (B, S, W) padded character ids
            lengths:  (B,) actual sentence lengths
        Returns:
            (B, S, num_labels) emission scores
        """
        char_repr = self.char_cnn(char_ids)           # (B, S, 30)
        word_repr = self.word_emb(word_ids)            # (B, S, 100)
        x = torch.cat([word_repr, char_repr], dim=2)   # (B, S, 130)
        x = self.dropout(x)                            # dropout on BiLSTM input

        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        lstm_out, _ = self.lstm(packed)
        lstm_out, _ = nn.utils.rnn.pad_packed_sequence(lstm_out, batch_first=True)

        lstm_out = self.dropout(lstm_out)              # dropout on BiLSTM output
        return self.projection(lstm_out)               # (B, S, num_labels)

    def score_sequence(self, emissions: torch.Tensor, y: torch.LongTensor) -> torch.Tensor:
        """CRF path score for a single sentence (unbatched).

        Args:
            emissions: (T, num_labels)
            y: (T,)
        """
        T = emissions.shape[0]
        score = self.start_transitions[y[0]] + emissions[0, y[0]]
        for t in range(1, T):
            score = score + self.transitions[y[t - 1], y[t]] + emissions[t, y[t]]
        score = score + self.end_transitions[y[T - 1]]
        return score
