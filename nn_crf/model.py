"""
Window NN + CRF model (Collobert et al. 2011, Section 3, Table 5).

Architecture:
  window(d_win=5) → word_emb(50) ∥ caps_emb(5) = 55 per word
  → flatten(275) → Linear(300) → HardTanh → Linear(num_labels) → CRF
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class WindowNNCRF(nn.Module):
    def __init__(self, vocab_size: int, num_labels: int, pad_id: int = 0,
                 word_dim: int = 50, caps_dim: int = 5, hidden: int = 300, win: int = 5):
        super().__init__()
        self.num_labels = num_labels
        self.pad_id = pad_id
        self.win = win

        self.word_emb = nn.Embedding(vocab_size, word_dim, padding_idx=pad_id)
        self.caps_emb = nn.Embedding(4, caps_dim)

        input_dim = win * (word_dim + caps_dim)
        self.linear1 = nn.Linear(input_dim, hidden)
        self.linear2 = nn.Linear(hidden, num_labels)

        self.transitions = nn.Parameter(torch.randn(num_labels, num_labels))
        self.start_transitions = nn.Parameter(torch.randn(num_labels))
        self.end_transitions = nn.Parameter(torch.randn(num_labels))

    def compute_emissions(self, word_ids: torch.LongTensor, caps_ids: torch.LongTensor) -> torch.Tensor:
        """
        Slide a window over the sentence and produce emission scores.

        Args:
            word_ids: (T,)
            caps_ids: (T,)
        Returns:
            (T, num_labels) emission scores
        """
        T = word_ids.shape[0]
        half = self.win // 2

        # Pad sentence: ensures every word gets a centered window of size win
        # Example with win=5, sentence length 3: [PAD, PAD, w1, w2, w3, PAD, PAD]
        pad_w = torch.full((half,), self.pad_id, dtype=torch.long, device=word_ids.device)
        pad_c = torch.zeros(half, dtype=torch.long, device=caps_ids.device)
        word_ids_padded = torch.cat([pad_w, word_ids, pad_w])
        caps_ids_padded = torch.cat([pad_c, caps_ids, pad_c])

        # Build vectorized windows: (T, win)
        indices = torch.arange(T, device=word_ids.device).unsqueeze(1) + torch.arange(self.win, device=word_ids.device)
        w_windows = word_ids_padded[indices]  # (T, win)
        c_windows = caps_ids_padded[indices]  # (T, win)

        # Embed and concatenate
        w_emb = self.word_emb(w_windows)      # (T, win, word_dim)
        c_emb = self.caps_emb(c_windows)      # (T, win, caps_dim)
        x = torch.cat([w_emb, c_emb], dim=2)  # (T, win, word_dim+caps_dim)
        x = x.view(T, -1)                     # (T, win*(word_dim+caps_dim))

        # Feed-forward
        x = F.hardtanh(self.linear1(x))
        return self.linear2(x)                 # (T, num_labels)

    def score_sequence(self, emissions: torch.Tensor, y: torch.LongTensor) -> torch.Tensor:
        """CRF path score (Eq. 12)."""
        T = emissions.shape[0]
        score = self.start_transitions[y[0]] + emissions[0, y[0]]
        for t in range(1, T):
            score = score + self.transitions[y[t - 1], y[t]] + emissions[t, y[t]]
        score = score + self.end_transitions[y[T - 1]]
        return score
