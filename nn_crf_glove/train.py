"""
Training loop for NN+CRF with GloVe embeddings.
Same architecture as nn_crf but initializes word embeddings from GloVe 6B 100d.
Run with: uv run python -m nn_crf_glove
"""

import torch
from rich.console import Console

from bilstm_cnn_crf.data import load_glove
from nn_crf.data import load_conll2003_nn
from nn_crf.loss import nn_crf_nll
from nn_crf.model import WindowNNCRF
from nn_crf.train import evaluate

console = Console()

WORD_DIM = 100


def train():
    console.print("[bold]Loading CoNLL-2003 for NN+CRF (GloVe)...[/bold]")
    train_data, test_data, label_list, vocab = load_conll2003_nn()
    console.print(f"Labels: {len(label_list)}, Vocab: {len(vocab)}")
    console.print(f"Train: {len(train_data)}, Val: {len(test_data)}")

    console.print("\n[bold]Loading GloVe embeddings...[/bold]")
    glove_weights = load_glove(vocab, dim=WORD_DIM)

    model = WindowNNCRF(
        vocab_size=len(vocab), num_labels=len(label_list), word_dim=WORD_DIM,
    )
    model.word_emb.weight.data.copy_(glove_weights)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)

    best_f1 = 0.0
    patience = 10
    patience_counter = 0
    save_path = "nn_crf_glove_model.pt"

    console.print("\n[bold]Training...[/bold]\n")
    for epoch in range(40):
        total_loss = 0.0
        for word_ids, caps_ids, y, tokens in train_data:
            optimizer.zero_grad()
            loss = nn_crf_nll(model, word_ids, caps_ids, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_data)
        if (epoch + 1) % 3 == 0 or epoch == 0:
            acc, p, r, f1 = evaluate(model, test_data, label_list)
            console.print(
                f"Epoch {epoch+1:2d}  loss={avg_loss:.3f}  "
                f"acc={acc:.3f}  P={p:.3f} R={r:.3f} F1={f1:.3f}"
            )

            if f1 > best_f1:
                best_f1 = f1
                patience_counter = 0
                torch.save(
                    {
                        "state_dict": model.state_dict(),
                        "label_list": label_list,
                        "vocab_word2id": vocab.word2id,
                    },
                    save_path,
                )
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    console.print("Early stopping.")
                    break

    acc, p, r, f1 = evaluate(model, test_data, label_list)
    console.print(f"\n[bold]Final:[/bold] acc={acc:.3f}  P={p:.3f} R={r:.3f} F1={f1:.3f}\n")
    console.print(f"[bold]Best F1: {best_f1:.3f} — saved to {save_path}[/bold]")


if __name__ == "__main__":
    train()
