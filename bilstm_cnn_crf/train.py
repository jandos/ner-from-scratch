"""
Training loop for BiLSTM-CNN-CRF (Ma & Hovy 2016).
Run with: uv run python -m bilstm_cnn_crf
"""

import torch
from rich.console import Console
from torch.utils.data import DataLoader

from bilstm_cnn_crf.data import collate_fn, load_conll2003_bilstm, load_glove
from bilstm_cnn_crf.inference import viterbi_decode
from bilstm_cnn_crf.loss import bilstm_cnn_crf_nll
from bilstm_cnn_crf.model import BiLSTMCNNCRF

console = Console()


def extract_entities(tags: list[str]) -> set[tuple[str, int, int]]:
    """Extract (type, start, end) spans from BIO tags."""
    entities: set[tuple[str, int, int]] = set()
    i = 0
    while i < len(tags):
        tag = tags[i]
        if tag.startswith("B-"):
            etype = tag[2:]
            start = i
            i += 1
            while i < len(tags) and tags[i] == f"I-{etype}":
                i += 1
            entities.add((etype, start, i))
        else:
            i += 1
    return entities


def evaluate(model, data, label_list):
    """Return (token_accuracy, precision, recall, f1)."""
    correct = total = 0
    gold_total = pred_total = match_total = 0

    model.eval()
    with torch.no_grad():
        for word_ids, char_ids_list, y, tokens in data:
            # Wrap single sentence as batch of 1
            T = len(word_ids)
            max_word_len = max(c.shape[0] for c in char_ids_list)
            max_word_len = max(max_word_len, 1)

            w = word_ids.unsqueeze(0)
            c = torch.zeros(1, T, max_word_len, dtype=torch.long)
            for j, cids in enumerate(char_ids_list):
                c[0, j, :cids.shape[0]] = cids
            lengths = torch.tensor([T])

            emissions = model.compute_emissions(w, c, lengths)
            emit = emissions[0, :T]
            pred = viterbi_decode(emit, model.transitions, model.start_transitions, model.end_transitions)

            gold_tags = [label_list[i] for i in y.tolist()]
            pred_tags = [label_list[i] for i in pred]

            for p, g in zip(pred, y.tolist()):
                correct += p == g
                total += 1

            gold_ents = extract_entities(gold_tags)
            pred_ents = extract_entities(pred_tags)
            gold_total += len(gold_ents)
            pred_total += len(pred_ents)
            match_total += len(gold_ents & pred_ents)
    model.train()

    acc = correct / total if total else 0
    p = match_total / pred_total if pred_total else 0
    r = match_total / gold_total if gold_total else 0
    f1 = 2 * p * r / (p + r) if (p + r) else 0
    return acc, p, r, f1


def train():
    console.print("[bold]Loading CoNLL-2003 for BiLSTM-CNN-CRF...[/bold]")
    train_data, test_data, label_list, vocab, char_vocab = load_conll2003_bilstm()
    console.print(f"Labels: {len(label_list)}, Vocab: {len(vocab)}, Chars: {len(char_vocab)}")
    console.print(f"Train: {len(train_data)}, Val: {len(test_data)}\n")

    console.print("[bold]Loading GloVe embeddings...[/bold]")
    pretrained = load_glove(vocab)

    model = BiLSTMCNNCRF(
        vocab_size=len(vocab),
        char_vocab_size=len(char_vocab),
        num_labels=len(label_list),
        pretrained_embeddings=pretrained,
    )

    # SGD with momentum (Section 3.2)
    lr0 = 0.015
    optimizer = torch.optim.SGD(model.parameters(), lr=lr0, momentum=0.9)

    train_loader = DataLoader(train_data, batch_size=10, shuffle=True, collate_fn=collate_fn)

    best_f1 = 0.0
    patience = 10
    patience_counter = 0
    save_path = "bilstm_cnn_crf_model.pt"

    console.print("[bold]Training...[/bold]\n")
    for epoch in range(50):
        # LR decay: lr_t = lr_0 / (1 + rho * t), rho = 0.05
        lr = lr0 / (1 + 0.05 * epoch)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        total_loss = 0.0
        num_batches = 0

        for word_ids, char_ids, labels, lengths in train_loader:
            optimizer.zero_grad()
            loss = bilstm_cnn_crf_nll(model, word_ids, char_ids, labels, lengths)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            total_loss += loss.item()
            num_batches += 1

        avg_loss = total_loss / num_batches

        if (epoch + 1) % 5 == 0 or epoch == 0:
            acc, p, r, f1 = evaluate(model, test_data, label_list)
            console.print(
                f"Epoch {epoch+1:2d}  lr={lr:.4f}  loss={avg_loss:.3f}  "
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
                        "char_vocab_char2id": char_vocab.char2id,
                    },
                    save_path,
                )
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    console.print("Early stopping.")
                    break

    acc, p, r, f1 = evaluate(model, test_data, label_list)
    console.print(f"\n[bold]Final:[/bold] acc={acc:.3f}  P={p:.3f} R={r:.3f} F1={f1:.3f}")

    # Save final model (best was already saved, but update if final is better)
    if f1 >= best_f1:
        torch.save(
            {
                "state_dict": model.state_dict(),
                "label_list": label_list,
                "vocab_word2id": vocab.word2id,
                "char_vocab_char2id": char_vocab.char2id,
            },
            save_path,
        )

    console.print(f"\n[bold]Saved best model to {save_path}[/bold]")


if __name__ == "__main__":
    train()
