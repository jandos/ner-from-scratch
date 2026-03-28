"""
Training loop for NN+CRF (Collobert et al. 2011).
Run with: uv run python -m nn_crf
"""

import torch
from rich.console import Console

from nn_crf.data import load_conll2003_nn
from nn_crf.inference import viterbi_decode
from nn_crf.loss import nn_crf_nll
from nn_crf.model import WindowNNCRF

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
        for word_ids, caps_ids, y, tokens in data:
            emissions = model.compute_emissions(word_ids, caps_ids)
            pred = viterbi_decode(emissions, model.transitions, model.start_transitions, model.end_transitions)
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
    console.print("[bold]Loading CoNLL-2003 for NN+CRF...[/bold]")
    train_data, test_data, label_list, vocab = load_conll2003_nn()
    console.print(f"Labels: {len(label_list)}, Vocab: {len(vocab)}")
    console.print(f"Train: {len(train_data)}, Val: {len(test_data)}\n")

    model = WindowNNCRF(vocab_size=len(vocab), num_labels=len(label_list))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)

    console.print("[bold]Training...[/bold]\n")
    for epoch in range(20):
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

    acc, p, r, f1 = evaluate(model, test_data, label_list)
    console.print(f"\n[bold]Final:[/bold] acc={acc:.3f}  P={p:.3f} R={r:.3f} F1={f1:.3f}\n")

    torch.save(
        {
            "state_dict": model.state_dict(),
            "label_list": label_list,
            "vocab_word2id": vocab.word2id,
        },
        "nn_crf_model.pt",
    )
    console.print("[bold]Saved model to nn_crf_model.pt[/bold]")


if __name__ == "__main__":
    train()
