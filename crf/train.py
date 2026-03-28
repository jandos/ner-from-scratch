"""
Training entrypoint — run with: uv run python -m crf.train
"""

import torch
from rich.console import Console

from crf.data import load_conll2003
from crf.inference import viterbi_decode
from crf.loss import crf_nll
from crf.model import LinearChainCRF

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


def evaluate(crf, data, label_list):
    """Return (token_accuracy, precision, recall, f1)."""
    correct = total = 0
    gold_total = pred_total = match_total = 0

    for feature_ids, y, tokens in data:
        pred = viterbi_decode(crf, feature_ids)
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

    acc = correct / total if total else 0
    p = match_total / pred_total if pred_total else 0
    r = match_total / gold_total if gold_total else 0
    f1 = 2 * p * r / (p + r) if (p + r) else 0
    return acc, p, r, f1


def train():
    console.print("[bold]Loading CoNLL-2003...[/bold]")
    train_data, test_data, label_list, feat_index = load_conll2003()
    console.print(f"Labels: {len(label_list)}, Features: {len(feat_index)}")
    console.print(f"Train: {len(train_data)}, Val: {len(test_data)}\n")

    crf = LinearChainCRF(num_labels=len(label_list), num_features=len(feat_index))
    optimizer = torch.optim.Adam(crf.parameters(), lr=0.01, weight_decay=1e-3)

    console.print("[bold]Training...[/bold]\n")
    for epoch in range(15):
        total_loss = 0.0
        for feature_ids, y, tokens in train_data:
            optimizer.zero_grad()
            loss = crf_nll(crf, feature_ids, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_data)
        if (epoch + 1) % 3 == 0 or epoch == 0:
            acc, p, r, f1 = evaluate(crf, test_data, label_list)
            console.print(
                f"Epoch {epoch+1:2d}  loss={avg_loss:.3f}  "
                f"acc={acc:.3f}  P={p:.3f} R={r:.3f} F1={f1:.3f}"
            )

    # Final eval
    acc, p, r, f1 = evaluate(crf, test_data, label_list)
    console.print(f"\n[bold]Final:[/bold] acc={acc:.3f}  P={p:.3f} R={r:.3f} F1={f1:.3f}\n")

    # Save model checkpoint
    torch.save(
        {
            "state_dict": crf.state_dict(),
            "label_list": label_list,
            "feat_map": feat_index._map,
        },
        "linear_crf_model.pt",
    )
    console.print("[bold]Saved model to linear_crf_model.pt[/bold]")


if __name__ == "__main__":
    train()
