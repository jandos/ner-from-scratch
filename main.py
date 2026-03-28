"""
Interactive NER tagging. Detects model type from checkpoint filename.

Usage: python main.py --model <checkpoint.pt>
"""

import argparse
from pathlib import Path

import torch
from rich.console import Console
from rich.table import Table

from models import MODEL_FILES, load_bilstm_cnn_crf, load_linear_crf, load_nn_crf

console = Console()


# ---------------------------------------------------------------------------
# Inference — encode input tokens and run Viterbi for each model type.
# ---------------------------------------------------------------------------


def predict_bilstm_cnn_crf(model, vocab, char_vocab, tokens):
    from bilstm_cnn_crf.data import normalize_word
    from bilstm_cnn_crf.inference import viterbi_decode

    word_ids = torch.tensor(
        [vocab.encode(normalize_word(t)) for t in tokens], dtype=torch.long
    )
    char_ids_list = [
        torch.tensor([char_vocab.encode(c) for c in t], dtype=torch.long)
        for t in tokens
    ]

    T = len(tokens)
    max_wl = max(c.shape[0] for c in char_ids_list)
    w = word_ids.unsqueeze(0)
    ch = torch.zeros(1, T, max_wl, dtype=torch.long)
    for j, cids in enumerate(char_ids_list):
        ch[0, j, : cids.shape[0]] = cids
    lengths = torch.tensor([T])

    with torch.no_grad():
        emissions = model.compute_emissions(w, ch, lengths)
    emit = emissions[0, :T]
    return viterbi_decode(
        emit, model.transitions, model.start_transitions, model.end_transitions
    )


def predict_nn_crf(model, vocab, tokens):
    from nn_crf.data import caps_feature, normalize_word
    from nn_crf.inference import viterbi_decode

    word_ids = torch.tensor(
        [vocab.encode(normalize_word(t)) for t in tokens], dtype=torch.long
    )
    caps_ids = torch.tensor([caps_feature(t) for t in tokens], dtype=torch.long)

    with torch.no_grad():
        emissions = model.compute_emissions(word_ids, caps_ids)
    return viterbi_decode(
        emissions, model.transitions, model.start_transitions, model.end_transitions
    )


def predict_linear_crf(model, feat_index, tokens):
    from crf.inference import viterbi_decode

    feature_ids = feat_index.encode_sequence(tokens)
    return viterbi_decode(model, feature_ids)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description="Interactive NER tagging")
    parser.add_argument("--model", default="model.pt", help="Path to checkpoint")
    args = parser.parse_args()

    filename = Path(args.model).name
    model_type = MODEL_FILES.get(filename)
    if model_type is None:
        console.print(f"[red]Unknown model file: {filename}[/red]")
        console.print(f"Expected one of: {', '.join(MODEL_FILES)}")
        return

    ckpt = torch.load(args.model, weights_only=False)
    label_list = ckpt["label_list"]

    if model_type == "bilstm_cnn_crf":
        model, vocab, char_vocab = load_bilstm_cnn_crf(ckpt, label_list)
    elif model_type == "nn_crf":
        model, vocab = load_nn_crf(ckpt, label_list)
    else:
        model, feat_index = load_linear_crf(ckpt, label_list)

    sentence = input("Enter a sentence: ")
    tokens = sentence.strip().split()
    if not tokens:
        console.print("[red]Empty input.[/red]")
        return

    if model_type == "bilstm_cnn_crf":
        pred = predict_bilstm_cnn_crf(model, vocab, char_vocab, tokens)
    elif model_type == "nn_crf":
        pred = predict_nn_crf(model, vocab, tokens)
    else:
        pred = predict_linear_crf(model, feat_index, tokens)

    pred_tags = [label_list[i] for i in pred]

    table = Table(show_header=True)
    table.add_column("Token")
    table.add_column("Tag")
    for tok, tag in zip(tokens, pred_tags):
        table.add_row(tok, tag)
    console.print(table)


if __name__ == "__main__":
    main()
