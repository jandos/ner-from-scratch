"""
Batch evaluation on CoNLL-2003. Detects model type from checkpoint filename.

Usage: python evaluate.py --model <checkpoint.pt> [--split validation] [--num-samples 1000]
"""

import argparse
from pathlib import Path

import torch
from rich.console import Console

from models import MODEL_FILES, load_bilstm_cnn_crf, load_linear_crf, load_nn_crf

console = Console()


def load_data_bilstm_cnn_crf(split, vocab, char_vocab, num_samples):
    from bilstm_cnn_crf.data import load_conll2003_bilstm_split

    return load_conll2003_bilstm_split(split, vocab, char_vocab, num_samples=num_samples)


def load_data_nn_crf(split, vocab, num_samples):
    from nn_crf.data import load_conll2003_nn_split

    return load_conll2003_nn_split(split, vocab, num_samples=num_samples)


def load_data_linear_crf(split, feat_index, num_samples):
    from crf.data import load_conll2003_split

    return load_conll2003_split(split, feat_index, num_samples=num_samples)


def main():
    parser = argparse.ArgumentParser(description="Evaluate a CRF checkpoint")
    parser.add_argument("--model", default="model.pt", help="Path to checkpoint")
    parser.add_argument("--split", default="validation", help="Dataset split")
    parser.add_argument(
        "--num-samples", type=int, default=1000, help="Number of samples"
    )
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
        from bilstm_cnn_crf.train import evaluate

        model, vocab, char_vocab = load_bilstm_cnn_crf(ckpt, label_list)
        console.print(
            f"[bold]Loading {args.split} ({args.num_samples} samples) [BiLSTM-CNN-CRF]...[/bold]"
        )
        data, _ = load_data_bilstm_cnn_crf(args.split, vocab, char_vocab, args.num_samples)

    elif model_type == "nn_crf":
        from nn_crf.train import evaluate

        model, vocab = load_nn_crf(ckpt, label_list)
        console.print(
            f"[bold]Loading {args.split} ({args.num_samples} samples) [NN+CRF]...[/bold]"
        )
        data, _ = load_data_nn_crf(args.split, vocab, args.num_samples)

    else:
        from crf.train import evaluate

        model, feat_index = load_linear_crf(ckpt, label_list)
        console.print(f"[bold]Loading {args.split} ({args.num_samples} samples) [CRF]...[/bold]")
        data, _ = load_data_linear_crf(args.split, feat_index, args.num_samples)

    console.print(f"Loaded {len(data)} examples\n")

    acc, p, r, f1 = evaluate(model, data, label_list)
    console.print(f"[bold]Results:[/bold] acc={acc:.3f}  P={p:.3f}  R={r:.3f}  F1={f1:.3f}")


if __name__ == "__main__":
    main()
