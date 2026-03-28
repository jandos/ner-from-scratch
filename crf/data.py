"""
CoNLL-2003 NER dataset loading + feature extraction.
"""

import torch
from datasets import load_dataset

from crf.features import FeatureIndex


def load_conll2003(
    train_size: int = 10000, test_size: int = 100, max_len: int = 100
) -> tuple[list, list, list[str], FeatureIndex]:
    """
    Load CoNLL-2003 NER dataset.

    Returns:
        (train_data, test_data, label_list, feat_index)
        Each item: (feature_ids, y_tensor, tokens)
    """
    ds = load_dataset("eriktks/conll2003", trust_remote_code=True)
    label_list = ds["train"].features["ner_tags"].feature.names

    feat_index = FeatureIndex()

    def process_split(split_name: str, max_examples: int, extract_all: bool = False) -> list:
        data = []
        for ex in ds[split_name]:
            tokens = ex["tokens"]
            tags = ex["ner_tags"]
            if len(tokens) > max_len or len(tokens) == 0:
                continue
            fids = feat_index.encode_sequence(tokens)
            y = torch.tensor(tags, dtype=torch.long)
            data.append((fids, y, tokens))
            if not extract_all and len(data) >= max_examples:
                break
        return data[:max_examples]

    train_data = process_split("train", train_size, extract_all=True)
    feat_index.freeze()
    test_data = process_split("validation", test_size)

    return train_data, test_data, label_list, feat_index


def load_conll2003_split(
    split: str, feat_index: FeatureIndex, num_samples: int = 1000, max_len: int = 100
) -> tuple[list, list[str]]:
    """Load a single split with a pre-existing (frozen) feat_index.
    Returns (data, label_list)."""
    ds = load_dataset("eriktks/conll2003", trust_remote_code=True)
    label_list = ds["train"].features["ner_tags"].feature.names

    data = []
    for ex in ds[split]:
        tokens = ex["tokens"]
        tags = ex["ner_tags"]
        if len(tokens) > max_len or len(tokens) == 0:
            continue
        fids = feat_index.encode_sequence(tokens)
        y = torch.tensor(tags, dtype=torch.long)
        data.append((fids, y, tokens))
        if len(data) >= num_samples:
            break

    return data, label_list
