"""
Vocabulary & data loading for NN+CRF (Collobert et al. 2011, Section 3.4).
"""

import re

import torch
from datasets import load_dataset


class Vocab:
    """Word → id mapping with <PAD> and <RARE> special tokens."""

    PAD = "<PAD>"
    RARE = "<RARE>"

    def __init__(self):
        self.word2id: dict[str, int] = {self.PAD: 0, self.RARE: 1}
        self.frozen = False

    def __len__(self):
        return len(self.word2id)

    def add(self, word: str) -> int:
        if word not in self.word2id and not self.frozen:
            self.word2id[word] = len(self.word2id)
        return self.word2id.get(word, self.word2id[self.RARE])

    def encode(self, word: str) -> int:
        return self.word2id.get(word, self.word2id[self.RARE])

    def freeze(self):
        self.frozen = True


def normalize_word(word: str) -> str:
    """Lowercase + replace digit sequences with '0'."""
    return re.sub(r"\d+", "0", word.lower())


def caps_feature(word: str) -> int:
    """Capitalization category: 0=lower, 1=upper, 2=title, 3=other."""
    if word.islower():
        return 0
    if word.isupper():
        return 1
    if word[0].isupper() and word[1:].islower():
        return 2
    return 3


def load_conll2003_nn(
    train_size: int = 10000, test_size: int = 100, max_len: int = 100
):
    """
    Load CoNLL-2003, build vocab, return data as (word_ids, caps_ids, y, tokens) tuples.

    Returns:
        (train_data, test_data, label_list, vocab)
    """
    ds = load_dataset("eriktks/conll2003", trust_remote_code=True)
    label_list = ds["train"].features["ner_tags"].feature.names

    vocab = Vocab()

    def process_split(split_name, max_examples, build_vocab=False):
        data = []
        for ex in ds[split_name]:
            tokens = ex["tokens"]
            tags = ex["ner_tags"]
            if len(tokens) > max_len or len(tokens) == 0:
                continue

            word_ids = []
            caps_ids = []
            for tok in tokens:
                norm = normalize_word(tok)
                if build_vocab:
                    word_ids.append(vocab.add(norm))
                else:
                    word_ids.append(vocab.encode(norm))
                caps_ids.append(caps_feature(tok))

            data.append((
                torch.tensor(word_ids, dtype=torch.long),
                torch.tensor(caps_ids, dtype=torch.long),
                torch.tensor(tags, dtype=torch.long),
                tokens,
            ))
            if len(data) >= max_examples:
                break
        return data

    train_data = process_split("train", train_size, build_vocab=True)
    vocab.freeze()
    test_data = process_split("validation", test_size)

    return train_data, test_data, label_list, vocab


def load_conll2003_nn_split(
    split: str, vocab: Vocab, num_samples: int = 1000, max_len: int = 100
) -> tuple[list, list[str]]:
    """Load a single split with a pre-existing frozen Vocab.
    Returns (data, label_list)."""
    ds = load_dataset("eriktks/conll2003", trust_remote_code=True)
    label_list = ds["train"].features["ner_tags"].feature.names

    data = []
    for ex in ds[split]:
        tokens = ex["tokens"]
        tags = ex["ner_tags"]
        if len(tokens) > max_len or len(tokens) == 0:
            continue
        word_ids = torch.tensor([vocab.encode(normalize_word(t)) for t in tokens], dtype=torch.long)
        caps_ids = torch.tensor([caps_feature(t) for t in tokens], dtype=torch.long)
        y = torch.tensor(tags, dtype=torch.long)
        data.append((word_ids, caps_ids, y, tokens))
        if len(data) >= num_samples:
            break

    return data, label_list
