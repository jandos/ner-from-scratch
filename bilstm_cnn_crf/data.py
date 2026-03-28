"""
Vocabulary & data loading for BiLSTM-CNN-CRF (Ma & Hovy 2016).
"""

import math
import re
from pathlib import Path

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


class CharVocab:
    """Character → id mapping with <PAD> and <UNK> special tokens."""

    PAD = "<PAD>"
    UNK = "<UNK>"

    def __init__(self):
        self.char2id: dict[str, int] = {self.PAD: 0, self.UNK: 1}
        self.frozen = False

    def __len__(self):
        return len(self.char2id)

    def add(self, char: str) -> int:
        if char not in self.char2id and not self.frozen:
            self.char2id[char] = len(self.char2id)
        return self.char2id.get(char, self.char2id[self.UNK])

    def encode(self, char: str) -> int:
        return self.char2id.get(char, self.char2id[self.UNK])

    def freeze(self):
        self.frozen = True


def normalize_word(word: str) -> str:
    """Lowercase + replace digit sequences with '0'."""
    return re.sub(r"\d+", "0", word.lower())


def load_glove(vocab: Vocab, dim: int = 100) -> torch.Tensor:
    """Load GloVe embeddings for words in vocab.

    Looks for ~/.cache/glove/glove.6B.{dim}d.txt.
    Returns (vocab_size, dim) tensor.
    """
    path = Path.home() / ".cache" / "glove" / f"glove.6B.{dim}d.txt"
    if not path.exists():
        raise FileNotFoundError(
            f"GloVe file not found at {path}\n"
            f"Download from: https://nlp.stanford.edu/data/glove.6B.zip\n"
            f"Extract glove.6B.{dim}d.txt to {path.parent}/"
        )

    bound = math.sqrt(3.0 / dim)
    weights = torch.empty(len(vocab), dim).uniform_(-bound, bound)
    weights[0].zero_()  # PAD = zeros

    found = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip().split(" ")
            word = parts[0]
            if word in vocab.word2id:
                vec = torch.tensor([float(x) for x in parts[1:]])
                weights[vocab.word2id[word]] = vec
                found += 1

    print(f"GloVe: loaded {found}/{len(vocab)} word vectors")
    return weights


def load_conll2003_bilstm(
    train_size: int = 10000, test_size: int = 100, max_len: int = 100
):
    """
    Load CoNLL-2003, build word+char vocab, return data.

    Each item: (word_ids, char_ids_list, y, tokens)
    where char_ids_list is a list of T tensors (one per word).

    Returns:
        (train_data, test_data, label_list, vocab, char_vocab)
    """
    ds = load_dataset("eriktks/conll2003", trust_remote_code=True)
    label_list = ds["train"].features["ner_tags"].feature.names

    vocab = Vocab()
    char_vocab = CharVocab()

    def process_split(split_name, max_examples, build_vocab=False):
        data = []
        for ex in ds[split_name]:
            tokens = ex["tokens"]
            tags = ex["ner_tags"]
            if len(tokens) > max_len or len(tokens) == 0:
                continue

            word_ids = []
            char_ids_list = []
            for tok in tokens:
                norm = normalize_word(tok)
                if build_vocab:
                    word_ids.append(vocab.add(norm))
                    char_ids = [char_vocab.add(c) for c in tok]
                else:
                    word_ids.append(vocab.encode(norm))
                    char_ids = [char_vocab.encode(c) for c in tok]
                char_ids_list.append(torch.tensor(char_ids, dtype=torch.long))

            data.append((
                torch.tensor(word_ids, dtype=torch.long),
                char_ids_list,
                torch.tensor(tags, dtype=torch.long),
                tokens,
            ))
            if len(data) >= max_examples:
                break
        return data

    train_data = process_split("train", train_size, build_vocab=True)
    vocab.freeze()
    char_vocab.freeze()
    test_data = process_split("validation", test_size)

    return train_data, test_data, label_list, vocab, char_vocab


def load_conll2003_bilstm_split(
    split: str, vocab: Vocab, char_vocab: CharVocab,
    num_samples: int = 1000, max_len: int = 100,
) -> tuple[list, list[str]]:
    """Load a single split with pre-existing frozen vocabs."""
    ds = load_dataset("eriktks/conll2003", trust_remote_code=True)
    label_list = ds["train"].features["ner_tags"].feature.names

    data = []
    for ex in ds[split]:
        tokens = ex["tokens"]
        tags = ex["ner_tags"]
        if len(tokens) > max_len or len(tokens) == 0:
            continue

        word_ids = [vocab.encode(normalize_word(t)) for t in tokens]
        char_ids_list = [
            torch.tensor([char_vocab.encode(c) for c in t], dtype=torch.long)
            for t in tokens
        ]

        data.append((
            torch.tensor(word_ids, dtype=torch.long),
            char_ids_list,
            torch.tensor(tags, dtype=torch.long),
            tokens,
        ))
        if len(data) >= num_samples:
            break

    return data, label_list


def collate_fn(batch):
    """Collate variable-length sentences into padded batches.

    Returns:
        word_ids: (B, max_sent_len)
        char_ids: (B, max_sent_len, max_word_len)
        labels:   (B, max_sent_len)
        lengths:  (B,) actual sentence lengths
    """
    word_ids_list, char_ids_lists, labels_list, _ = zip(*batch)
    lengths = torch.tensor([len(w) for w in word_ids_list], dtype=torch.long)
    max_sent_len = lengths.max().item()

    # Find max word length across all words in batch
    max_word_len = max(
        c.shape[0]
        for char_ids_list in char_ids_lists
        for c in char_ids_list
    )
    max_word_len = max(max_word_len, 1)

    B = len(batch)
    word_ids = torch.zeros(B, max_sent_len, dtype=torch.long)
    char_ids = torch.zeros(B, max_sent_len, max_word_len, dtype=torch.long)
    labels = torch.zeros(B, max_sent_len, dtype=torch.long)

    for i in range(B):
        T = lengths[i].item()
        word_ids[i, :T] = word_ids_list[i]
        labels[i, :T] = labels_list[i]
        for j in range(T):
            clen = char_ids_lists[i][j].shape[0]
            char_ids[i, j, :clen] = char_ids_lists[i][j]

    return word_ids, char_ids, labels, lengths
