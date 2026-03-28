"""Shared model loading utilities for all CRF model types."""

# Checkpoint filename → model type
MODEL_FILES = {
    "linear_crf_model.pt": "crf",
    "nn_crf_model.pt": "nn_crf",
    "nn_crf_glove_model.pt": "nn_crf",  # same architecture, different embeddings
    "bilstm_cnn_crf_model.pt": "bilstm_cnn_crf",
}


def load_bilstm_cnn_crf(ckpt, label_list):
    from bilstm_cnn_crf.data import CharVocab, Vocab
    from bilstm_cnn_crf.model import BiLSTMCNNCRF

    vocab = Vocab()
    vocab.word2id = ckpt["vocab_word2id"]
    vocab.freeze()

    char_vocab = CharVocab()
    char_vocab.char2id = ckpt["char_vocab_char2id"]
    char_vocab.freeze()

    model = BiLSTMCNNCRF(
        vocab_size=len(vocab),
        char_vocab_size=len(char_vocab),
        num_labels=len(label_list),
    )
    model.load_state_dict(ckpt["state_dict"])
    return model, vocab, char_vocab


def load_nn_crf(ckpt, label_list):
    from nn_crf.data import Vocab
    from nn_crf.model import WindowNNCRF

    vocab = Vocab()
    vocab.word2id = ckpt["vocab_word2id"]
    vocab.freeze()

    word_dim = ckpt["state_dict"]["word_emb.weight"].shape[1]
    model = WindowNNCRF(
        vocab_size=len(vocab), num_labels=len(label_list), word_dim=word_dim
    )
    model.load_state_dict(ckpt["state_dict"])
    return model, vocab


def load_linear_crf(ckpt, label_list):
    from crf.features import FeatureIndex
    from crf.model import LinearChainCRF

    feat_index = FeatureIndex()
    feat_index._map = ckpt["feat_map"]
    feat_index.freeze()

    model = LinearChainCRF(num_labels=len(label_list), num_features=len(feat_index))
    model.load_state_dict(ckpt["state_dict"])
    return model, feat_index
