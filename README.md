# Exploring NER: CRF, NN + CRF and beyond

> Disclaimer: most of the code is AI written

Code is meant for learning purposes, especially if you have difficulties (like me) understanding
academic papers, and reading code is easier for you. Basic understanding of Machine learning
theory and libraries (PyTorch) is still required.

All implementations are evaluated on CoNLL-2003 dataset.

Content:
- [Exploring NER: CRF, NN + CRF and beyond](#exploring-ner-crf-nn--crf-and-beyond)
  - [Implementations \& papers](#implementations--papers)
  - [Prerequisites](#prerequisites)
  - [Running scripts](#running-scripts)
  - [Evaluation Results](#evaluation-results)
  - [Todo](#todo)


## Implementations & papers

1. `crf`: A minimal linear-chain CRF implementation, following **Lafferty, McCallum & Pereira (2001)** — "Conditional Random Fields: Probabilistic Models for Segmenting and Labeling Sequence Data".
2. `nn_crf`: A window-based NN+CRF, following **Collobert et al. (2011)** — "Natural Language Processing (almost) from Scratch"
3. `nn_crf_glove`: NN+CRF with pretrained GloVe 6B 100d embeddings (same architecture as #2, but uses GloVe instead of learned embeddings).
4. `bilstm_cnn_crf`: A BiLSTM-CNN-CRF, following **Ma & Hovy (2016)** — "End-to-end Sequence Labeling via Bi-directional LSTM-CNNs-CRF".

## Prerequisites

This project uses [uv](https://docs.astral.sh/uv/) for dependency management. Install it with:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Some models require GloVe embeddings:

```bash
mkdir -p ~/.cache/glove
curl -Lo /tmp/glove.6B.zip https://nlp.stanford.edu/data/glove.6B.zip
unzip /tmp/glove.6B.zip glove.6B.100d.txt -d ~/.cache/glove
rm /tmp/glove.6B.zip
```

## Running scripts

**Training models:**

```bash
# Saves models to corresponding files, which can be used by evaluation scripts
uv run python -m crf
uv run python -m nn_crf
uv run python -m nn_crf_glove
uv run python -m bilstm_cnn_crf
```

**Interact with the model:**
```bash
uv run python main.py --model linear_crf_model.pt
uv run python main.py --model nn_crf_model.pt
uv run python main.py --model nn_crf_glove_model.pt
uv run python main.py --model bilstm_cnn_crf_model.pt
```

**Evaluate on CoNLL-2003 dataset:**
```bash
uv run python evaluate.py --model linear_crf_model.pt
uv run python evaluate.py --model nn_crf_model.pt
uv run python evaluate.py --model nn_crf_glove_model.pt
uv run python evaluate.py --model bilstm_cnn_crf_model.pt
```

## Evaluation Results

| Name | Training Params | Model Size | Precision | Recall | F1 |
|------|-----------------|------------|-----------|--------|----|
|Raw CRF|10K Samples, 15 Epochs|1.56M (mostly sparse feature weights)|0.693|0.635|0.663|
|NN + CRF|10K Samples, 20 Epochs|791K (smallest — 50d embeddings)|0.788|0.750|0.768|
|NN + CRF (GloVe)|10K Samples, 9 Epochs|1.57M (100d embeddings double the cost)|0.745|0.705|0.725|
|BiLSTM-CNN-CRF|10K Samples, 25 Epochs|1.95M (LSTM + char CNN adds overhead)|0.921|0.916|0.918|

## Todo

- Add learnings and findings
- Explain layers of each model implementation