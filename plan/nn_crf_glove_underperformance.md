# NN+CRF (GloVe) underperforms NN+CRF — analysis & fixes

NN+CRF: F1=0.768 | NN+CRF (GloVe): F1=0.725

## Root causes

1. **Too many params for 10K samples** — GloVe model has 1.57M params vs 791K. Input layer goes from 275-dim to 525-dim (`5*(100+5)` vs `5*(50+5)`), but hidden=300 and data size stay the same. Likely overfitting.

2. **GloVe embeddings get destroyed** — Adam at lr=0.005 aggressively updates pretrained weights from epoch 1. The initialization advantage washes out quickly.

3. **Hidden layer bottleneck** — 300 units was tuned for 275-dim input. With 525-dim input it's an information bottleneck.

4. **Coarse early stopping** — evaluating every 3 epochs means the best model might be missed (e.g., peak at epoch 7/8, but checkpoints at 6/9).

## Potential fixes to try

- [ ] Freeze embeddings for first 5-10 epochs, then fine-tune with lower lr
- [ ] Use separate param groups: lower lr (e.g., 1e-4) for embeddings, normal lr for the rest
- [ ] Increase hidden layer to 500+ to match the larger input
- [ ] Evaluate every epoch instead of every 3
- [ ] Try SGD with momentum instead of Adam (gentler on pretrained weights — this is what BiLSTM-CNN-CRF does successfully)
- [ ] Increase training data beyond 10K samples

## Reference

BiLSTM-CNN-CRF avoids all these issues: SGD + lr decay, bidirectional hidden=400, gradient clipping.
