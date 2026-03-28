# CRF Transition Parameters

## What are they?

Both LinearChainCRF and WindowNNCRF have a `transitions` matrix (num_labels × num_labels) alongside `start_transitions` and `end_transitions`. These score label-to-label dependencies, separate from emissions (which score how features/inputs map to individual labels).

## How are they learned?

CRFs are discriminative models — they model P(y|x) directly:

```
P(y|x) = exp(score(x,y)) / Z(x)
score(x,y) = Σ_t [emission(t, y_t) + transition(y_{t-1}, y_t)]
```

Unlike HMMs, there's no decomposition that allows estimating transitions independently by counting. Emission and transition parameters interact through the partition function Z(x), which sums over all possible label sequences. They must be learned jointly via gradient descent.

| | HMM | CRF |
|---|---|---|
| What transitions represent | log P(y_t \| y_{t-1}) | unnormalized score, no standalone probabilistic meaning |
| How they're learned | counting from labeled data | jointly optimized with all other params |
| End result | similar structure | similar structure |

## Do they still capture transition structure?

Yes. After training, the learned matrix reflects real transition patterns:
- `transitions[B-PER, I-PER]` → high (likely continuation)
- `transitions[O, I-PER]` → very low (illegal in IOB2)
- `transitions[B-LOC, I-PER]` → low (entity type mismatch)

The gradient signal drives this: if the model predicts an unlikely transition, it gets penalized, and backprop adjusts that weight.

A single value like `transitions[A, B] = 3.2` has no meaning in isolation — it only matters relative to other transitions and emissions, after normalization through Z(x). In an HMM, `transitions[A, B] = 0.8` directly means "80% chance of A → B."
