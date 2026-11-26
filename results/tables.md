# Results tables

## Table 1: Data
| Item | Value |
|---|---|
| EuroSAT train / test images; labelled images used | 16,200 / 5,400; 160 |
| UHaT character classes; train / test images | 40; 28,328 / 4,747 |
| BioASQ abstracts; chunks; test questions | 40,181; 79,332; 707 |
| Mean number of relevant abstracts per test question | 8.663 |

## Table 2: Training
| Model | Parameters | Final training loss | Time / GPU |
|---|---|---|---|
| MAE (encoder + decoder) | 3,173,248 | 0.005562 | 6.9 min / Tesla T4 |
| VAE | 220,385 | 130.37 | 0.5 min / Tesla T4 |
| DDPM U-Net | 4,028,353 | 0.02335 | 37.7 min / Tesla T4 |

Final training loss: MAE is the masked-patch MSE, VAE is the training negative ELBO in nats per image, DDPM is the mean-pixel epsilon MSE (L_simple).

## Table 3: Image results
| Item | Value |
|---|---|
| MAE few-label classifier: test accuracy | 52.54% |
| VAE: test negative ELBO = reconstruction + KL (nats) | 130.93 = 105.93 + 25.00 |
| Diffusion: blind test, correct (of 40), single rater | 28 |

## Table 4: Retrieval
| Hit@1 | Hit@5 | Hit@10 | Recall@1 | Recall@5 | Recall@10 | MRR@10 |
|---|---|---|---|---|---|---|
| 0.6223 | 0.8161 | 0.8614 | 0.6223 | 0.5863 | 0.6024 | 0.7061 |

## Table 5: Generation (100 questions)
| Item | Value |
|---|---|
| ROUGE-L | 0.2953 |
| Citation precision | 0.5942 |
| "I don't know" rate | 4.00% |
| Human: supported (of 20), single rater | 13 |
| Human: correct (of 20), single rater | 11 |
