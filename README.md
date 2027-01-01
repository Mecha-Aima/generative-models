# Four generative models: MAE, VAE, DDPM and RAG

Assignment 4 for Generative AI (Fall 2026). Four models, each trained and evaluated in a Colab T4 notebook, plus one local web app that runs all of them.

| Part | Model | Data | Notebook | Code |
|---|---|---|---|---|
| A | Masked autoencoder (ViT, 75% masking) | EuroSAT RGB | `part_a_mae/part_a_mae.ipynb` | `part_a_mae/mae.py` |
| B | Variational autoencoder (latent size 16) | UHaT characters | `part_b_vae/part_b_vae.ipynb` | `part_b_vae/vae.py` |
| C | Class-conditional DDPM (schedule, loss and sampler written by hand; U-Net from `diffusers`) | UHaT characters | `part_c_diffusion/part_c_diffusion.ipynb` | `part_c_diffusion/diffusion.py` |
| D | RAG: MiniLM retriever + Qwen2.5-1.5B-Instruct | BioASQ (mini) | `part_d_rag/part_d_rag.ipynb` | `part_d_rag/rag.py` |

The model code in each `.py` file is the same code as the model cell in its notebook (`python tools/check_sync.py` checks this). Notebooks hold the training and evaluation code. The starter files in `starter/` are the ones from the assignment, unchanged.

Team: one member. Both human evaluations (diffusion blind test, RAG answer review) were done by a single rater.

Weights: https://huggingface.co/aimen-ameer/genai-assignment-4

Blog: [Generative Modelling: MAEs, VAEs, Diffusion & RAG](https://medium.com/@aimo.malik77/generative-modelling-maes-vaes-diffusion-rag-46271f18183b)

## At a glance

**MAE** reconstructs EuroSAT tiles from 25% of their patches (masked input, reconstruction, original):

![MAE reconstructions](results/figures/fig1_reconstructions.png)

**VAE** walks its 16-dimensional latent space from one Urdu character to another:

![VAE interpolation](results/figures/fig2_interpolation.png)

**DDPM** turns noise into a character over 1,000 reverse steps:

![DDPM denoising](results/figures/fig3_denoising.png)

**RAG** retrieval recall on 707 BioASQ test questions:

![Recall at k](results/figures/fig4_recall_at_k.png)

All 40 classes of generated characters are in [`results/figures/fig3_samples.png`](results/figures/fig3_samples.png).

## Repository layout

```
starter/           given data loaders and check_starter.py
part_a_mae/        MAE model + notebook
part_b_vae/        VAE model + notebook
part_c_diffusion/  DDPM schedule, loss, sampler + notebook
part_d_rag/        chunking, embedding, search, metrics, prompt + notebook
task0_check_starter.ipynb   Task 0: runs starter/check_starter.py on Colab
results/           figures, tables.md, metrics_*.json, rag_answers.jsonl, task0 output
app/               Gradio app (app.py)
tools/check_sync.py
```

## Reproducing the results

Training and evaluation run on Colab (T4 GPU). Each notebook clones this repo, reads the UHaT zip from Google Drive, and writes its outputs to its own Drive subfolder.

1. Put the Kaggle UHaT zip on Drive as `My Drive/Projects/GenAI-course/assignment-4/uhat.zip`. EuroSAT and BioASQ download from the Hugging Face Hub inside the notebooks. No API keys are needed.
2. Run `task0_check_starter.ipynb` first (CPU is enough). It confirms the UHaT folder layout that Parts B and C depend on.
3. Run the part notebooks. They are independent of each other, so they can run in parallel. Each saves `checkpoints/`, `exports/` and `results/` under `assignment-4/part_x/` on Drive. The only path setting is the `DRIVE` variable in the first cells.
4. The two human-evaluation sheets (`human_eval_c.csv`, `human_eval_d.csv`) are filled in by hand, then the last cell of the notebook scores them.
5. `uv run python results/make_tables.py` rebuilds `results/tables.md` from `results/metrics_*.json`.

Training times on the T4: MAE 6.9 min, VAE 0.5 min, DDPM 37.7 min.

## Running the app

The app needs the trained weights, which are not committed. They are on Hugging Face: https://huggingface.co/aimen-ameer/genai-assignment-4

```bash
git clone https://github.com/Mecha-Aima/generative-models.git
cd generative-models
uv sync
uv run hf download aimen-ameer/genai-assignment-4 --local-dir app/weights   # optional, the app downloads missing files itself
uv run python app/app.py
```

Then open the printed local address. The app has four tabs:

- **MAE:** pick a EuroSAT test tile, see the masked input, the reconstruction and the original, plus the predicted land cover.
- **VAE:** a button for new random characters, and a slider that interpolates between two characters (chosen by seed).
- **Diffusion:** pick a character and generate 8 new samples.
- **RAG:** ask a biomedical question and get an answer with the retrieved passages, their abstract ids, and the notice "For educational use only. Not medical advice."

First-launch notes:

- The MAE tab downloads EuroSAT from the Hub and trains the linear classifier on the 160 labelled images (same recipe as the notebook: AdamW, learning rate 1e-3, 200 full-batch steps). The classifier is cached in `app/weights/mae_head.pt`. The notebook's own classifier was not saved, so the app's copy was not separately evaluated; the reported 52.5% is from the notebook run.
- The RAG tab downloads MiniLM and Qwen2.5-1.5B-Instruct (about 3 GB) on first use.
- The app uses an Apple GPU (MPS) when available and falls back to the CPU. Diffusion sampling (1,000 steps) took about 22 ms per step on MPS in a quick check.

<!-- App screenshots: save them as results/screenshots/{mae,vae,diffusion,rag}.png and uncomment.
![MAE tab](results/screenshots/mae.png)
![VAE tab](results/screenshots/vae.png)
![Diffusion tab](results/screenshots/diffusion.png)
![RAG tab](results/screenshots/rag.png)
-->

## Results

Full tables are in `results/tables.md`; figures are in `results/figures/`.

| Result | Value |
|---|---|
| MAE few-label classifier, test accuracy (160 labels) | 52.54% |
| VAE test negative ELBO (reconstruction + KL, nats) | 130.93 = 105.93 + 25.00 |
| Diffusion blind test, correct (of 40, single rater) | 28 |

| Retrieval (707 test questions) | Hit@1 | Hit@5 | Hit@10 | Recall@1 | Recall@5 | Recall@10 | MRR@10 |
|---|---|---|---|---|---|---|---|
| MiniLM, 79,332 chunks | 0.6223 | 0.8161 | 0.8614 | 0.6223 | 0.5863 | 0.6024 | 0.7061 |

| Generation (first 100 questions) | Value |
|---|---|
| ROUGE-L | 0.2953 |
| Citation precision | 0.5942 |
| "I don't know" rate | 4.00% |
| Human: supported / correct (of 20, single rater) | 13 / 11 |

| Model | Parameters | Final training loss | Time / GPU |
|---|---|---|---|
| MAE (encoder + decoder) | 3,173,248 | 0.005562 | 6.9 min / Tesla T4 |
| VAE | 220,385 | 130.37 | 0.5 min / Tesla T4 |
| DDPM U-Net | 4,028,353 | 0.02335 | 37.7 min / Tesla T4 |

## Known limitations

- The reconstruction figures use the first 8 (MAE) and 16 (VAE) test images. Both test splits are sorted by class, so each figure shows a single class.
- The MAE was pretrained for 100 epochs and its loss was still decreasing.
- Human evaluations used one rater and small samples (40 images, 20 answers), so the numbers carry wide uncertainty.

## Data and model licences

- EuroSAT RGB: see the [dataset page](https://huggingface.co/datasets/blanchon/EuroSAT_RGB).
- UHaT: CC BY 4.0.
- BioASQ (mini): CC BY 2.5. The RAG index in the weights repo contains the abstract text.
- sentence-transformers/all-MiniLM-L6-v2 and Qwen/Qwen2.5-1.5B-Instruct: Apache-2.0.
