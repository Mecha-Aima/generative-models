---
license: other
tags:
  - masked-autoencoder
  - vae
  - diffusion
  - rag
---

# Weights for the Generative AI assignment 4 app

Trained weights and the retrieval index used by the app in [Mecha-Aima/generative-models](https://github.com/Mecha-Aima/generative-models). All models were trained from scratch on a Colab T4, except the two pretrained models used in the RAG part (MiniLM and Qwen2.5-1.5B-Instruct), which are loaded from their own Hub repos.

| File | What it is | Size |
|---|---|---|
| `mae.pt` | Masked autoencoder state dict (EuroSAT, 3.17M parameters) | 13 MB |
| `vae.pt` | VAE state dict (UHaT characters, 220k parameters) | 0.9 MB |
| `ddpm_unet.pt` | Class-conditional DDPM U-Net state dict (UHaT characters, 4.03M parameters) | 16 MB |
| `chunk_emb.pt` | MiniLM chunk embeddings for the BioASQ corpus, float32, shape (79332, 384) | 122 MB |
| `chunks.json` | The 79,332 text chunks and the abstract id of each chunk | 68 MB |

Load them with the model classes in the GitHub repository (`part_a_mae/mae.py`, `part_b_vae/vae.py`, `part_c_diffusion/diffusion.py`, `part_d_rag/rag.py`). `app/app.py` downloads these files automatically.

## Licences

Coursework weights. The training data keeps its own licences: UHaT is CC BY 4.0, BioASQ (mini) is CC BY 2.5 and `chunks.json` contains BioASQ abstract text, and EuroSAT is described on its [dataset page](https://huggingface.co/datasets/blanchon/EuroSAT_RGB).
