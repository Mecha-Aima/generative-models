import json
import re
import sys
from functools import lru_cache
from pathlib import Path

import gradio as gr
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
for part in ["starter", "part_a_mae", "part_b_vae", "part_c_diffusion", "part_d_rag"]:
    sys.path.append(str(ROOT / part))

from eurosat import CLASS_NAMES as LAND_COVER, few_label_indices, load_eurosat_split, patchify, unpatchify
from mae import MAE
from vae import VAE
from diffusion import make_unet, sample
from rag import embed, generate

HF_REPO = "aimen-ameer/genai-assignment-4"
WEIGHTS = ROOT / "app" / "weights"
RETRIEVER = "sentence-transformers/all-MiniLM-L6-v2"
GENERATOR = "Qwen/Qwen2.5-1.5B-Instruct"
NOTICE = "For educational use only. Not medical advice."
device = "mps" if torch.backends.mps.is_available() else "cpu"
CHARS = ["alif", "alif mad aa", "ayn", "baa", "bari yaa", "cheey", "choti yaa", "daal", "dhaal", "faa",
         "gaaf", "ghain", "haa1", "haa2", "haa3", "hamza", "jeem", "kaaf", "khaa", "laam", "meem", "noon",
         "noonghunna", "paa", "qaaf", "raa", "rhraa", "seen", "seey", "sheen", "swaad", "taa", "ttaa", "twa",
         "waw", "zaaa", "zaal", "zhaa", "zwaa", "zwaad"]


def weight(name):
    path = WEIGHTS / name
    if not path.exists():
        hf_hub_download(HF_REPO, name, local_dir=WEIGHTS)
    return path


def to_img(x):
    return (x.clamp(0, 1).permute(1, 2, 0).squeeze(-1).cpu().numpy() * 255).astype(np.uint8)


@lru_cache
def mae_assets():
    model = MAE()
    model.load_state_dict(torch.load(weight("mae.pt"), map_location="cpu"))
    model.eval()
    head = nn.Linear(192, 10)
    head_path = WEIGHTS / "mae_head.pt"
    if head_path.exists():
        head.load_state_dict(torch.load(head_path))
    else:
        x_tr, y_tr = load_eurosat_split("train")
        few = few_label_indices(y_tr)
        with torch.no_grad():
            feats = model.features(x_tr[few])
        opt = torch.optim.AdamW(head.parameters(), lr=1e-3)
        for _ in range(200):
            loss = F.cross_entropy(head(feats), y_tr[few])
            opt.zero_grad()
            loss.backward()
            opt.step()
        torch.save(head.state_dict(), head_path)
    x_te, y_te = load_eurosat_split("test")
    return model, head, x_te, y_te


def mae_demo(index):
    model, head, x_te, y_te = mae_assets()
    x = x_te[int(index):int(index) + 1]
    with torch.no_grad():
        _, pred, mask = model(x)
        guess = head(model.features(x)).argmax(1).item()
    patches = patchify(x)                                       # (1, 64, 192)
    m = mask.unsqueeze(-1)                                      # (1, 64, 1)
    masked = unpatchify(patches * (1 - m) + 0.5 * m)            # (1, 3, 64, 64)
    recon = unpatchify(patches * (1 - m) + pred * m)            # (1, 3, 64, 64)
    label = f"Predicted: {LAND_COVER[guess]} | true: {LAND_COVER[y_te[int(index)]]}"
    return to_img(masked[0]), to_img(recon[0]), to_img(x[0]), label


@lru_cache
def vae_model():
    model = VAE()
    model.load_state_dict(torch.load(weight("vae.pt"), map_location="cpu"))
    return model.eval()


def vae_samples():
    with torch.no_grad():
        imgs = torch.sigmoid(vae_model().decode(torch.randn(16, 16)))       # (16, 1, 28, 28)
    return [to_img(i) for i in imgs]


def vae_interpolate(seed_a, seed_b, t):
    za = torch.randn(1, 16, generator=torch.Generator().manual_seed(int(seed_a)))
    zb = torch.randn(1, 16, generator=torch.Generator().manual_seed(int(seed_b)))
    with torch.no_grad():
        a, mid, b = [torch.sigmoid(vae_model().decode(z))[0] for z in (za, (1 - t) * za + t * zb, zb)]
    return [(to_img(a), "A"), (to_img(mid), f"t = {t:.2f}"), (to_img(b), "B")]


@lru_cache
def unet_model():
    unet = make_unet()
    unet.load_state_dict(torch.load(weight("ddpm_unet.pt"), map_location="cpu"))
    return unet.to(device).eval()


def write_character(name):
    y = torch.full((8,), CHARS.index(name), device=device)
    images, _ = sample(unet_model(), y, keep=())                # (8, 1, 28, 28) in [-1, 1]
    return [to_img((i + 1) / 2) for i in images]


@lru_cache
def rag_assets():
    tok = AutoTokenizer.from_pretrained(RETRIEVER)
    enc = AutoModel.from_pretrained(RETRIEVER).eval()
    chunks = json.load(open(weight("chunks.json")))
    index = torch.load(weight("chunk_emb.pt"))                  # (n_chunks, 384)
    lm_tok = AutoTokenizer.from_pretrained(GENERATOR)
    lm = AutoModelForCausalLM.from_pretrained(GENERATOR, dtype=torch.float16 if device == "mps" else torch.float32)
    return tok, enc, chunks, index, lm_tok, lm.to(device).eval()


def answer(question):
    tok, enc, chunks, index, lm_tok, lm = rag_assets()
    q = embed([question], tok, enc)                             # (1, 384)
    top = (q @ index.T).topk(5).indices[0].tolist()
    passages = [chunks["texts"][c] for c in top]
    text = generate(question, passages, lm_tok, lm)
    cited = {int(n) for g in re.findall(r"\[([\d,\s]+)\]", text) for n in re.findall(r"\d+", g)}
    lines = [f"**Answer:** {text}", f"*{NOTICE}*", "**Retrieved passages**"]
    for i, c in enumerate(top, 1):
        lines.append(f"**[{i}] abstract {chunks['doc_ids'][c]}{' (cited)' if i in cited else ''}:** {passages[i - 1]}")
    return "\n\n".join(lines)


with gr.Blocks(title="Four generative models") as demo:
    gr.Markdown("# Four generative models\nMasked autoencoder, VAE, diffusion and RAG, all running on your machine.")
    with gr.Tab("MAE"):
        gr.Markdown("Pick a EuroSAT test tile. 75% of its patches are hidden at random, the MAE rebuilds them, and a linear classifier on the frozen encoder predicts the land cover.")
        tile = gr.Slider(0, 5399, value=0, step=1, label="Test tile")
        mae_run = gr.Button("Mask and reconstruct")
        with gr.Row():
            masked_out = gr.Image(label="Masked input", height=256)
            recon_out = gr.Image(label="Reconstruction", height=256)
            orig_out = gr.Image(label="Original", height=256)
        mae_label = gr.Textbox(label="Land cover")
        mae_run.click(mae_demo, tile, [masked_out, recon_out, orig_out, mae_label])
    with gr.Tab("VAE"):
        gr.Markdown("New characters decoded from random latent vectors, and a slider that morphs between two characters (A and B are chosen by seed).")
        new = gr.Button("New random characters")
        samples_out = gr.Gallery(label="Samples", columns=8, height=300)
        new.click(vae_samples, None, samples_out)
        with gr.Row():
            seed_a = gr.Number(value=1, precision=0, label="Seed A")
            seed_b = gr.Number(value=2, precision=0, label="Seed B")
            t = gr.Slider(0, 1, value=0.5, step=0.05, label="Interpolation t")
        interp_out = gr.Gallery(label="Interpolation", columns=3, height=300)
        for control in (seed_a, seed_b, t):
            control.change(vae_interpolate, [seed_a, seed_b, t], interp_out)
    with gr.Tab("Diffusion"):
        gr.Markdown("Pick a character and the diffusion model writes 8 new versions from pure noise. This runs 1,000 denoising steps: about half a minute on an Apple GPU, longer on a plain CPU.")
        char = gr.Dropdown(CHARS, value="alif", label="Character")
        write = gr.Button("Generate 8 samples")
        diff_out = gr.Gallery(label="Samples", columns=8, height=300)
        write.click(write_character, char, diff_out)
    with gr.Tab("RAG"):
        gr.Markdown(f"Ask a biomedical research question. The answer is generated from the top 5 retrieved PubMed passages.\n\n**{NOTICE}**")
        question = gr.Textbox(label="Question", placeholder="Is capmatinib effective for glioblastoma?")
        ask = gr.Button("Answer")
        rag_out = gr.Markdown()
        ask.click(answer, question, rag_out)

if __name__ == "__main__":
    demo.launch()
