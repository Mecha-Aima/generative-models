import json
from pathlib import Path

here = Path(__file__).parent
m = {p: json.loads((here / f"metrics_{p}.json").read_text()) if (here / f"metrics_{p}.json").exists() else {} for p in "abcd"}


def get(part, table, key, fmt="{}"):
    value = m[part].get(table, {}).get(key)
    return "pending" if value is None else fmt.format(value)


def train_row(part):
    t = m[part].get("table2")
    if t is None:
        return "pending | pending | pending | pending"
    return f"{t['model']} | {t['params']:,} | {t['final_loss']:.5g} | {t['time_s'] / 60:.1f} min / {t['gpu']}"



vae = m["b"].get("table3")
vae_text = "pending" if vae is None else f"{vae['vae_test_neg_elbo']:.2f} = {vae['vae_test_recon']:.2f} + {vae['vae_test_kl']:.2f}"
t4 = [get("d", "table4", k, "{:.4f}") for k in ("hit@1", "hit@5", "hit@10", "recall@1", "recall@5", "recall@10", "mrr@10")]

text = f"""# Results tables

## Table 1: Data
| Item | Value |
|---|---|
| EuroSAT train / test images; labelled images used | {get("a", "table1", "eurosat_train", "{:,}")} / {get("a", "table1", "eurosat_test", "{:,}")}; {get("a", "table1", "labelled_used")} |
| UHaT character classes; train / test images | {get("b", "table1", "uhat_classes")}; {get("b", "table1", "uhat_train", "{:,}")} / {get("b", "table1", "uhat_test", "{:,}")} |
| BioASQ abstracts; chunks; test questions | {get("d", "table1", "abstracts", "{:,}")}; {get("d", "table1", "chunks", "{:,}")}; {get("d", "table1", "test_questions")} |
| Mean number of relevant abstracts per test question | {get("d", "table1", "mean_relevant", "{:.3f}")} |

## Table 2: Training
| Model | Parameters | Final training loss | Time / GPU |
|---|---|---|---|
| {train_row("a")} |
| {train_row("b")} |
| {train_row("c")} |

Final training loss: MAE is the masked-patch MSE, VAE is the training negative ELBO in nats per image, DDPM is the mean-pixel epsilon MSE (L_simple).

## Table 3: Image results
| Item | Value |
|---|---|
| MAE few-label classifier: test accuracy | {get("a", "table3", "mae_test_accuracy", "{:.2%}")} |
| VAE: test negative ELBO = reconstruction + KL (nats) | {vae_text} |
| Diffusion: blind test, correct (of 40), single rater | {get("c", "table3", "diffusion_m1_correct")} |

## Table 4: Retrieval
| Hit@1 | Hit@5 | Hit@10 | Recall@1 | Recall@5 | Recall@10 | MRR@10 |
|---|---|---|---|---|---|---|
| {" | ".join(t4)} |

## Table 5: Generation (100 questions)
| Item | Value |
|---|---|
| ROUGE-L | {get("d", "table5", "rouge_l", "{:.4f}")} |
| Citation precision | {get("d", "table5", "citation_precision", "{:.4f}")} |
| "I don't know" rate | {get("d", "table5", "idk_rate", "{:.2%}")} |
| Human: supported (of 20), single rater | {get("d", "table5", "human_m1_supported")} |
| Human: correct (of 20), single rater | {get("d", "table5", "human_m1_correct")} |
"""
(here / "tables.md").write_text(text)
