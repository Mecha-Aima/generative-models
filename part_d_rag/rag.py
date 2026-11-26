import torch
import torch.nn.functional as F

IDK = "I don't know based on the provided passages."


def chunk_corpus(corpus):
    chunks, doc_ids = [], []
    for doc_id, text in corpus.items():
        words = text.split()
        for start in range(0, max(len(words) - 30, 1), 120):    # step 120 = 150-word chunks sharing 30 words
            chunks.append(" ".join(words[start:start + 150]))
            doc_ids.append(doc_id)
    return chunks, doc_ids


@torch.no_grad()
def embed(texts, tok, model, batch_size=256):
    out = []
    for i in range(0, len(texts), batch_size):
        batch = tok(texts[i:i + batch_size], padding=True, truncation=True, max_length=256,
                    return_tensors="pt").to(model.device)
        h = model(**batch).last_hidden_state.float()            # (B, L, 384)
        mask = batch["attention_mask"].unsqueeze(-1)            # (B, L, 1) 1 = real token
        pooled = (h * mask).sum(1) / mask.sum(1)                # (B, 384)
        out.append(F.normalize(pooled, dim=1))
    return torch.cat(out)


def search(q_emb, index, chunk_doc, n_docs, k):
    scores = q_emb @ index.T                                    # (Q, n_chunks) cosine similarity
    doc_scores = torch.full((len(q_emb), n_docs), -2.0, device=scores.device)
    doc_scores = doc_scores.scatter_reduce(1, chunk_doc.expand(len(q_emb), -1), scores, "amax")   # (Q, n_docs) best chunk per abstract
    return doc_scores.topk(k, dim=1).indices                    # (Q, k) abstract positions


def hit_recall(ranked, relevant, k):
    found = [len(set(r[:k]) & rel) for r, rel in zip(ranked, relevant)]
    hit = sum(f >= 1 for f in found) / len(found)
    recall = sum(f / min(k, len(rel)) for f, rel in zip(found, relevant)) / len(found)
    return hit, recall


def mrr10(ranked, relevant):
    total = 0
    for r, rel in zip(ranked, relevant):
        for rank, doc in enumerate(r[:10], 1):
            if doc in rel:
                total += 1 / rank
                break
    return total / len(ranked)


def build_messages(question, passages):
    context = "\n\n".join(f"[{i}] {p}" for i, p in enumerate(passages, 1))
    system = ("Answer the question using only the numbered passages, in one or two complete sentences. "
              "Cite the passage numbers you use in square brackets, like [1]. "
              f"If the passages do not contain the answer, reply exactly: {IDK}")
    return [{"role": "system", "content": system},
            {"role": "user", "content": f"Passages:\n\n{context}\n\nQuestion: {question}"}]


@torch.no_grad()
def generate(question, passages, tok, lm):
    text = tok.apply_chat_template(build_messages(question, passages), tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt").to(lm.device)
    out = lm.generate(**inputs, max_new_tokens=256, do_sample=False, temperature=None, top_p=None,
                      top_k=None, repetition_penalty=1.0)       # Qwen's default config would add a 1.1 repetition penalty
    return tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
