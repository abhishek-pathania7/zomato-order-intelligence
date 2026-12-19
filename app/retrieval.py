"""Retrieval over the help-centre corpus: dense, BM25, hybrid (RRF) and cross-encoder re-ranking."""
import json
import math
import re
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parent.parent
DOCS = json.load(open(ROOT / "data" / "help_center.json", encoding="utf-8"))
IDS = [d["doc_id"] for d in DOCS]
TEXTS = [d["text"] for d in DOCS]
INDEXED = [f"{d['doc_id']}: {d['text']}" for d in DOCS]   # what every retriever indexes
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CROSS_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CHROMA_PATH = str(ROOT / "chroma_store")
STATE = {}


def get_encoder():
    """Sentence-embedding model with normalised vectors; TF-IDF stand-in if it cannot be downloaded."""
    if "enc" in STATE:
        return STATE["enc"]
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(EMBED_MODEL)
        enc = dict(kind=f"{EMBED_MODEL} (normalised)", dim=int(model.get_sentence_embedding_dimension()),
                   encode=lambda t: model.encode(t, normalize_embeddings=True))
    except Exception:
        vec = TfidfVectorizer(token_pattern=r"[a-z0-9]+").fit(INDEXED)
        enc = dict(kind="TF-IDF vectors with cosine similarity (stand-in: embedding model unavailable)",
                   dim=len(vec.vocabulary_), encode=lambda t: vec.transform(t).toarray())
    STATE["enc"] = enc
    return enc


def doc_vectors():
    if "vecs" not in STATE:
        STATE["vecs"] = np.asarray(get_encoder()["encode"](INDEXED), dtype=float)
    return STATE["vecs"]


def embed_query(q):
    return np.asarray(get_encoder()["encode"]([q]), dtype=float)[0]


def dense_scores(q):
    return doc_vectors() @ embed_query(q)


def dense_rank(q, k=10):
    s = dense_scores(q)
    order = np.lexsort((np.arange(len(s)), -s))
    return [IDS[i] for i in order[:k]]


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())   # ZPOL-GC-04 becomes zpol, gc, 04


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.tokens = [tokenize(d) for d in docs]
        self.k1, self.b = k1, b
        self.avgdl = np.mean([len(t) for t in self.tokens])
        n = len(docs)
        df = {}
        for toks in self.tokens:
            for w in set(toks):
                df[w] = df.get(w, 0) + 1
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}

    def scores(self, q):
        out = []
        for toks in self.tokens:
            s = 0.0
            for w in set(tokenize(q)):
                tf = toks.count(w)
                if tf:
                    s += self.idf[w] * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * len(toks) / self.avgdl))
            out.append(s)
        return np.array(out)


def bm25_rank(q, k=10):
    if "bm25" not in STATE:
        STATE["bm25"] = BM25(INDEXED)
    s = STATE["bm25"].scores(q)
    order = np.lexsort((np.arange(len(s)), -s))
    return [IDS[i] for i in order[:k] if s[i] > 0]   # only documents with a positive score


def hybrid_rank(q, k=10, k_rrf=60):
    score = {}
    for ranking in (dense_rank(q, 10), bm25_rank(q, 10)):
        for rank, doc in enumerate(ranking, start=1):
            score[doc] = score.get(doc, 0) + 1 / (k_rrf + rank)
    return sorted(score, key=lambda d: (-score[d], IDS.index(d)))[:k]


def rerank_rank(q, k=10):
    cands = hybrid_rank(q, 10)
    if "cross" not in STATE:
        try:
            from sentence_transformers import CrossEncoder
            STATE["cross"] = CrossEncoder(CROSS_MODEL)
            STATE["cross_kind"] = f"cross-encoder {CROSS_MODEL}"
        except Exception:
            STATE["cross"] = None
            STATE["cross_kind"] = "identical to hybrid (cross-encoder unavailable)"
    if STATE["cross"] is None:
        return cands[:k]
    pairs = [(q, INDEXED[IDS.index(c)]) for c in cands]
    s = STATE["cross"].predict(pairs)
    return [cands[i] for i in np.argsort(-np.asarray(s), kind="stable")][:k]


METHODS = {"dense": dense_rank, "bm25": bm25_rank, "hybrid": hybrid_rank, "rerank": rerank_rank}


def retrieve(q, method="hybrid", k=3):
    return METHODS[method](q, 10)[:k]


def split_text(text, size=300, seps=("\n\n", "\n", " ", "")):
    """Small recursive character splitter."""
    if len(text) <= size:
        return [text]
    sep = next((s for s in seps if s == "" or s in text), "")
    if sep == "":
        return [text[i:i + size] for i in range(0, len(text), size)]
    chunks, cur = [], ""
    for part in text.split(sep):
        if len(cur) + len(part) + len(sep) <= size:
            cur = part if not cur else cur + sep + part
        else:
            if cur:
                chunks.append(cur)
            cur = part
    if cur:
        chunks.append(cur)
    rest = seps[seps.index(sep) + 1:]
    return [c for ch in chunks for c in (split_text(ch, size, rest) if len(ch) > size else [ch])]


def build_index():
    """(Re)build the persisted ChromaDB collection with cosine distance."""
    import chromadb
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    try:
        client.delete_collection("help_center")
    except Exception:
        pass
    try:
        col = client.create_collection("help_center", configuration={"hnsw": {"space": "cosine"}})
    except Exception:
        col = client.create_collection("help_center", metadata={"hnsw:space": "cosine"})
    col.add(ids=IDS, embeddings=doc_vectors().tolist(), documents=INDEXED,
            metadatas=[{"category": i.split("-")[1]} for i in IDS])
    return col


def get_collection():
    import chromadb
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    try:
        return client.get_collection("help_center")
    except Exception:
        return build_index()


def top_similarity(q):
    """Top cosine similarity (1 - distance) from the cosine Chroma collection."""
    v = embed_query(q)
    if not np.linalg.norm(v):
        return 0.0
    try:
        res = get_collection().query(query_embeddings=[v.tolist()], n_results=1)
        return float(1 - res["distances"][0][0])
    except Exception:
        return float(dense_scores(q).max())
