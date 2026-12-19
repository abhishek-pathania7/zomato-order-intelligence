"""Rebuild the persisted ChromaDB collection:  python scripts/partD_build_index.py"""
import numpy as np

from app import retrieval as R

col = R.build_index()
print("Collection count:", col.count(), "| encoder:", R.get_encoder()["kind"])
q = "refund for a cancelled order"
res = col.query(query_embeddings=[R.embed_query(q).tolist()], n_results=2, where={"category": "RF"})
for doc, dist in zip(res["documents"][0], res["distances"][0]):
    print(f"  similarity {1 - dist:.3f}: {doc}")
