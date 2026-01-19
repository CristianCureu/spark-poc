from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INDEX_PATH = PROJECT_ROOT / "data/faiss/pubmed.index"
IDMAP_PATH = PROJECT_ROOT / "data/faiss/pubmed_id_map.parquet"
GOLD_PATH = PROJECT_ROOT / "data/gold/knowledge"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def main():
    # 1) load artifacts
    index = faiss.read_index(str(INDEX_PATH))
    id_map = pd.read_parquet(IDMAP_PATH)  # columns: faiss_id, chunk_id, source

    # Load gold minimal table for text lookup
    gold = pd.read_parquet(str(GOLD_PATH), columns=["chunk_id", "text"])

    # Make lookup fast
    gold = gold.set_index("chunk_id")

    model = SentenceTransformer(MODEL_NAME)

    # 2) query
    query = "In randomized clinical trials, what evidence supports the efficacy and safety of metformin in the treatment of type 2 diabetes?"
    q_emb = model.encode([query], normalize_embeddings=True).astype(np.float32)

    # 3) search
    k = 5
    scores, ids = index.search(q_emb, k)   # ids are int64 faiss ids
    ids = ids[0]
    scores = scores[0]

    # 4) map ids -> chunk_id/source
    hits = id_map[id_map["faiss_id"].isin(ids)].copy()

    # preserve FAISS order
    order = {int(fid): i for i, fid in enumerate(ids.tolist())}
    hits["rank"] = hits["faiss_id"].map(order)
    hits = hits.sort_values("rank")

    print("\nQUERY:", query)
    print("\nTOP HITS:\n")

    for _, r in hits.iterrows():
        chunk_id = r["chunk_id"]
        source = r["source"]
        score = float(scores[order[int(r["faiss_id"])]])

        text = gold.loc[chunk_id, "text"]
        print(f"score={score:.4f} | {source} | chunk_id={chunk_id}")
        print(text[:500].replace("\n", " ") + "...")
        print("-" * 80)


if __name__ == "__main__":
    main()
