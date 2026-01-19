from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import faiss

PROJECT_ROOT = Path(__file__).resolve().parents[2]

EMB_DIR = PROJECT_ROOT / "data/embeddings/pubmed"
SHARDS_DIR = EMB_DIR / "shards"
MANIFEST = EMB_DIR / "manifest.parquet"

FAISS_DIR = PROJECT_ROOT / "data/faiss"
INDEX_PATH = FAISS_DIR / "pubmed.index"
IDS_PATH = FAISS_DIR / "pubmed_ids.npy"
IDMAP_PATH = FAISS_DIR / "pubmed_id_map.parquet"


def chunk_id_to_int64(hex_id: str) -> np.int64:
    # force into signed int64 range
    return np.int64(int(hex_id[:16], 16) & 0x7FFFFFFFFFFFFFFF)



def main():
    FAISS_DIR.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_parquet(MANIFEST)

    index = None
    all_ids = []
    id_map_rows = []

    total = 0
    dim = None

    for _, row in manifest.iterrows():
        shard = int(row["shard"])
        emb_file = SHARDS_DIR / row["embeddings_file"]
        meta_file = SHARDS_DIR / row["metadata_file"]

        emb = np.load(emb_file)
        if emb.shape[0] == 0:
            print(f"[shard {shard:05d}] empty, skipping")
            continue

        if dim is None:
            dim = emb.shape[1]
            # Cosine similarity via dot product because embeddings were normalized
            base = faiss.IndexFlatIP(dim)
            index = faiss.IndexIDMap2(base)

        meta = pd.read_parquet(meta_file)

        # build int64 ids aligned with embeddings rows
        ids = meta["chunk_id"].astype(str).map(chunk_id_to_int64).to_numpy(dtype=np.int64)

        # add to index
        index.add_with_ids(emb, ids)

        # store mappings for lookup later
        all_ids.append(ids)
        id_map_rows.append(meta.assign(faiss_id=ids)[["faiss_id", "chunk_id", "source"]])

        total += emb.shape[0]
        print(f"[shard {shard:05d}] added rows={emb.shape[0]} total={total}")

    if index is None:
        raise RuntimeError("No embeddings were added. Check manifest/shards.")

    # Persist index + id mapping
    faiss.write_index(index, str(INDEX_PATH))

    ids_concat = np.concatenate(all_ids, axis=0)
    np.save(IDS_PATH, ids_concat)

    id_map = pd.concat(id_map_rows, ignore_index=True)
    id_map.to_parquet(IDMAP_PATH, index=False)

    print("Saved FAISS index:", INDEX_PATH)
    print("Saved ids:", IDS_PATH, "count=", len(ids_concat))
    print("Saved id map:", IDMAP_PATH, "rows=", len(id_map))


if __name__ == "__main__":
    main()
