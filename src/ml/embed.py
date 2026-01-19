from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow as pa

from sentence_transformers import SentenceTransformer


PROJECT_ROOT = Path(__file__).resolve().parents[2]

GOLD_PATH = PROJECT_ROOT / "data/gold/knowledge"
OUT_DIR = PROJECT_ROOT / "data/embeddings/pubmed"
SHARDS_DIR = OUT_DIR / "shards"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Tune these if needed
ROW_BATCH = 10_000          # how many rows we read per shard from Parquet
EMBED_BATCH = 128           # model batch size
MAX_SHARDS: Optional[int] = None # set to an int for a quick test run (e.g., 3)

def ensure_dirs():
    SHARDS_DIR.mkdir(parents=True, exist_ok=True)


def load_gold_dataset() -> ds.Dataset:
    # Gold is a Parquet dataset directory (Spark output)
    return ds.dataset(str(GOLD_PATH), format="parquet")


def main():
    ensure_dirs()

    dataset = load_gold_dataset()

    # Read only what we need
    columns = ["chunk_id", "source", "text"]
    scanner = dataset.scanner(columns=columns)

    model = SentenceTransformer(MODEL_NAME)

    shard_idx = 0
    total_rows = 0

    for batch in scanner.to_batches():
        if MAX_SHARDS is not None and shard_idx >= MAX_SHARDS:
            break

        batch_table = pa.Table.from_batches([batch])
        table = batch_table.combine_chunks()

        df = table.to_pandas()  # manageable size due to ROW_BATCH

        texts = df["text"].astype(str).tolist()

        # Compute embeddings
        emb = model.encode(
            texts,
            batch_size=EMBED_BATCH,
            show_progress_bar=True,
            normalize_embeddings=True,   # makes dot product ~= cosine similarity
        ).astype(np.float32)

        # Persist shard embeddings
        emb_path = SHARDS_DIR / f"embeddings_{shard_idx:05d}.npy"
        np.save(emb_path, emb)

        # Persist shard metadata (keep aligned row order with embeddings)
        meta = df[["chunk_id", "source"]].copy()
        meta_path = SHARDS_DIR / f"metadata_{shard_idx:05d}.parquet"
        meta.to_parquet(meta_path, index=False)

        rows = len(df)
        total_rows += rows
        print(f"[shard {shard_idx:05d}] rows={rows} saved: {emb_path.name}, {meta_path.name}")

        shard_idx += 1

    # Write a tiny manifest so later steps know what exists
    manifest = pd.DataFrame(
        {
            "shard": list(range(shard_idx)),
            "embeddings_file": [f"embeddings_{i:05d}.npy" for i in range(shard_idx)],
            "metadata_file": [f"metadata_{i:05d}.parquet" for i in range(shard_idx)],
        }
    )
    manifest_path = OUT_DIR / "manifest.parquet"
    manifest.to_parquet(manifest_path, index=False)

    print(f"Done. shards={shard_idx}, rows={total_rows}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
