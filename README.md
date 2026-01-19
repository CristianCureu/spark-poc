# Spark PubMed RCT Retrieval

This project builds a small retrieval pipeline over the PubMed 200k RCT dataset: ingest -> clean -> chunk -> curate -> embed -> FAISS index -> query.

## Requirements

- Docker (recommended)
- Or local: Python 3.10+, Java 17 (for PySpark)

## Dataset

This code expects the Kaggle dataset to be unzipped into:

```
data/raw/pubmed_200k/PubMed_200k_RCT
```

The folder should contain `train.txt`, `dev.txt`, and `test.txt` (either at root or in `train/`, `dev/`, `test/`).

Kaggle download example:

```bash
mkdir -p data/raw/pubmed_200k
kaggle datasets download -d rajasreeram/pubmed-200k-rct -p data/raw/pubmed_200k
unzip data/raw/pubmed_200k/pubmed-200k-rct.zip -d data/raw/pubmed_200k
```

## Run with Docker (Makefile)

On Windows, `make` is not installed by default. You can either install it (e.g. via Chocolatey) or run the Docker commands directly (see below).

Build the image:

```bash
make build
```

Run the full pipeline (ingest -> clean -> chunk -> curate -> embed -> index):

```bash
make pipeline
```

Query after the pipeline has finished:

```bash
make query
```

To run a single step:

```bash
make bronze
make silver-clean
make silver-chunk
make gold
make embed
make index
```

Notes:
- The dataset stays on your machine and is mounted into the container at `/app/data`.
- Model downloads are cached under `./.cache` between runs.

## Run with Docker (no Make)

Build the image:

```bash
docker build -t spark-poc .
```

Run the full pipeline:

```bash
docker run --rm -v "$PWD/data:/app/data" -v "$PWD/.cache:/root/.cache" spark-poc python src/jobs/bronze_ingest.py
docker run --rm -v "$PWD/data:/app/data" -v "$PWD/.cache:/root/.cache" spark-poc python src/jobs/silver_clean.py
docker run --rm -v "$PWD/data:/app/data" -v "$PWD/.cache:/root/.cache" spark-poc python src/jobs/silver_chunk.py
docker run --rm -v "$PWD/data:/app/data" -v "$PWD/.cache:/root/.cache" spark-poc python src/jobs/gold_knowledge.py
docker run --rm -v "$PWD/data:/app/data" -v "$PWD/.cache:/root/.cache" spark-poc python src/ml/embed.py
docker run --rm -v "$PWD/data:/app/data" -v "$PWD/.cache:/root/.cache" spark-poc python src/ml/faiss_index.py
```

Query:

```bash
docker run --rm -v "$PWD/data:/app/data" -v "$PWD/.cache:/root/.cache" spark-poc python src/ml/query.py
```

## Run locally (optional)

```bash
pip install -r requirements.txt

python src/jobs/bronze_ingest.py
python src/jobs/silver_clean.py
python src/jobs/silver_chunk.py
python src/jobs/gold_knowledge.py
python src/ml/embed.py
python src/ml/faiss_index.py
python src/ml/query.py
```

Note: `sentence-transformers` will download the model the first time you run `embed.py` or `query.py`.

## Outputs

Artifacts are written under `data/`:

- `data/bronze`, `data/silver`, `data/gold`
- `data/embeddings/pubmed`
- `data/faiss`

## Project structure

Example layout after running the pipeline:

```
.
├── Dockerfile
├── Makefile
├── README.md
├── requirements.txt
├── data
│   ├── raw
│   │   └── pubmed_200k
│   │       └── PubMed_200k_RCT
│   │           ├── train.txt
│   │           ├── dev.txt
│   │           └── test.txt
│   ├── bronze
│   ├── silver
│   ├── gold
│   ├── embeddings
│   │   └── pubmed
│   └── faiss
└── src
    ├── jobs
    │   ├── bronze_ingest.py
    │   ├── silver_clean.py
    │   ├── silver_chunk.py
    │   └── gold_knowledge.py
    └── ml
        ├── embed.py
        ├── faiss_index.py
        └── query.py
```
