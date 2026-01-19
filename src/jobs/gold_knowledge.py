from pathlib import Path
from pyspark.sql import SparkSession, functions as F

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SILVER_CHUNKS_IN = str(PROJECT_ROOT / "data/silver/chunks")
GOLD_OUT = str(PROJECT_ROOT / "data/gold/knowledge")


def main():
    spark = (
        SparkSession.builder
        .master("local[*]")
        .appName("gold-knowledge-pubmed")
        .getOrCreate()
    )

    chunks = spark.read.parquet(SILVER_CHUNKS_IN)

    gold = (
        chunks
        # curate: enforce non-empty text
        .where(F.length(F.col("chunk_text")) >= 50)
        # curate: keep only what retrieval needs
        .select(
            F.col("chunk_id"),
            F.col("chunk_text").alias("text"),
            F.col("doc_id"),
            F.col("pubmed_id"),
            F.col("split"),
            F.col("chunk_index"),
            F.col("source_file"),
        )
        # optional: one field you can show in answers
        .withColumn(
            "source",
            F.concat_ws(" | ",
                        F.concat(F.lit("pubmed:"), F.col("pubmed_id")),
                        F.concat(F.lit("split:"), F.col("split")),
                        F.concat(F.lit("chunk:"), F.col("chunk_index").cast("string")))
        )
    )

    gold.write.mode("overwrite").parquet(GOLD_OUT)

    print("Wrote:", GOLD_OUT)
    print("Rows:", gold.count())
    gold.select("chunk_id", "source", "text").show(3, truncate=120)

    spark.stop()


if __name__ == "__main__":
    main()
