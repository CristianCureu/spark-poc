from pathlib import Path
from pyspark.sql import SparkSession, functions as F

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SILVER_IN = str(PROJECT_ROOT / "data/silver/documents_clean")
SILVER_CHUNKS_OUT = str(PROJECT_ROOT / "data/silver/chunks")

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
STEP = CHUNK_SIZE - CHUNK_OVERLAP


def main():
    spark = (
        SparkSession.builder
        .master("local[*]")
        .appName("silver-chunk-pubmed")
        .getOrCreate()
    )

    df = spark.read.parquet(SILVER_IN)

    # length in characters
    df = df.withColumn("body_len", F.length("body_text"))

    # number of chunks needed (at least 1 if body_text not empty)
    df = df.withColumn(
        "num_chunks",
        F.when(F.col("body_len") <= 0, F.lit(0)).otherwise(
            F.floor((F.col("body_len") + STEP - 1) / STEP).cast("int")
        )
    )

    # explode chunk indices: 0..num_chunks-1
    exploded = df.withColumn("chunk_index", F.explode(F.sequence(F.lit(0), F.col("num_chunks") - 1)))

    # start position is 1-based for Spark substring
    exploded = exploded.withColumn("start_pos", (F.col("chunk_index") * F.lit(STEP) + F.lit(1)).cast("int"))

    # chunk text
    exploded = exploded.withColumn(
        "chunk_text",
        F.substring(F.col("body_text"), F.col("start_pos"), F.lit(CHUNK_SIZE))
    )

    # drop empties (safety)
    chunks = (
        exploded
        .where(F.length(F.col("chunk_text")) > 0)
        .withColumn(
            "chunk_id",
            F.sha2(
                F.concat_ws("||", F.col("doc_id"), F.col("chunk_index").cast("string"), F.col("chunk_text")),
                256
            )
        )
        .select(
            "chunk_id",
            "doc_id",
            "pubmed_id",
            "split",
            "source_file",
            "ingested_at",
            "chunk_index",
            "chunk_text",
        )
    )

    chunks.write.mode("overwrite").parquet(SILVER_CHUNKS_OUT)

    print("Wrote:", SILVER_CHUNKS_OUT)
    print("Chunks:", chunks.count())
    chunks.groupBy("split").agg(
        F.count("*").alias("chunks"),
        F.avg(F.length("chunk_text")).alias("avg_chunk_len"),
    ).show(truncate=False)

    chunks.select("doc_id", "chunk_index", "chunk_text").show(3, truncate=120)

    spark.stop()


if __name__ == "__main__":
    main()
