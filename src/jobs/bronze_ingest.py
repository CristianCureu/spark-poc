from pathlib import Path

from pyspark.sql import SparkSession, functions as F
from pyspark.sql.window import Window

RAW_BASE = Path("data/raw/pubmed_200k/PubMed_200k_RCT")
BRONZE_OUT = "data/bronze/documents"


def split_to_path(split: str) -> str:
    # common case: split.txt at dataset root
    p = RAW_BASE / f"{split}.txt"
    if p.exists():
        return str(p.resolve())

    # PubMed_200k_RCT special case: train/train.txt
    p = RAW_BASE / split / f"{split}.txt"
    if p.exists():
        return str(p.resolve())

    raise FileNotFoundError(f"Missing input for split={split} under {RAW_BASE}")


def read_split(spark: SparkSession, split: str):
    path = split_to_path(split)
    return (
        spark.read.text(path)
        .withColumn("split", F.lit(split))
        .withColumn("source_file", F.lit(path))
        .withColumnRenamed("value", "line")
    )


def main():
    spark = (
        SparkSession.builder
        .master("local[*]")
        .appName("bronze-ingest-pubmed")
        .getOrCreate()
    )

    lines = (
        read_split(spark, "train")
        .unionByName(read_split(spark, "dev"))
        .unionByName(read_split(spark, "test"))
    )

    # PubMed RCT txt format: documents are separated by blank lines.
    is_blank = (F.trim(F.col("line")) == "")
    w = (
        Window
        .partitionBy("split", "source_file")
        .orderBy(F.monotonically_increasing_id())
        .rowsBetween(Window.unboundedPreceding, Window.currentRow)
    )

    docs = (
        lines
        .withColumn("is_blank", is_blank.cast("int"))
        .withColumn("doc_group", F.sum("is_blank").over(w))
        .filter(~is_blank)
        .groupBy("split", "source_file", "doc_group")
        .agg(F.concat_ws("\n", F.collect_list("line")).alias("raw_text"))
        .drop("doc_group")
        .withColumn(
            "doc_id",
            F.sha2(F.concat_ws("||", F.col("split"), F.col("source_file"), F.col("raw_text")), 256)
        )
        .withColumn("ingested_at", F.current_timestamp())
        .select("doc_id", "split", "source_file", "ingested_at", "raw_text")
    )

    (
        docs.write
        .mode("overwrite")   # local dev; later we’ll do incremental append
        .parquet(BRONZE_OUT)
    )

    print(f"Wrote Bronze documents to: {BRONZE_OUT}")
    print(f"Count: {docs.count()}")

    spark.stop()


if __name__ == "__main__":
    main()
