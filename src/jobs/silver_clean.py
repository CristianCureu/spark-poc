from pathlib import Path
from pyspark.sql import SparkSession, functions as F

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BRONZE_IN = str(PROJECT_ROOT / "data/bronze/documents")
SILVER_OUT = str(PROJECT_ROOT / "data/silver/documents_clean")


def main():
    spark = (
        SparkSession.builder
        .master("local[*]")
        .appName("silver-clean-pubmed")
        .getOrCreate()
    )

    df = spark.read.parquet(BRONZE_IN)

    # Extract PubMed id from the first line: ###24491034
    pubmed_id = F.regexp_extract(F.col("raw_text"), r"^###(\d+)", 1)

    # Remove first line (###id), keep the rest as body
    body = F.regexp_replace(F.col("raw_text"), r"^###\d+\s*\n?", "")
    body = F.trim(body)

    # Light normalization
    body = F.regexp_replace(body, r"\t+", " ")

    silver = (
        df.select("doc_id", "split", "source_file", "ingested_at", "raw_text")
        .withColumn("pubmed_id", F.when(pubmed_id != "", pubmed_id).otherwise(F.lit(None)))
        .withColumn("body_text", body)
        .drop("raw_text")
        .na.drop(subset=["body_text"])
    )

    silver.write.mode("overwrite").parquet(SILVER_OUT)

    print("Wrote:", SILVER_OUT)
    print("Rows:", silver.count())
    silver.select("pubmed_id", "split", "body_text").show(3, truncate=120)

    spark.stop()


if __name__ == "__main__":
    main()
