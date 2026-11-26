import os
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, StringType, LongType, TimestampType, DoubleType
from sqlalchemy import create_engine

# ================= KONFIGURASI =================
HDFS_HOST = "hdfs://localhost:9000"
SILVER_PATH = f"{HDFS_HOST}/data/mandiri_sentiment_v2/silver_unified.parquet"
GOLD_PATH   = f"{HDFS_HOST}/data/mandiri_sentiment_v2/gold_sentiment.parquet"

# Konfigurasi PostgreSQL (sesuaikan password user postgres lokalmu)
DB_USER = "postgres"
DB_PASS = "postgres"
DB_HOST = "localhost"
DB_PORT = "5432"
DB_NAME = "mandiri_sentiment_v2"
PG_URI  = f"postgresql://{DB_USER}:{DB_PASS}@{DB_HOST}:{DB_PORT}/{DB_NAME}"

MODEL_NAME = "mdhugol/indonesia-bert-sentiment-classification"
LABEL_MAP = {"LABEL_0": "Positif", "LABEL_1": "Netral", "LABEL_2": "Negatif"}
# ===============================================

spark = SparkSession.builder \
    .appName("MandiriSentimentV2_IndoBERT") \
    .config("spark.driver.memory", "4g") \
    .config("spark.executor.memory", "4g") \
    .getOrCreate()

df_silver = spark.read.parquet(SILVER_PATH)
total_rows = df_silver.count()
print(f"Membaca {total_rows} baris dari Silver Layer...")

# Partisi ulang agar beban inferensi terbagi merata dan hemat RAM
num_partitions = 8 if not torch.cuda.is_available() else 4
df_repartitioned = df_silver.repartition(num_partitions)

# Skema output setelah ditambah kolom sentiment & confidence
gold_schema = StructType(df_silver.schema.fields + [
    StructField("sentiment", StringType(), False),
    StructField("confidence", DoubleType(), False)
])

def predict_partition(iterator):
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
    model.to(device)
    model.eval()

    batch_size = 64 if torch.cuda.is_available() else 16
    buffer = []

    def run_batch(rows):
        texts = [r["text_clean"] for r in rows]
        inputs = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt"
        ).to(device)

        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
            confidences, preds = torch.max(probs, dim=-1)

        results = []
        for row, pred_idx, conf in zip(rows, preds.cpu().tolist(), confidences.cpu().tolist()):
            raw_label = model.config.id2label[pred_idx]
            sentiment_label = LABEL_MAP.get(raw_label, raw_label)
            row_dict = row.asDict()
            row_dict["sentiment"] = sentiment_label
            row_dict["confidence"] = round(float(conf), 4)
            results.append(tuple(row_dict[f.name] for f in gold_schema.fields))
        return results

    for row in iterator:
        buffer.append(row)
        if len(buffer) >= batch_size:
            for res in run_batch(buffer):
                yield res
            buffer = []

    if buffer:
        for res in run_batch(buffer):
            yield res

# Jalankan inferensi IndoBERT secara terdistribusi
rdd_gold = df_repartitioned.rdd.mapPartitions(predict_partition)
df_gold = spark.createDataFrame(rdd_gold, schema=gold_schema)

# 1. Simpan ke HDFS Gold Layer (Parquet)
print("Menyimpan hasil prediksi ke HDFS Gold Layer...")
df_gold.write.mode("overwrite").parquet(GOLD_PATH)

# 2. Tampilkan ringkasan distribusi sentimen
df_gold_cached = spark.read.parquet(GOLD_PATH)
print("=== DISTRIBUSI SENTIMEN KESELURUHAN ===")
df_gold_cached.groupBy("sentiment").count().orderBy(F.desc("count")).show()

print("=== DISTRIBUSI SENTIMEN PER PLATFORM ===")
df_gold_cached.groupBy("platform", "sentiment").count().orderBy("platform", F.desc("count")).show()

# 3. Load ke PostgreSQL untuk konsumsi Streamlit Dashboard
print("Memasukkan data ke PostgreSQL...")
pdf_gold = df_gold_cached.toPandas()
engine = create_engine(PG_URI)
pdf_gold.to_sql("sentiment_analysis", engine, if_exists="replace", index=False, chunksize=5000)
print(f"SELESAI! {len(pdf_gold)} baris berhasil dimuat ke PostgreSQL tabel 'sentiment_analysis'.")

spark.stop()
