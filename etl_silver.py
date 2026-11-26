from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import LongType

spark = SparkSession.builder \
    .appName("MandiriSentimentV2_BronzeToSilver") \
    .config("spark.sql.legacy.timeParserPolicy", "LEGACY") \
    .config("spark.driver.extraJavaOptions", "-Duser.language=en -Duser.region=US") \
    .config("spark.executor.extraJavaOptions", "-Duser.language=en -Duser.region=US") \
    .getOrCreate()

HDFS_HOST = "hdfs://localhost:9000"
BRONZE_PATH = f"{HDFS_HOST}/data/mandiri_sentiment_v2/bronze/"
SILVER_PATH = f"{HDFS_HOST}/data/mandiri_sentiment_v2/silver_unified.parquet"

read_opts = {"header": "true", "multiLine": "true", "escape": '"', "quote": '"'}

# 1. Baca ke-12 file berdasarkan 5 kelompok skema
yt1_files = [
    f"{BRONZE_PATH}komentar_youtube_1_20057.csv",
    f"{BRONZE_PATH}komentar_youtube_2_16562.csv",
    f"{BRONZE_PATH}komentar_youtube_3_5814.csv"
]
tt_files = [
    f"{BRONZE_PATH}rawtiktok_comments.csv",
    f"{BRONZE_PATH}rawtiktok_comments2.csv"
]
th_files = [
    f"{BRONZE_PATH}threads_raw.csv",
    f"{BRONZE_PATH}threads_raw2.csv",
    f"{BRONZE_PATH}threads_raw3.csv",
    f"{BRONZE_PATH}threads_raw4.csv",
    f"{BRONZE_PATH}threads_raw5.csv"
]

df_yt1 = spark.read.options(**read_opts).csv(yt1_files)
df_yt2 = spark.read.options(**read_opts).csv(f"{BRONZE_PATH}youtube_raw.csv")
df_tt  = spark.read.options(**read_opts).csv(tt_files)
df_th  = spark.read.options(**read_opts).csv(th_files)
df_x   = spark.read.options(**read_opts).csv(f"{BRONZE_PATH}x_raw_20261024.csv")

# 2. Harmonisasi ke Unified Schema
yt1_clean = df_yt1.select(
    F.lit("YouTube").alias("platform"),
    F.col("comment_id").alias("source_id"),
    F.col("author").alias("author"),
    F.col("text").alias("text"),
    F.col("like_count").cast(LongType()).alias("likes"),
    F.col("reply_count").cast(LongType()).alias("replies"),
    F.lit(0).cast(LongType()).alias("reposts"),
    F.to_timestamp("published_at").alias("created_at")
)

yt2_clean = df_yt2.select(
    F.lit("YouTube").alias("platform"),
    F.concat_ws("_", F.col("video_id"), F.monotonically_increasing_id()).alias("source_id"),
    F.lit("unknown_yt").alias("author"),
    F.col("text").alias("text"),
    F.col("likes").cast(LongType()).alias("likes"),
    F.col("reply_count").cast(LongType()).alias("replies"),
    F.lit(0).cast(LongType()).alias("reposts"),
    F.to_timestamp("timestamp").alias("created_at")
)

tt_clean = df_tt.filter(F.lower(F.col("deleted")) != "true").select(
    F.lit("TikTok").alias("platform"),
    F.col("comment_id").alias("source_id"),
    F.col("username").alias("author"),
    F.col("text").alias("text"),
    F.col("likes").cast(LongType()).alias("likes"),
    F.col("replies").cast(LongType()).alias("replies"),
    F.lit(0).cast(LongType()).alias("reposts"),
    F.to_timestamp("published_at").alias("created_at")
)

th_clean = df_th.select(
    F.lit("Threads").alias("platform"),
    F.col("postId").alias("source_id"),
    F.col("authorUsername").alias("author"),
    F.col("text").alias("text"),
    F.col("likeCount").cast(LongType()).alias("likes"),
    F.col("replyCount").cast(LongType()).alias("replies"),
    F.col("repostCount").cast(LongType()).alias("reposts"),
    F.to_timestamp("createdAt").alias("created_at")
)

# Pada yt1_clean:
F.try_to_timestamp("published_at").alias("created_at")

# Pada yt2_clean:
F.try_to_timestamp("timestamp").alias("created_at")

# Pada tt_clean:
F.try_to_timestamp("published_at").alias("created_at")

# Pada th_clean:
F.try_to_timestamp("createdAt").alias("created_at")

# Pada x_clean (Format spesifik X/Twitter: 'Thu Aug 27 02:10:13 +0000 2026'):
x_clean = df_x.select(
    F.lit("X").alias("platform"),
    F.col("id").alias("source_id"),
    F.col("username").alias("author"),
    F.col("text").alias("text"),
    F.col("favorite_count").cast(LongType()).alias("likes"),
    F.col("reply_count").cast(LongType()).alias("replies"),
    F.col("retweet_count").cast(LongType()).alias("reposts"),
    F.try_to_timestamp("created_at", F.lit("EEE MMM dd HH:mm:ss Z yyyy")).alias("created_at")
)

# 3. Union seluruh platform
df_union = yt1_clean.unionByName(yt2_clean) \
                    .unionByName(tt_clean) \
                    .unionByName(th_clean) \
                    .unionByName(x_clean)

print(f"Total baris mentah gabungan: {df_union.count()}")

# 4. Cleaning, Deduplikasi & Filtering
df_clean = df_union \
    .filter(F.col("text").isNotNull()) \
    .withColumn("text_clean", F.regexp_replace(F.col("text"), r"http\S+|www\.\S+", "")) \
    .withColumn("text_clean", F.regexp_replace(F.col("text_clean"), r"\s+", " ")) \
    .withColumn("text_clean", F.trim(F.col("text_clean"))) \
    .filter(F.length(F.col("text_clean")) >= 10) \
    .dropDuplicates(["platform", "author", "text_clean"])

spam_keywords = r"(?i)(free ongkir|ready stock|order via|wa 08|open po|direct transfer|jual rumah|ajb|bphtb|open order|slot gacor|judi)"
df_no_spam = df_clean.filter(~F.col("text_clean").rlike(spam_keywords))

context_keywords = r"(?i)(blokir|rekening|bank|bca|bri|bni|nasabah|saldo|boikot|pindah|demo|polri|aparatur|koruptor|ppatk|dana|tabungan)"
df_silver = df_no_spam.filter(
    (F.col("platform").isin("YouTube", "TikTok")) |
    (F.col("text_clean").rlike(context_keywords))
).fillna({"likes": 0, "replies": 0, "reposts": 0})

# 5. Simpan ke HDFS Silver Layer
df_silver.write.mode("overwrite").parquet(SILVER_PATH)

print("=== RINGKASAN SILVER LAYER (mandiri_sentiment_v2) ===")
df_silver.groupBy("platform").count().orderBy(F.desc("count")).show()
df_silver.show(5, truncate=60)
spark.stop()
