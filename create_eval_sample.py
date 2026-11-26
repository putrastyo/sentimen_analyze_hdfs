import pandas as pd
from sqlalchemy import create_engine

DB_URI = "postgresql://postgres:postgres@localhost:5432/mandiri_sentiment_v2"
engine = create_engine(DB_URI)

# Ambil sampel terstratifikasi (misal 100 per kelas sentimen agar evaluasi tiap kelas seimbang)
query = """
WITH ranked AS (
    SELECT 
        source_id,
        platform,
        text_clean,
        sentiment AS model_pred,
        confidence,
        ROW_NUMBER() OVER (PARTITION BY sentiment ORDER BY RANDOM()) AS rn
    FROM sentiment_analysis
    WHERE LENGTH(text_clean) >= 20
)
SELECT source_id, platform, text_clean, model_pred, confidence
FROM ranked
WHERE rn <= 100
ORDER BY platform, model_pred;
"""

df_sample = pd.read_sql(query, engine)
# Tambahkan kolom kosong untuk diisi label manual (Positif / Netral / Negatif)
# Default diisi sama dengan model_pred agar kamu cukup mengoreksi baris yang salah prediksi saja
df_sample["true_label"] = df_sample["model_pred"]

output_file = "ground_truth_sample.csv"
df_sample.to_csv(output_file, index=False, encoding="utf-8")
print(f"Berhasil membuat {len(df_sample)} baris sampel evaluasi di '{output_file}'.")
print("Silakan periksa kolom 'true_label' dan koreksi baris yang prediksinya keliru.")
