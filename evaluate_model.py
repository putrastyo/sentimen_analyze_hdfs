import pandas as pd
from sqlalchemy import create_engine
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report
)

DB_URI = "postgresql://postgres:postgres@localhost:5432/mandiri_sentiment_v2"
engine = create_engine(DB_URI)

# 1. Baca file ground truth yang sudah diverifikasi
df = pd.read_csv("ground_truth_sample.csv")
df["true_label"] = df["true_label"].str.strip().str.capitalize()
df["model_pred"] = df["model_pred"].str.strip().str.capitalize()

LABELS = ["Negatif", "Netral", "Positif"]
df = df[df["true_label"].isin(LABELS) & df["model_pred"].isin(LABELS)].copy()

y_true = df["true_label"]
y_pred = df["model_pred"]

# 2. Cetak Classification Report di Terminal
print("=== CLASSIFICATION REPORT INDOBERT ===")
print(classification_report(y_true, y_pred, labels=LABELS, digits=4))

# 3. Hitung Metrik Ringkasan (Overall & Per Kelas)
acc = accuracy_score(y_true, y_pred)
prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
prec_weighted, rec_weighted, f1_weighted, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)

prec_cls, rec_cls, f1_cls, sup_cls = precision_recall_fscore_support(
    y_true, y_pred, labels=LABELS, average=None, zero_division=0
)

metrics_rows = [
    {"metric_group": "Overall", "label": "Accuracy", "precision": acc, "recall": acc, "f1_score": acc, "support": len(df)},
    {"metric_group": "Overall", "label": "Macro Avg", "precision": prec_macro, "recall": rec_macro, "f1_score": f1_macro, "support": len(df)},
    {"metric_group": "Overall", "label": "Weighted Avg", "precision": prec_weighted, "recall": rec_weighted, "f1_score": f1_weighted, "support": len(df)},
]

for lbl, p, r, f1, s in zip(LABELS, prec_cls, rec_cls, f1_cls, sup_cls):
    metrics_rows.append({
        "metric_group": "Per-Class",
        "label": lbl,
        "precision": float(p),
        "recall": float(r),
        "f1_score": float(f1),
        "support": int(s)
    })

df_metrics = pd.DataFrame(metrics_rows)

# 4. Hitung Confusion Matrix (Long Format untuk PostgreSQL & Plotly)
cm = confusion_matrix(y_true, y_pred, labels=LABELS)
cm_rows = []
for i, actual_lbl in enumerate(LABELS):
    for j, pred_lbl in enumerate(LABELS):
        cm_rows.append({
            "actual_label": actual_lbl,
            "predicted_label": pred_lbl,
            "count": int(cm[i, j])
        })
df_cm = pd.DataFrame(cm_rows)

# 5. Tandai status benar/salah per baris sampel untuk Error Analysis di Dashboard
df["is_correct"] = df["true_label"] == df["model_pred"]

# 6. Simpan ke PostgreSQL
df_metrics.to_sql("model_evaluation_metrics", engine, if_exists="replace", index=False)
df_cm.to_sql("model_confusion_matrix", engine, if_exists="replace", index=False)
df.to_sql("model_eval_details", engine, if_exists="replace", index=False)

print("Berhasil menyimpan tabel evaluasi ke PostgreSQL:")
print("- model_evaluation_metrics")
print("- model_confusion_matrix")
print("- model_eval_details")
