import re
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sqlalchemy import create_engine
from wordcloud import WordCloud
import matplotlib.pyplot as plt

# ================= KONFIGURASI HALAMAN =================
st.set_page_config(
    page_title="Analisis Sentimen Pemblokiran Rekening - Bank Mandiri",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ================= KONEKSI DATABASE ====================
DB_USER = "postgres"
DB_PASS = "postgres"
DB_HOST = "localhost"
DB_PORT = "5432"
DB_NAME = "mandiri_sentiment_v2"
PG_URI  = f"postgresql://{DB_USER}:{DB_PASS}@{DB_HOST}:{DB_PORT}/{DB_NAME}"

@st.cache_data(ttl=600)
def load_sentiment_data():
    engine = create_engine(PG_URI)
    query = """
        SELECT 
            platform, source_id, author, text, text_clean,
            likes, replies, reposts, created_at, sentiment, confidence
        FROM sentiment_analysis
    """
    df = pd.read_sql(query, engine)
    df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce")
    df["date"] = df["created_at"].dt.date
    return df

@st.cache_data(ttl=600)
def load_eval_data():
    engine = create_engine(PG_URI)
    try:
        df_metrics = pd.read_sql("SELECT * FROM model_evaluation_metrics", engine)
        df_cm      = pd.read_sql("SELECT * FROM model_confusion_matrix", engine)
        df_details = pd.read_sql("SELECT * FROM model_eval_details", engine)
        return df_metrics, df_cm, df_details
    except Exception:
        return None, None, None

# ================= STOPWORDS INDONESIA =================
STOPWORDS_ID = {
    "yang", "dan", "di", "ke", "dari", "ini", "itu", "untuk", "dengan", "pada",
    "adalah", "sebagai", "dalam", "tidak", "yg", "ga", "gak", "gk", "nggak",
    "ngak", "nya", "aja", "saja", "kalau", "kalo", "kl", "karena", "krn", "jd",
    "jadi", "udah", "udh", "sudah", "sdh", "lg", "lagi", "bisa", "bsa", "bs",
    "mau", "akan", "ada", "atau", "juga", "jg", "sama", "sm", "buat", "biar",
    "apa", "kenapa", "knp", "gimana", "gmn", "si", "sih", "deh", "dong", "nih",
    "mah", "kok", "tuh", "kan", "ya", "yah", "iya", "gue", "gw", "gua", "aku",
    "sy", "saya", "kamu", "lu", "lo", "kalian", "kita", "kami", "mereka", "dia",
    "semua", "banyak", "lebih", "masih", "belum", "blm", "bukan", "bkn", "hanya",
    "cuma", "cm", "sampai", "sampe", "terus", "trs", "banget", "bgt", "sekali",
    "wkwk", "wkwkw", "wkwkwk", "haha", "hehe", "anjir", "anjay", "bjir", "cok",
    "bro", "bang", "min", "pak", "bu", "mas", "mbak", "kak", "bank", "mandiri",
    "rekening", "blokir", "diblokir", "pemblokiran"
}

# ================= LOAD DATA ===========================
try:
    df_raw = load_sentiment_data()
except Exception as e:
    st.error(f"Gagal terhubung ke PostgreSQL `{DB_NAME}`: {e}")
    st.stop()

# ================= SIDEBAR FILTER ======================
st.sidebar.header("Filter Analisis Sentimen")

platforms = sorted(df_raw["platform"].dropna().unique().tolist())
selected_platforms = st.sidebar.multiselect(
    "Pilih Platform Media Sosial",
    options=platforms,
    default=platforms
)

sentiments = ["Negatif", "Netral", "Positif"]
selected_sentiments = st.sidebar.multiselect(
    "Pilih Kategori Sentimen",
    options=sentiments,
    default=sentiments
)

min_conf = st.sidebar.slider(
    "Minimum Confidence IndoBERT",
    min_value=0.30,
    max_value=0.99,
    value=0.50,
    step=0.05
)

valid_dates = df_raw["date"].dropna()
if not valid_dates.empty:
    min_date, max_date = valid_dates.min(), valid_dates.max()
    date_range = st.sidebar.date_input(
        "Rentang Tanggal Publikasi",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date
    )
else:
    date_range = None

if st.sidebar.button("Refresh Cache Data"):
    st.cache_data.clear()
    st.rerun()

# Terapkan filter pada data utama
df = df_raw[
    (df_raw["platform"].isin(selected_platforms)) &
    (df_raw["sentiment"].isin(selected_sentiments)) &
    (df_raw["confidence"] >= min_conf)
].copy()

if date_range and len(date_range) == 2:
    start_d, end_d = date_range
    df = df[(df["date"].isna()) | ((df["date"] >= start_d) & (df["date"] <= end_d))]

# ================= HEADER UTAMA ========================
st.title("Analisis Sentimen Publik: Pemblokiran Rekening Pendemo (Bank Mandiri)")
st.caption("Arsitektur Big Data: HDFS (Bronze/Silver/Gold) • Apache Spark • IndoBERT • PostgreSQL • Streamlit")

tab1, tab2 = st.tabs(["📊 Analisis Sentimen Publik", "🎯 Evaluasi Performa Model (IndoBERT)"])

# =======================================================
# TAB 1: ANALISIS SENTIMEN PUBLIK
# =======================================================
with tab1:
    if df.empty:
        st.warning("Tidak ada data yang cocok dengan kombinasi filter saat ini.")
    else:
        total_count = len(df)
        neg_count = (df["sentiment"] == "Negatif").sum()
        net_count = (df["sentiment"] == "Netral").sum()
        pos_count = (df["sentiment"] == "Positif").sum()
        avg_conf  = df["confidence"].mean()

        col1, col2, col3, col4, col5 = st.columns(5)
        col1.metric("Total Komentar Bersih", f"{total_count:,}")
        col2.metric("Sentimen Negatif", f"{neg_count:,}", f"{(neg_count/total_count)*100:.1f}%", delta_color="inverse")
        col3.metric("Sentimen Netral", f"{net_count:,}", f"{(net_count/total_count)*100:.1f}%", delta_color="off")
        col4.metric("Sentimen Positif", f"{pos_count:,}", f"{(pos_count/total_count)*100:.1f}%")
        col5.metric("Avg. Confidence IndoBERT", f"{avg_conf*100:.1f}%")

        st.divider()

        COLOR_MAP = {
            "Negatif": "#E63946",
            "Netral": "#8D99AE",
            "Positif": "#2A9D8F"
        }

        c_left, c_right = st.columns([1, 1.5])

        with c_left:
            st.subheader("Proporsi Sentimen Keseluruhan")
            sent_summary = df["sentiment"].value_counts().reset_index()
            sent_summary.columns = ["sentiment", "count"]
            fig_donut = px.pie(
                sent_summary,
                names="sentiment",
                values="count",
                hole=0.52,
                color="sentiment",
                color_discrete_map=COLOR_MAP
            )
            fig_donut.update_traces(textposition="inside", textinfo="percent+label")
            fig_donut.update_layout(margin=dict(t=20, b=20, l=10, r=10), showlegend=False)
            st.plotly_chart(fig_donut, use_container_width=True)

        with c_right:
            st.subheader("Distribusi Sentimen per Platform")
            plat_sent = df.groupby(["platform", "sentiment"]).size().reset_index(name="count")
            fig_bar = px.bar(
                plat_sent,
                x="platform",
                y="count",
                color="sentiment",
                barmode="group",
                text_auto=True,
                color_discrete_map=COLOR_MAP,
                labels={"platform": "Platform", "count": "Jumlah Komentar", "sentiment": "Sentimen"}
            )
            fig_bar.update_layout(margin=dict(t=20, b=20, l=10, r=10))
            st.plotly_chart(fig_bar, use_container_width=True)

        st.subheader("Dinamika Volume & Sentimen Harian")
        df_dated = df.dropna(subset=["date"])
        if not df_dated.empty:
            daily_trend = df_dated.groupby(["date", "sentiment"]).size().reset_index(name="count")
            fig_line = px.line(
                daily_trend,
                x="date",
                y="count",
                color="sentiment",
                markers=True,
                color_discrete_map=COLOR_MAP,
                labels={"date": "Tanggal", "count": "Volume Komentar", "sentiment": "Sentimen"}
            )
            fig_line.update_layout(margin=dict(t=20, b=20, l=10, r=10), hovermode="x unified")
            st.plotly_chart(fig_line, use_container_width=True)
        else:
            st.info("Data tanggal tidak tersedia untuk filter terpilih.")

        st.divider()

        wc_col1, wc_col2 = st.columns([1.1, 1])

        with wc_col1:
            st.subheader("Kata Kunci Dominan (Word Cloud)")
            wc_target = st.radio(
                "Pilih Fokus Sentimen Word Cloud:",
                options=["Negatif", "Netral", "Positif"],
                horizontal=True
            )
            subset_text = " ".join(df[df["sentiment"] == wc_target]["text_clean"].dropna().tolist())
            cleaned_words = re.sub(r"[^a-zA-Z\s]", " ", subset_text.lower())

            if len(cleaned_words.strip()) > 20:
                colormap = "Reds" if wc_target == "Negatif" else ("Blues" if wc_target == "Netral" else "Greens")
                wc = WordCloud(
                    width=800,
                    height=420,
                    background_color="white",
                    stopwords=STOPWORDS_ID,
                    max_words=100,
                    colormap=colormap,
                    collocations=True
                ).generate(cleaned_words)

                fig_wc, ax = plt.subplots(figsize=(10, 5))
                ax.imshow(wc, interpolation="bilinear")
                ax.axis("off")
                st.pyplot(fig_wc)
            else:
                st.info("Teks tidak mencukupi untuk membentuk Word Cloud pada filter ini.")

        with wc_col2:
            st.subheader("Komentar dengan Engagement Tertinggi")
            sort_metric = st.selectbox("Urutkan Berdasarkan:", ["likes", "replies", "confidence"])
            top_comments = df.sort_values(by=sort_metric, ascending=False)[
                ["platform", "sentiment", "confidence", "likes", "replies", "text_clean"]
            ].head(15)
            st.dataframe(
                top_comments,
                use_container_width=True,
                height=430,
                column_config={
                    "platform": "Platform",
                    "sentiment": "Sentimen",
                    "confidence": st.column_config.NumberColumn("Conf.", format="%.2f"),
                    "likes": st.column_config.NumberColumn("Likes", format="%d"),
                    "replies": st.column_config.NumberColumn("Replies", format="%d"),
                    "text_clean": st.column_config.TextColumn("Isi Komentar", width="large")
                }
            )

        with st.expander("Lihat & Unduh Sampel Dataset Terfilter (CSV)"):
            st.dataframe(df.head(200), use_container_width=True)
            csv_export = df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Unduh Data Terfilter (.csv)",
                data=csv_export,
                file_name="mandiri_sentiment_v2_filtered.csv",
                mime="text/csv"
            )

# =======================================================
# TAB 2: EVALUASI PERFORMA MODEL INDOBERT
# =======================================================
with tab2:
    df_metrics, df_cm, df_details = load_eval_data()

    if df_metrics is None or df_cm is None:
        st.warning(
            "Tabel evaluasi belum ditemukan di PostgreSQL. "
            "Jalankan `python create_eval_sample.py`, verifikasi label di `ground_truth_sample.csv`, "
            "lalu jalankan `python evaluate_model.py`."
        )
    else:
        st.subheader("Ringkasan Metrik Evaluasi Model (IndoBERT vs Ground Truth)")
        
        overall_df = df_metrics[df_metrics["metric_group"] == "Overall"]
        acc_val = overall_df.loc[overall_df["label"] == "Accuracy", "f1_score"].values[0]
        macro_row = overall_df[overall_df["label"] == "Macro Avg"].iloc[0]
        support_total = int(macro_row["support"])

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Accuracy", f"{acc_val*100:.2f}%")
        m2.metric("Precision (Macro)", f"{macro_row['precision']*100:.2f}%")
        m3.metric("Recall (Macro)", f"{macro_row['recall']*100:.2f}%")
        m4.metric("F1-Score (Macro)", f"{macro_row['f1_score']*100:.2f}%")
        m5.metric("Total Sampel Uji", f"{support_total:,} baris")

        st.divider()

        eval_col1, eval_col2 = st.columns([1.05, 1.15])

        with eval_col1:
            st.subheader("Confusion Matrix")
            labels_order = ["Negatif", "Netral", "Positif"]
            cm_pivot = df_cm.pivot(
                index="actual_label",
                columns="predicted_label",
                values="count"
            ).reindex(index=labels_order, columns=labels_order, fill_value=0)

            fig_cm = px.imshow(
                cm_pivot,
                text_auto=True,
                color_continuous_scale="Blues",
                labels=dict(x="Prediksi IndoBERT", y="Label Aktual (Ground Truth)", color="Jumlah"),
                x=labels_order,
                y=labels_order
            )
            fig_cm.update_layout(margin=dict(t=20, b=20, l=20, r=20))
            st.plotly_chart(fig_cm, use_container_width=True)

        with eval_col2:
            st.subheader("Precision, Recall, dan F1-Score per Kelas")
            per_class_df = df_metrics[df_metrics["metric_group"] == "Per-Class"].copy()
            per_class_melted = per_class_df.melt(
                id_vars=["label", "support"],
                value_vars=["precision", "recall", "f1_score"],
                var_name="Metrik",
                value_name="Skor"
            )
            per_class_melted["Metrik"] = per_class_melted["Metrik"].replace({
                "precision": "Precision",
                "recall": "Recall",
                "f1_score": "F1-Score"
            })
            per_class_melted["Persentase"] = (per_class_melted["Skor"] * 100).round(2)

            fig_cls = px.bar(
                per_class_melted,
                x="label",
                y="Persentase",
                color="Metrik",
                barmode="group",
                text="Persentase",
                color_discrete_sequence=["#1D3557", "#457B9D", "#2A9D8F"],
                labels={"label": "Kelas Sentimen", "Persentase": "Skor (%)"}
            )
            fig_cls.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            fig_cls.update_layout(yaxis_range=[0, 112], margin=dict(t=20, b=20, l=10, r=10))
            st.plotly_chart(fig_cls, use_container_width=True)

        # Tabel Detail Classification Report
        st.subheader("Tabel Classification Report Lengkap")
        display_metrics = df_metrics[["metric_group", "label", "precision", "recall", "f1_score", "support"]].copy()
        st.dataframe(
            display_metrics,
            use_container_width=True,
            hide_index=True,
            column_config={
                "metric_group": "Kategori",
                "label": "Kelas / Rata-rata",
                "precision": st.column_config.NumberColumn("Precision", format="%.4f"),
                "recall": st.column_config.NumberColumn("Recall", format="%.4f"),
                "f1_score": st.column_config.NumberColumn("F1-Score", format="%.4f"),
                "support": st.column_config.NumberColumn("Support (Jumlah)", format="%d")
            }
        )

        # Error Analysis
        if df_details is not None and not df_details.empty:
            st.subheader("Error Analysis (Sampel Prediksi Keliru vs Tepat)")
            filter_err = st.radio(
                "Tampilkan Sampel:",
                options=["Semua Sampel Uji", "Hanya Prediksi Salah (Misclassified)", "Hanya Prediksi Benar"],
                horizontal=True
            )
            df_err_view = df_details.copy()
            if filter_err == "Hanya Prediksi Salah (Misclassified)":
                df_err_view = df_err_view[~df_err_view["is_correct"]]
            elif filter_err == "Hanya Prediksi Benar":
                df_err_view = df_err_view[df_err_view["is_correct"]]

            st.dataframe(
                df_err_view[["platform", "true_label", "model_pred", "confidence", "is_correct", "text_clean"]],
                use_container_width=True,
                height=350,
                column_config={
                    "platform": "Platform",
                    "true_label": "Label Aktual",
                    "model_pred": "Prediksi Model",
                    "confidence": st.column_config.NumberColumn("Conf.", format="%.4f"),
                    "is_correct": "Sesuai?",
                    "text_clean": st.column_config.TextColumn("Teks Komentar", width="large")
                }
            )
