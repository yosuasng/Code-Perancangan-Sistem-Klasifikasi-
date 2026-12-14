# ==========================================================
# DASHBOARD STREAMLIT
# Sistem Klasifikasi Tingkat Pengalaman Latihan (KNN)
#
# Cara menjalankan (di terminal, dalam folder yang sama
# dengan file ini dan file CSV dataset):
#     pip install -r requirements.txt
#     streamlit run app.py
# ==========================================================


# ==========================================
# 1. IMPORT LIBRARY
# ==========================================
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ==========================================
# 2. PENGATURAN HALAMAN
# ==========================================
st.set_page_config(
    page_title="Klasifikasi Pengalaman Latihan - KNN",
    page_icon="🏋️",
    layout="wide",
)

# Konstanta yang sama dengan kode knn_dengan_baseline.py
KATEGORI = {1: "Beginner", 2: "Intermediate", 3: "Advanced"}
URUTAN = ["Beginner", "Intermediate", "Advanced"]
WARNA = {"Beginner": "#4C9BE8", "Intermediate": "#F2A541", "Advanced": "#E5596B"}

FEATURES = [
    "Age",
    "Gender",
    "BMI",
    "Resting_BPM",
    "Workout_Frequency (days/week)",
    "Session_Duration (hours)",
    "Workout_Type",
]
NUMERIC_FEATURES = [
    "Age",
    "BMI",
    "Resting_BPM",
    "Workout_Frequency (days/week)",
    "Session_Duration (hours)",
]
CATEGORICAL_FEATURES = ["Gender", "Workout_Type"]
K_VALUES = [3, 5, 7, 9, 11]
NAMA_CSV = "gym_members_exercise_tracking.csv"

# Sedikit CSS agar kartu hasil terlihat rapi
st.markdown(
    """
    <style>
    .hasil-card {padding: 1.4rem 1.6rem; border-radius: 14px; color: white;
                 margin-bottom: 1rem;}
    .hasil-card h1 {margin: 0; font-size: 2.4rem; color: white;}
    .hasil-card p {margin: 0; opacity: .9;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ==========================================
# 3. MEMBACA DATASET
# ==========================================
@st.cache_data
def baca_csv(sumber):
    df = pd.read_csv(sumber)
    df["Experience_Category"] = df["Experience_Level"].map(KATEGORI)
    return df


def muat_data():
    """Pakai CSV di folder yang sama dengan app.py; kalau tidak ada, minta upload."""
    lokal = Path(__file__).parent / NAMA_CSV
    if lokal.exists():
        return baca_csv(lokal)

    st.sidebar.warning(f"File `{NAMA_CSV}` tidak ditemukan di folder aplikasi.")
    upload = st.sidebar.file_uploader("Upload dataset (CSV)", type="csv")
    if upload is None:
        st.info(
            f"Letakkan **{NAMA_CSV}** di folder yang sama dengan `app.py`, "
            "atau upload file CSV-nya lewat sidebar di sebelah kiri."
        )
        st.stop()
    return baca_csv(upload)


# ==========================================
# 4. MELATIH MODEL (disimpan di cache)
#    Langkahnya sama persis dengan kode aslimu:
#    split 80:20 -> preprocessing -> CV untuk K -> latih -> evaluasi
# ==========================================
@st.cache_resource(show_spinner="Melatih model KNN...")
def latih_model(df):
    X = df[FEATURES]
    y = df["Experience_Level"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )

    # Membandingkan nilai K dengan 5-fold cross-validation
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    hasil_k = {}
    for k in K_VALUES:
        model_uji = Pipeline(
            [("preprocessor", preprocessor), ("knn", KNeighborsClassifier(n_neighbors=k))]
        )
        scores = cross_val_score(model_uji, X_train, y_train, cv=cv, scoring="accuracy")
        hasil_k[k] = scores.mean() * 100
    best_k = max(hasil_k, key=hasil_k.get)

    # Model akhir dengan K terbaik
    model = Pipeline(
        [("preprocessor", preprocessor), ("knn", KNeighborsClassifier(n_neighbors=best_k))]
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # Baseline (kelas mayoritas)
    baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    baseline_acc = accuracy_score(y_test, baseline.predict(X_test)) * 100

    report = classification_report(
        y_test, y_pred, labels=[1, 2, 3], target_names=URUTAN,
        output_dict=True, zero_division=0,
    )
    cm = confusion_matrix(y_test, y_pred, labels=[1, 2, 3])

    imp = permutation_importance(
        model, X_test, y_test, n_repeats=20, random_state=42, scoring="accuracy"
    )
    tabel_importance = pd.DataFrame(
        {
            "Fitur": X_test.columns,
            "Pengaruh": imp.importances_mean * 100,
            "Standar Deviasi": imp.importances_std * 100,
        }
    ).sort_values("Pengaruh", ascending=False)

    return {
        "model": model,
        "best_k": best_k,
        "hasil_k": hasil_k,
        "akurasi": accuracy_score(y_test, y_pred) * 100,
        "baseline": baseline_acc,
        "report": report,
        "cm": cm,
        "importance": tabel_importance,
        "X_train": X_train,
        "y_train": y_train,
        "n_train": len(X_train),
        "n_test": len(X_test),
    }


df = muat_data()
hasil = latih_model(df)


# ==========================================
# 5. SIDEBAR
# ==========================================
with st.sidebar:
    st.title("🏋️ KNN Dashboard")
    st.caption(
        "Perancangan Sistem Klasifikasi Tingkat Pengalaman Latihan "
        "Berdasarkan Karakteristik dan Aktivitas Pengguna Menggunakan "
        "Algoritma K-Nearest Neighbor (KNN)"
    )
    st.divider()
    st.markdown(f"**Jumlah data:** {len(df)}")
    st.markdown(f"**Data latih / uji:** {hasil['n_train']} / {hasil['n_test']}")
    st.markdown(f"**K terbaik:** {hasil['best_k']}")
    st.markdown("**Normalisasi:** StandardScaler (z-score)")
    st.markdown("**Encoding:** One-Hot (Gender, Workout_Type)")


# ==========================================
# 6. HEADER + TAB
# ==========================================
st.title("Klasifikasi Tingkat Pengalaman Latihan")
st.caption("Beginner · Intermediate · Advanced — menggunakan algoritma K-Nearest Neighbor")

tab_ringkas, tab_eda, tab_k, tab_eval, tab_fitur, tab_pred = st.tabs(
    ["🏠 Ringkasan", "📊 Eksplorasi Data", "🔢 Pemilihan K",
     "✅ Evaluasi Model", "🧩 Pengaruh Fitur", "🎯 Prediksi"]
)


# ---------- TAB 1: RINGKASAN ----------
with tab_ringkas:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jumlah Data", len(df))
    c2.metric("K Terbaik", hasil["best_k"])
    c3.metric(
        "Akurasi Model", f"{hasil['akurasi']:.2f}%",
        delta=f"{hasil['akurasi'] - hasil['baseline']:+.2f}% vs baseline",
    )
    c4.metric("Akurasi Baseline", f"{hasil['baseline']:.2f}%")

    kiri, kanan = st.columns(2)
    with kiri:
        jumlah = df["Experience_Category"].value_counts().reindex(URUTAN).reset_index()
        jumlah.columns = ["Kategori", "Jumlah"]
        fig = px.bar(
            jumlah, x="Kategori", y="Jumlah", color="Kategori", text="Jumlah",
            color_discrete_map=WARNA, title="Distribusi Tingkat Pengalaman",
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    with kanan:
        fig = px.pie(
            jumlah, names="Kategori", values="Jumlah", hole=0.55,
            color="Kategori", color_discrete_map=WARNA, title="Proporsi Kelas",
        )
        st.plotly_chart(fig, use_container_width=True)

    with st.expander("Lihat 10 data pertama"):
        st.dataframe(df.head(10), use_container_width=True)


# ---------- TAB 2: EKSPLORASI DATA ----------
with tab_eda:
    st.subheader("Rata-rata fitur per tingkat pengalaman")
    rata = (
        df.groupby("Experience_Category")[NUMERIC_FEATURES].mean()
        .reindex(URUTAN).round(2)
    )
    st.dataframe(rata.style.background_gradient(cmap="Blues", axis=0),
                 use_container_width=True)

    kiri, kanan = st.columns(2)
    with kiri:
        fig = px.box(
            df, x="Experience_Category", y="Session_Duration (hours)",
            color="Experience_Category", category_orders={"Experience_Category": URUTAN},
            color_discrete_map=WARNA, title="Durasi Sesi Latihan",
        )
        fig.update_layout(showlegend=False, xaxis_title="")
        st.plotly_chart(fig, use_container_width=True)
    with kanan:
        tabel = (
            pd.crosstab(df["Experience_Category"], df["Workout_Frequency (days/week)"],
                        normalize="index") * 100
        ).reindex(URUTAN).round(1)
        fig = px.imshow(
            tabel, text_auto=True, color_continuous_scale="Blues", aspect="auto",
            labels=dict(x="Hari latihan per minggu", y="", color="%"),
            title="Frekuensi Latihan (% per kategori)",
        )
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Bandingkan dua fitur")
    a, b = st.columns(2)
    sumbu_x = a.selectbox("Sumbu X", NUMERIC_FEATURES, index=3)
    sumbu_y = b.selectbox("Sumbu Y", NUMERIC_FEATURES, index=4)
    fig = px.scatter(
        df, x=sumbu_x, y=sumbu_y, color="Experience_Category",
        category_orders={"Experience_Category": URUTAN}, color_discrete_map=WARNA,
        opacity=0.7,
    )
    fig.update_layout(legend_title="")
    st.plotly_chart(fig, use_container_width=True)


# ---------- TAB 3: PEMILIHAN K ----------
with tab_k:
    st.subheader("Akurasi 5-fold cross-validation untuk setiap nilai K")
    tabel_k = pd.DataFrame(
        {"K": list(hasil["hasil_k"].keys()), "Akurasi CV (%)": list(hasil["hasil_k"].values())}
    )
    fig = px.line(tabel_k, x="K", y="Akurasi CV (%)", markers=True)
    fig.add_scatter(
        x=[hasil["best_k"]], y=[hasil["hasil_k"][hasil["best_k"]]], mode="markers",
        marker=dict(size=16, color="#E5596B", symbol="star"), name="K terbaik",
    )
    fig.update_xaxes(tickvals=K_VALUES)
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(tabel_k.round(2), hide_index=True, use_container_width=True)
    st.info(
        f"K = **{hasil['best_k']}** dipilih karena memberikan rata-rata akurasi "
        f"cross-validation tertinggi ({hasil['hasil_k'][hasil['best_k']]:.2f}%)."
    )


# ---------- TAB 4: EVALUASI MODEL ----------
with tab_eval:
    kiri, kanan = st.columns([1, 1])
    with kiri:
        st.subheader("Confusion Matrix")
        fig = px.imshow(
            hasil["cm"], x=URUTAN, y=URUTAN, text_auto=True,
            color_continuous_scale="Blues",
            labels=dict(x="Prediksi", y="Aktual", color="Jumlah"),
        )
        st.plotly_chart(fig, use_container_width=True)
    with kanan:
        st.subheader("Model KNN vs Baseline")
        fig = go.Figure(
            go.Bar(
                x=["Baseline (kelas mayoritas)", f"KNN (K={hasil['best_k']})"],
                y=[hasil["baseline"], hasil["akurasi"]],
                text=[f"{hasil['baseline']:.2f}%", f"{hasil['akurasi']:.2f}%"],
                marker_color=["#B0B7C3", "#4C9BE8"],
            )
        )
        fig.update_layout(yaxis_title="Akurasi (%)", yaxis_range=[0, 100])
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Classification Report")
    rep = pd.DataFrame(hasil["report"]).T
    rep = rep.loc[URUTAN + ["macro avg", "weighted avg"]]
    rep[["precision", "recall", "f1-score"]] *= 100
    rep["support"] = rep["support"].astype(int)
    st.dataframe(
        rep.round(2).rename(columns={
            "precision": "Precision (%)", "recall": "Recall (%)",
            "f1-score": "F1-score (%)", "support": "Jumlah data uji"}),
        use_container_width=True,
    )


# ---------- TAB 5: PENGARUH FITUR ----------
with tab_fitur:
    st.subheader("Permutation Feature Importance")
    st.caption(
        "Seberapa besar akurasi turun jika nilai satu fitur diacak. "
        "Semakin besar penurunannya, semakin penting fitur tersebut bagi model."
    )
    imp = hasil["importance"].sort_values("Pengaruh")
    fig = px.bar(
        imp, x="Pengaruh", y="Fitur", orientation="h", error_x="Standar Deviasi",
        labels={"Pengaruh": "Penurunan akurasi (%)", "Fitur": ""},
    )
    fig.update_traces(marker_color="#4C9BE8")
    st.plotly_chart(fig, use_container_width=True)


# ---------- TAB 6: PREDIKSI ----------
with tab_pred:
    st.subheader("Coba klasifikasikan data pengguna baru")

    # Rentang input sama dengan validasi di kode aslimu
    with st.form("form_prediksi"):
        c1, c2, c3 = st.columns(3)
        age = c1.slider("Umur", 18, 59, 30)
        gender = c1.radio("Gender", ["Male", "Female"], horizontal=True)
        bmi = c2.slider("BMI", 12.32, 49.84, 24.0, step=0.01)
        resting_bpm = c2.slider("Resting BPM", 50, 74, 62)
        frequency = c3.select_slider("Frekuensi latihan (hari/minggu)", [2, 3, 4, 5], 3)
        duration = c3.slider("Durasi sesi (jam)", 0.5, 2.0, 1.0, step=0.05)
        workout = st.selectbox("Jenis latihan", ["Cardio", "Strength", "Yoga", "HIIT"])
        kirim = st.form_submit_button("🔍 Klasifikasikan", use_container_width=True)

    if kirim:
        data_pengguna = pd.DataFrame([{
            "Age": age, "Gender": gender, "BMI": bmi, "Resting_BPM": resting_bpm,
            "Workout_Frequency (days/week)": frequency,
            "Session_Duration (hours)": duration, "Workout_Type": workout,
        }])
        model = hasil["model"]
        kelas = model.predict(data_pengguna)[0]
        label = KATEGORI[kelas]
        proba = model.predict_proba(data_pengguna)[0]

        kiri, kanan = st.columns([1, 1.3])
        with kiri:
            st.markdown(
                f"""<div class="hasil-card" style="background:{WARNA[label]}">
                    <p>Tingkat pengalaman latihan</p><h1>{label}</h1>
                    <p>berdasarkan {hasil['best_k']} tetangga terdekat</p></div>""",
                unsafe_allow_html=True,
            )
            voting = pd.DataFrame({
                "Kategori": [KATEGORI[c] for c in model.classes_],
                "Proporsi (%)": proba * 100,
            })
            fig = px.bar(
                voting, x="Proporsi (%)", y="Kategori", orientation="h",
                color="Kategori", color_discrete_map=WARNA, text_auto=".0f",
                title=f"Proporsi voting {hasil['best_k']} tetangga",
                category_orders={"Kategori": URUTAN},
            )
            fig.update_layout(showlegend=False, xaxis_range=[0, 100], yaxis_title="")
            st.plotly_chart(fig, use_container_width=True)

        # Mencari tetangga terdekat di data latih (inti dari KNN)
        prep = model.named_steps["preprocessor"]
        knn = model.named_steps["knn"]
        jarak, indeks = knn.kneighbors(prep.transform(data_pengguna))
        tetangga = hasil["X_train"].iloc[indeks[0]].copy()
        tetangga.insert(0, "Jarak", jarak[0].round(3))
        tetangga["Label"] = hasil["y_train"].iloc[indeks[0]].map(KATEGORI).values

        with kanan:
            latih = hasil["X_train"].copy()
            latih["Label"] = hasil["y_train"].map(KATEGORI).values
            fig = px.scatter(
                latih, x="Workout_Frequency (days/week)", y="Session_Duration (hours)",
                color="Label", color_discrete_map=WARNA, opacity=0.25,
                category_orders={"Label": URUTAN},
                title="Posisi data kamu di antara data latih",
            )
            fig.add_scatter(
                x=tetangga["Workout_Frequency (days/week)"],
                y=tetangga["Session_Duration (hours)"], mode="markers",
                marker=dict(size=13, color="rgba(0,0,0,0)",
                            line=dict(width=2, color="black")),
                name=f"{hasil['best_k']} tetangga terdekat",
            )
            fig.add_scatter(
                x=[frequency], y=[duration], mode="markers",
                marker=dict(size=20, color="black", symbol="star"), name="Data kamu",
            )
            fig.update_layout(legend_title="")
            st.plotly_chart(fig, use_container_width=True)
            st.caption(
                "Grafik hanya menampilkan 2 dari 7 fitur. Jarak sebenarnya dihitung "
                "dari semua fitur setelah normalisasi, jadi tetangga bisa tampak "
                "tidak paling dekat di grafik ini."
            )

        st.markdown(f"**{hasil['best_k']} tetangga terdekat dari data latih**")
        st.dataframe(tetangga, hide_index=True, use_container_width=True)
