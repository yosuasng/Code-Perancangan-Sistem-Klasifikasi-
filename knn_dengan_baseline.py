
# ==========================================
# 1. IMPORT LIBRARY
# ==========================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import (
    train_test_split,
    cross_val_score,
    StratifiedKFold
)

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.dummy import DummyClassifier

from sklearn.inspection import permutation_importance

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# ==========================================
# 2. MEMBACA DAN MEMERIKSA DATASET
# ==========================================

df = pd.read_csv("gym_members_exercise_tracking.csv")

print("5 Data Pertama:")
print(df.head())

print("\nUkuran Dataset:", df.shape)

print("\nInformasi Dataset:")
df.info()

print("\nMissing Value:")
print(df.isnull().sum())

print("\nJumlah Duplikat:")
print(df.duplicated().sum())

print("\nDistribusi Experience Level:")
print(df["Experience_Level"].value_counts())


# ==========================================
# 3. ANALISIS HUBUNGAN FITUR DENGAN TARGET
# ==========================================

kategori = {
    1: "Beginner",
    2: "Intermediate",
    3: "Advanced"
}

df["Experience_Category"] = df["Experience_Level"].map(kategori)

# A. Rata-rata fitur berdasarkan kategori
print("\n=== RATA-RATA FITUR BERDASARKAN EXPERIENCE LEVEL ===")

print(
    df.groupby("Experience_Category")[
        [
            "Workout_Frequency (days/week)",
            "Session_Duration (hours)",
            "BMI",
            "Age",
            "Resting_BPM"
        ]
    ].mean().round(2)
)

# B. Distribusi frekuensi latihan
print("\n=== FREKUENSI LATIHAN BERDASARKAN EXPERIENCE LEVEL ===")

print(
    (
        pd.crosstab(
            df["Experience_Category"],
            df["Workout_Frequency (days/week)"],
            normalize="index"
        ) * 100
    ).round(2)
)

# C. Statistik durasi latihan
print("\n=== STATISTIK DURASI LATIHAN ===")

print(
    df.groupby("Experience_Category")[
        "Session_Duration (hours)"
    ].describe().round(2)
)


# ==========================================
# 4. MENENTUKAN FITUR DAN TARGET
# ==========================================

features = [
    "Age",
    "Gender",
    "BMI",
    "Resting_BPM",
    "Workout_Frequency (days/week)",
    "Session_Duration (hours)",
    "Workout_Type"
]

X = df[features]
y = df["Experience_Level"]


# ==========================================
# 5. MEMBAGI DATA TRAINING DAN TESTING
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nJumlah Data Training:", len(X_train))
print("Jumlah Data Testing:", len(X_test))


# ==========================================
# 6. MENENTUKAN FITUR NUMERIK DAN KATEGORI
# ==========================================

numeric_features = [
    "Age",
    "BMI",
    "Resting_BPM",
    "Workout_Frequency (days/week)",
    "Session_Duration (hours)"
]

categorical_features = [
    "Gender",
    "Workout_Type"
]


# ==========================================
# 7. PREPROCESSING DATA
# ==========================================

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ]
)


# ==========================================
# 8. MEMBANDINGKAN NILAI K
# ==========================================

k_values = [3, 5, 7, 9, 11]

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

hasil_k = {}

print("\n=== PERBANDINGAN NILAI K ===")

for k in k_values:

    model_uji = Pipeline([
        ("preprocessor", preprocessor),
        ("knn", KNeighborsClassifier(n_neighbors=k))
    ])

    scores = cross_val_score(
        model_uji,
        X_train,
        y_train,
        cv=cv,
        scoring="accuracy"
    )

    rata_rata = scores.mean() * 100
    hasil_k[k] = rata_rata

    print(
        f"K = {k} | "
        f"Akurasi CV = {rata_rata:.2f}%"
    )


# Menentukan K terbaik
best_k = max(hasil_k, key=hasil_k.get)

print("\nNilai K terbaik:", best_k)

print(
    "Akurasi Cross-Validation terbaik:",
    round(hasil_k[best_k], 2),
    "%"
)


# ==========================================
# 9. MELATIH MODEL DENGAN K TERBAIK
# ==========================================

model = Pipeline([
    ("preprocessor", preprocessor),
    ("knn", KNeighborsClassifier(n_neighbors=best_k))
])

model.fit(X_train, y_train)

print("\nModel KNN berhasil dilatih!")
print("Menggunakan nilai K =", best_k)


# ==========================================
# 10. PENGUJIAN MODEL
# ==========================================

y_pred = model.predict(X_test)

# ==========================================
# 10A. MENGHITUNG BASELINE
# ==========================================

# Baseline menggunakan kelas mayoritas dari data training
baseline_model = DummyClassifier(strategy="most_frequent")
baseline_model.fit(X_train, y_train)

baseline_pred = baseline_model.predict(X_test)
baseline_accuracy = accuracy_score(y_test, baseline_pred)

print("\n=== HASIL BASELINE ===")
print("Baseline Accuracy:", round(baseline_accuracy * 100, 2), "%")


# ==========================================
# 11. EVALUASI AKURASI MODEL
# ==========================================

akurasi = accuracy_score(y_test, y_pred)

print("\n=== HASIL EVALUASI MODEL ===")

print("Nilai K:", best_k)

print("Akurasi Model:", round(akurasi * 100, 2), "%")


# ==========================================
# 12. CLASSIFICATION REPORT
# ==========================================

print("\n=== CLASSIFICATION REPORT ===")

print(classification_report(
    y_test,
    y_pred,
    labels=[1, 2, 3],
    target_names=[
        "Beginner",
        "Intermediate",
        "Advanced"
    ],
    digits=4,
    zero_division=0
))


# ==========================================
# 13. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=[1, 2, 3]
)

print("\n=== CONFUSION MATRIX ===")
print(cm)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Beginner", "Intermediate", "Advanced"],
    yticklabels=["Beginner", "Intermediate", "Advanced"]
)

plt.title("Confusion Matrix - KNN")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.tight_layout()
plt.show()


# ==========================================
# 14. ANALISIS PENGARUH FITUR INPUT
# ==========================================

hasil_importance = permutation_importance(
    model,
    X_test,
    y_test,
    n_repeats=20,
    random_state=42,
    scoring="accuracy"
)

tabel_importance = pd.DataFrame({
    "Fitur": X_test.columns,
    "Pengaruh": hasil_importance.importances_mean * 100,
    "Standar Deviasi": hasil_importance.importances_std * 100
})

tabel_importance = tabel_importance.sort_values(
    by="Pengaruh",
    ascending=False
)

print("\n=== ANALISIS PENGARUH FITUR ===")
print(tabel_importance.to_string(index=False))

plt.figure(figsize=(9, 6))

plt.barh(
    tabel_importance["Fitur"],
    tabel_importance["Pengaruh"]
)

plt.xlabel("Penurunan Akurasi (%)")
plt.ylabel("Fitur Input")
plt.title("Permutation Feature Importance - KNN")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()


# ==========================================
# 15. INPUT DAN VALIDASI DATA PENGGUNA
# ==========================================

print("\n=== INPUT DATA PENGGUNA ===")

try:
    age = int(input("Umur (18-59): "))

    gender_input = input(
        "Gender (Male/Female): "
    ).strip().lower()

    gender_mapping = {
        "male": "Male",
        "female": "Female"
    }

    if gender_input not in gender_mapping:
        raise ValueError("Gender harus Male atau Female.")

    gender = gender_mapping[gender_input]

    bmi = float(input("BMI (12.32-49.84): "))

    resting_bpm = int(input("Resting BPM (50-74): "))

    frequency = float(
        input("Workout Frequency (2-5 hari/minggu): ")
    )

    duration = float(
        input("Session Duration (0.5-2 jam): ")
    )

    workout_input = input(
        "Workout Type (Cardio/Strength/Yoga/HIIT): "
    ).strip().lower()

    workout_mapping = {
        "cardio": "Cardio",
        "strength": "Strength",
        "yoga": "Yoga",
        "hiit": "HIIT"
    }

    if workout_input not in workout_mapping:
        raise ValueError(
            "Workout Type harus Cardio, Strength, Yoga, atau HIIT."
        )

    workout = workout_mapping[workout_input]

    # Validasi rentang berdasarkan dataset
    if not 18 <= age <= 59:
        raise ValueError("Umur harus antara 18 sampai 59.")

    if not 12.32 <= bmi <= 49.84:
        raise ValueError("BMI berada di luar rentang dataset.")

    if not 50 <= resting_bpm <= 74:
        raise ValueError("Resting BPM harus antara 50 sampai 74.")

    if not 2 <= frequency <= 5:
        raise ValueError("Frekuensi latihan harus antara 2 sampai 5.")

    if not 0.5 <= duration <= 2:
        raise ValueError("Durasi latihan harus antara 0.5 sampai 2 jam.")


    # ==========================================
    # 16. MENYUSUN DATA PENGGUNA
    # ==========================================

    data_pengguna = pd.DataFrame([{
        "Age": age,
        "Gender": gender,
        "BMI": bmi,
        "Resting_BPM": resting_bpm,
        "Workout_Frequency (days/week)": frequency,
        "Session_Duration (hours)": duration,
        "Workout_Type": workout
    }])


    # ==========================================
    # 17. MELAKUKAN PREDIKSI
    # ==========================================

    hasil_prediksi = model.predict(data_pengguna)[0]

    print("\n=== HASIL KLASIFIKASI ===")

    print(
        "Tingkat Pengalaman Latihan:",
        kategori[hasil_prediksi]
    )


    # ==========================================
    # 18. PROPORSI VOTING TETANGGA
    # ==========================================

    probabilitas = model.predict_proba(data_pengguna)[0]

    print(f"\nProporsi Voting {best_k} Tetangga:")

    for kelas, nilai in zip(model.classes_, probabilitas):

        print(
            kategori[kelas],
            ":",
            round(nilai * 100, 2),
            "%"
        )

except ValueError as error:

    print("\nInput tidak valid:", error)
