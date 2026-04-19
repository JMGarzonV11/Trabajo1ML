# =============================================================================
# PROYECTO: Predicción de Churn en Telecomunicaciones
# DATASET:  Telco Customer Churn (Kaggle) — 7,043 registros, 21 columnas
# SCRIPT:   01_preprocesamiento.py
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import joblib
import os
import warnings

warnings.filterwarnings("ignore")

# Estilo global para los gráficos
sns.set_theme(style="whitegrid", palette="Set2")
plt.rcParams["figure.dpi"] = 100

# Carpeta de salida
PROCESSED_DIR = "data/processed"
os.makedirs(PROCESSED_DIR, exist_ok=True)


# =============================================================================
# 1. CARGA DE DATOS
# =============================================================================
print("=" * 60)
print("1. CARGA DE DATOS")
print("=" * 60)

df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.xls")

print(f"\nShape del dataset: {df.shape}")
print(f"\nTipos de datos:\n{df.dtypes}")
print(f"\nPrimeras 5 filas:\n{df.head()}")


# =============================================================================
# 2. EDA BÁSICO
# =============================================================================
print("\n" + "=" * 60)
print("2. EDA BÁSICO")
print("=" * 60)

# Estadísticas descriptivas
print("\nEstadísticas descriptivas:")
print(df.describe(include="all"))

# Valores nulos por columna
print("\nValores nulos por columna:")
print(df.isnull().sum())

# Distribución de la variable objetivo
print("\nDistribución de Churn:")
print(df["Churn"].value_counts())
print(f"\nProporción:\n{df['Churn'].value_counts(normalize=True).round(3)}")

# ---------- Gráfico 1: Countplot de Churn ----------
fig, ax = plt.subplots(figsize=(5, 4))
sns.countplot(data=df, x="Churn", ax=ax)
ax.set_title("Distribución de Churn")
ax.set_xlabel("Churn")
ax.set_ylabel("Cantidad de clientes")
for p in ax.patches:
    ax.annotate(f"{int(p.get_height())}", (p.get_x() + p.get_width() / 2, p.get_height()),
                ha="center", va="bottom", fontsize=11)
plt.tight_layout()
plt.savefig("data/processed/fig_churn_distribucion.png")
plt.show()

# ---------- Gráfico 2: Histogramas de variables numéricas ----------
# TotalCharges aún viene como string; lo forzamos a numérico solo para el EDA visual
df_eda = df.copy()
df_eda["TotalCharges"] = pd.to_numeric(df_eda["TotalCharges"], errors="coerce")

numericas = ["tenure", "MonthlyCharges", "TotalCharges"]
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, col in zip(axes, numericas):
    sns.histplot(df_eda[col].dropna(), kde=True, ax=ax, color="steelblue")
    ax.set_title(f"Distribución de {col}")
    ax.set_xlabel(col)
plt.suptitle("Histogramas de variables numéricas", y=1.02)
plt.tight_layout()
plt.savefig("data/processed/fig_histogramas_numericas.png")
plt.show()

# ---------- Gráfico 3: Categóricas relevantes vs Churn ----------
categoricas_relevantes = [
    "Contract", "InternetService", "PaymentMethod",
    "TechSupport", "OnlineSecurity", "PaperlessBilling"
]
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
for ax, col in zip(axes.flatten(), categoricas_relevantes):
    sns.countplot(data=df, x=col, hue="Churn", ax=ax)
    ax.set_title(f"{col} vs Churn")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=15)
    ax.legend(title="Churn", loc="upper right")
plt.suptitle("Variables categóricas clave vs Churn", fontsize=13, y=1.01)
plt.tight_layout()
plt.savefig("data/processed/fig_categoricas_vs_churn.png")
plt.show()


# =============================================================================
# 3. LIMPIEZA
# =============================================================================
print("\n" + "=" * 60)
print("3. LIMPIEZA")
print("=" * 60)

# TotalCharges llega como object; los espacios en blanco son NaN reales
df["TotalCharges"] = df["TotalCharges"].replace(" ", np.nan)
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

nulos_total = df["TotalCharges"].isnull().sum()
print(f"\nNulos en TotalCharges después de conversión: {nulos_total}")

# Imputar nulos con la mediana
mediana_tc = df["TotalCharges"].median()
df["TotalCharges"].fillna(mediana_tc, inplace=True)
print(f"Imputados con mediana: {mediana_tc:.2f}")

# Eliminar customerID (identificador sin valor predictivo)
df.drop(columns=["customerID"], inplace=True)
print("\nColumna 'customerID' eliminada.")

# Verificar y eliminar duplicados
duplicados = df.duplicated().sum()
print(f"\nDuplicados encontrados: {duplicados}")
if duplicados > 0:
    df.drop_duplicates(inplace=True)
    print(f"Duplicados eliminados. Nuevo shape: {df.shape}")
else:
    print("No hay duplicados.")

print(f"\nShape final tras limpieza: {df.shape}")


# =============================================================================
# 4. PREPROCESAMIENTO
# =============================================================================
print("\n" + "=" * 60)
print("4. PREPROCESAMIENTO")
print("=" * 60)

# Codificar variable objetivo: No → 0, Yes → 1
df["Churn"] = df["Churn"].map({"No": 0, "Yes": 1})
print("\nChurn codificado: No=0, Yes=1")

# Separar features y target
X = df.drop(columns=["Churn"])
y = df["Churn"]

# Identificar columnas por tipo
cols_numericas = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
cols_categoricas = X.select_dtypes(include=["object"]).columns.tolist()

print(f"\nColumnas numéricas ({len(cols_numericas)}): {cols_numericas}")
print(f"Columnas categóricas ({len(cols_categoricas)}): {cols_categoricas}")

# --- Label Encoding para binarias (2 valores únicos) ---
le = LabelEncoder()
cols_binarias = [c for c in cols_categoricas if X[c].nunique() == 2]
cols_multicat = [c for c in cols_categoricas if X[c].nunique() > 2]

print(f"\nLabel Encoding (binarias): {cols_binarias}")
for col in cols_binarias:
    X[col] = le.fit_transform(X[col])

# --- One-Hot Encoding para categóricas con >2 categorías ---
print(f"One-Hot Encoding (multi-categoría): {cols_multicat}")
X = pd.get_dummies(X, columns=cols_multicat, drop_first=True)

# --- Escalar columnas numéricas ---
scaler = StandardScaler()
X[cols_numericas] = scaler.fit_transform(X[cols_numericas])
print(f"\nEscalado StandardScaler aplicado a: {cols_numericas}")

print(f"\nShape de X tras preprocesamiento: {X.shape}")
print(f"Shape de y: {y.shape}")


# =============================================================================
# 5. SPLIT TRAIN / TEST
# =============================================================================
print("\n" + "=" * 60)
print("5. SPLIT TRAIN / TEST")
print("=" * 60)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

print(f"\nX_train: {X_train.shape}  |  y_train: {y_train.shape}")
print(f"X_test:  {X_test.shape}  |  y_test:  {y_test.shape}")
print(f"\nProporción de Churn en train: {y_train.mean():.3f}")
print(f"Proporción de Churn en test:  {y_test.mean():.3f}")


# =============================================================================
# 6. GUARDAR ARTEFACTOS
# =============================================================================
print("\n" + "=" * 60)
print("6. GUARDAR ARTEFACTOS")
print("=" * 60)

# Guardar conjuntos como CSV
X_train.to_csv(f"{PROCESSED_DIR}/X_train.csv", index=False)
X_test.to_csv(f"{PROCESSED_DIR}/X_test.csv", index=False)
y_train.to_csv(f"{PROCESSED_DIR}/y_train.csv", index=False)
y_test.to_csv(f"{PROCESSED_DIR}/y_test.csv", index=False)

# Guardar el scaler para reutilizarlo en scripts posteriores
joblib.dump(scaler, f"{PROCESSED_DIR}/scaler.pkl")

print(f"\nArchivos guardados en '{PROCESSED_DIR}/':")
for f in os.listdir(PROCESSED_DIR):
    ruta = os.path.join(PROCESSED_DIR, f)
    print(f"  {f}  ({os.path.getsize(ruta):,} bytes)")

print("\n¡Preprocesamiento completado exitosamente!")
