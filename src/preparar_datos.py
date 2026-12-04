import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

train = pd.read_parquet(
    "data/raw/FinancES_train_labeled_hybrid.parquet"
)

test = pd.read_parquet(
    "data/raw/FinancES_test_labeled_hybrid.parquet"
)

print("Entrenamiento:", train.shape)
print("Prueba:", test.shape)

# Columnas necesarias para el análisis de sentimiento
columnas = [
    "id",
    "text",
    "target",
    "target_sentiment",
    "companies_sentiment",
    "consumers_sentiment"
]

df_train = train[columnas].copy()
df_test = test[columnas].copy()

print("Entrenamiento:", df_train.shape)
print("Prueba:", df_test.shape)

display(df_train.head())

dimensiones = ["target_sentiment", "companies_sentiment", "consumers_sentiment"]
correcciones = {
    "postive": "positive",
    "neutrak": "neutral"
}

for datos in [df_train, df_test]:
    for columna in dimensiones:
        datos[columna] = (
            datos[columna]
            .str.lower()
            .str.strip()
            .replace(correcciones)
        )

        assert datos[columna].isin(
            ["positive", "negative", "neutral"]
        ).all(), f"Etiqueta desconocida en {columna}"

for columna in dimensiones:
    print("\n", columna)
    print(df_train[columna].value_counts())

def normalizar_texto(serie):
    return (
        serie.str.lower()
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )

df_train["texto_normalizado"] = normalizar_texto(
    df_train["text"]
)

df_test["texto_normalizado"] = normalizar_texto(
    df_test["text"]
)

for nombre, datos in [
    ("Entrenamiento", df_train),
    ("Prueba", df_test)
]:
    repetidos = datos[
        datos.duplicated("texto_normalizado", keep=False)
    ]

    print("\n", nombre)
    print("Filas involucradas:", len(repetidos))

    display(
        repetidos.sort_values("texto_normalizado")
        .drop(columns="texto_normalizado")
        .head(20)
    )

n_train = len(df_train)
n_test = len(df_test)

claves = [
    "texto_normalizado",
    "target"
] + dimensiones

df_train = df_train.drop_duplicates(subset=claves)
df_test = df_test.drop_duplicates(subset=claves)

# Evitar titulares compartidos entre train y test
df_train = df_train[
    ~df_train["texto_normalizado"].isin(
        df_test["texto_normalizado"]
    )
].copy()

df_train = df_train.reset_index(drop=True)
df_test = df_test.reset_index(drop=True)

print("Registros eliminados de train:",
      n_train - len(df_train))

print("Registros eliminados de test:",
      n_test - len(df_test))

print("Entrenamiento limpio:", df_train.shape)
print("Prueba limpia:", df_test.shape)

comunes = set(df_train["texto_normalizado"]) & set(
    df_test["texto_normalizado"]
)

print("Titulares compartidos:", len(comunes))

assert len(comunes) == 0

from sklearn.model_selection import GroupShuffleSplit

SEMILLA = 42

division = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=SEMILLA
)

idx_train, idx_val = next(
    division.split(
        df_train,
        groups=df_train["texto_normalizado"]
    )
)

entrenamiento = df_train.iloc[idx_train].copy()
validacion = df_train.iloc[idx_val].copy()
prueba = df_test.copy()

print("Entrenamiento:", len(entrenamiento))
print("Validación:", len(validacion))
print("Prueba:", len(prueba))

assert not (
    set(entrenamiento["texto_normalizado"]) &
    set(validacion["texto_normalizado"])
)

print("\nParticiones sin titulares compartidos.")

for nombre, datos in [
    ("Entrenamiento", entrenamiento),
    ("Validación", validacion)
]:
    print("\n", nombre)

    for columna in dimensiones:
        print(columna)
        print(datos[columna].value_counts())

os.makedirs("data", exist_ok=True)

entrenamiento.to_csv(
    "data/train.csv", index=False
)

validacion.to_csv(
    "data/validation.csv", index=False
)

prueba.to_csv(
    "data/test.csv", index=False
)

print("Datos guardados correctamente.")
print(os.listdir("data"))