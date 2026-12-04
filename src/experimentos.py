from pathlib import Path
import os
import pandas as pd
from IPython.display import display
os.makedirs("results", exist_ok=True)
entrenamiento = pd.read_csv("data/train.csv")
validacion = pd.read_csv("data/validation.csv")
dimensiones = ["target_sentiment", "companies_sentiment", "consumers_sentiment"]
SEMILLA = 42


# Bloque original 0
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# Bloque original 26
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)
from sklearn.pipeline import Pipeline

# Bloque original 28
modelos_base = {}
resultados_base = []
predicciones_base = {}

for dimension in dimensiones:

    # Creamos un modelo para cada dimensión
    modelo = Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            max_features=20000
        )),
        ("clasificador", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        ))
    ])

    # Entrenamiento
    modelo.fit(
        entrenamiento["text"],
        entrenamiento[dimension]
    )

    # Predicciones con los datos de validación
    pred = modelo.predict(validacion["text"])

    f1 = f1_score(
        validacion[dimension],
        pred,
        average="macro"
    )

    acc = accuracy_score(validacion[dimension], pred)

    modelos_base[dimension] = modelo
    predicciones_base[dimension] = pred

    resultados_base.append({
        "Dimension": dimension,
        "Accuracy": acc,
        "F1_macro": f1
    })

    print(dimension)
    print(f"Accuracy: {acc:.4f}")
    print(f"F1 macro: {f1:.4f}")
    print("-" * 40)

# Bloque original 30
tabla_base = pd.DataFrame(resultados_base)

display(tabla_base.round(4))

print("F1 macro promedio:",
      round(tabla_base["F1_macro"].mean(), 4))

# Bloque original 38
os.makedirs("results", exist_ok=True)

tabla_base.to_csv(
    "results/resultados_baseline.csv",
    index=False
)

print("Resultados guardados.")

# Bloque original 44
import torch

from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
    set_seed
)

set_seed(42)

print("GPU disponible:", torch.cuda.is_available())

if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))

# Bloque original 46
etiqueta_id = {
    "negative": 0,
    "neutral": 1,
    "positive": 2
}

id_etiqueta = {
    valor: clave
    for clave, valor in etiqueta_id.items()
}

def preparar_pares(datos):

    partes = []

    for dimension in dimensiones:

        parte = datos[["id", "text"]].copy()

        if dimension == "target_sentiment":
            parte["objetivo"] = (
                "Entidad objetivo: " + datos["target"]
            )

        elif dimension == "companies_sentiment":
            parte["objetivo"] = "Empresas"

        else:
            parte["objetivo"] = "Consumidores"

        parte["dimension"] = dimension
        parte["labels"] = datos[dimension].map(etiqueta_id)

        partes.append(parte)

    return pd.concat(partes, ignore_index=True)


pares_train = preparar_pares(entrenamiento)
pares_val = preparar_pares(validacion)

print("Ejemplos de entrenamiento:", len(pares_train))
print("Ejemplos de validación:", len(pares_val))

display(pares_train.head(10))

# Bloque original 48
nombre_modelo = "dccuchile/bert-base-spanish-wwm-cased"

tokenizer = AutoTokenizer.from_pretrained(nombre_modelo)

dataset_train = Dataset.from_pandas(
    pares_train, preserve_index=False
)

dataset_val = Dataset.from_pandas(
    pares_val, preserve_index=False
)

def tokenizar(datos):

    return tokenizer(
        datos["text"],
        datos["objetivo"],
        truncation=True,
        max_length=128
    )

train_tokens = dataset_train.map(
    tokenizar, batched=True
)

val_tokens = dataset_val.map(
    tokenizar, batched=True
)

collator = DataCollatorWithPadding(tokenizer=tokenizer)

# Bloque original 50
modelo_beto = AutoModelForSequenceClassification.from_pretrained(
    nombre_modelo,
    num_labels=3,
    id2label=id_etiqueta,
    label2id=etiqueta_id
)

def calcular_metricas(resultado):

    logits, labels = resultado
    pred = np.argmax(logits, axis=1)

    return {
        "accuracy": accuracy_score(labels, pred),
        "f1_macro": f1_score(
            labels, pred,
            labels=[0, 1, 2],
            average="macro",
            zero_division=0
        )
    }

# Bloque original 51
configuracion = TrainingArguments(
    output_dir="modelo_beto",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    num_train_epochs=3,
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1_macro",
    greater_is_better=True,
    save_total_limit=1,
    fp16=torch.cuda.is_available(),
    seed=42,
    report_to="none"
)

trainer = Trainer(
    model=modelo_beto,
    args=configuracion,
    train_dataset=train_tokens,
    eval_dataset=val_tokens,
    processing_class=tokenizer,
    data_collator=collator,
    compute_metrics=calcular_metricas
)

# Bloque original 54
trainer.train()

# Bloque original 56
salida = trainer.predict(val_tokens)

pred_beto = np.argmax(
    salida.predictions, axis=1
)

pares_val["prediccion"] = [
    id_etiqueta[p] for p in pred_beto
]

resultados_beto = []
predicciones_beto = {}

for dimension in dimensiones:

    datos = pares_val[
        pares_val["dimension"] == dimension
    ]

    real = datos["labels"].map(id_etiqueta)
    pred = datos["prediccion"]

    predicciones_beto[dimension] = pred.to_numpy()

    resultados_beto.append({
        "Dimension": dimension,
        "Accuracy": accuracy_score(real, pred),
        "F1_macro": f1_score(
            real, pred,
            average="macro"
        )
    })

tabla_beto = pd.DataFrame(resultados_beto)

display(tabla_beto.round(4))

print("F1 macro promedio:",
      tabla_beto["F1_macro"].mean())

# Bloque original 58
comparacion = tabla_base[
    ["Dimension", "F1_macro"]
].merge(
    tabla_beto[["Dimension", "F1_macro"]],
    on="Dimension",
    suffixes=("_Base", "_BETO")
)

comparacion["Mejora"] = (
    comparacion["F1_macro_BETO"] -
    comparacion["F1_macro_Base"]
)

display(comparacion.round(4))

x = np.arange(3)
ancho = 0.35

plt.figure(figsize=(9, 5))

b1 = plt.bar(
    x - ancho/2,
    comparacion["F1_macro_Base"],
    ancho,
    label="TF-IDF + RL"
)

b2 = plt.bar(
    x + ancho/2,
    comparacion["F1_macro_BETO"],
    ancho,
    label="BETO"
)

plt.bar_label(b1, fmt="%.3f", padding=3)
plt.bar_label(b2, fmt="%.3f", padding=3)

plt.xticks(x, titulos)
plt.ylim(0, 1)
plt.ylabel("F1 macro")
plt.title("Comparación de modelos")
plt.legend()
plt.grid(axis="y", alpha=0.2)

plt.tight_layout()
plt.savefig("comparacion_beto.png", dpi=300)
plt.show()

# Bloque original 59
tabla_beto.to_csv(
    "results/resultados_beto.csv",
    index=False
)

comparacion.to_csv(
    "results/comparacion_modelos.csv",
    index=False
)

trainer.save_model("results/beto_entrenado")
tokenizer.save_pretrained("results/beto_entrenado")

print("Modelo y resultados guardados.")

# Bloque original 61
import gc

# Liberamos la memoria utilizada por BETO
del trainer
del modelo_beto

gc.collect()
torch.cuda.empty_cache()

print("Memoria liberada")

# Bloque original 65
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm.auto import tqdm

nombre_qwen = "Qwen/Qwen2.5-0.5B-Instruct"

# Cargamos el tokenizador
tokenizer_qwen = AutoTokenizer.from_pretrained(nombre_qwen)
tokenizer_qwen.padding_side = "left"

if tokenizer_qwen.pad_token is None:
    tokenizer_qwen.pad_token = tokenizer_qwen.eos_token

# Cargamos Qwen
dispositivo = "cuda" if torch.cuda.is_available() else "cpu"

modelo_qwen = AutoModelForCausalLM.from_pretrained(
    nombre_qwen,
    torch_dtype=torch.float16 if dispositivo == "cuda"
    else torch.float32
)

modelo_qwen = modelo_qwen.to(dispositivo)
modelo_qwen.eval()

print("Modelo cargado correctamente")
print("Dispositivo:", dispositivo)

# Bloque original 67
def crear_prompt(texto, objetivo):

    return f"""
Clasifica el sentimiento del siguiente titular financiero
desde la perspectiva del objetivo indicado.

Titular: {texto}
Objetivo: {objetivo}

Responde solamente con una de estas etiquetas:
positive, negative o neutral.
""".strip()

# Bloque original 69
import re

def predecir_qwen(datos, batch_size=16):

    predicciones = []
    respuestas = []

    for inicio in tqdm(range(0, len(datos), batch_size)):

        lote = datos.iloc[inicio:inicio + batch_size]
        prompts = []

        # Preparamos las instrucciones de cada ejemplo
        for _, fila in lote.iterrows():

            mensajes = [
                {
                    "role": "user",
                    "content": crear_prompt(
                        fila["text"],
                        fila["objetivo"]
                    )
                }
            ]

            prompt = tokenizer_qwen.apply_chat_template(
                mensajes,
                tokenize=False,
                add_generation_prompt=True
            )

            prompts.append(prompt)

        entradas = tokenizer_qwen(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512
        ).to(modelo_qwen.device)

        # Generamos las respuestas
        with torch.inference_mode():

            salidas = modelo_qwen.generate(
                **entradas,
                max_new_tokens=8,
                do_sample=False,
                pad_token_id=tokenizer_qwen.eos_token_id
            )

        nuevos_tokens = salidas[
            :, entradas["input_ids"].shape[1]:
        ]

        textos = tokenizer_qwen.batch_decode(
            nuevos_tokens,
            skip_special_tokens=True
        )

        # Extraemos la etiqueta de cada respuesta
        for respuesta in textos:

            respuestas.append(respuesta)

            coincidencias = re.findall(
                r"\b(positive|negative|neutral)\b",
                respuesta.lower()
            )

            if len(set(coincidencias)) == 1:
                predicciones.append(coincidencias[0])
            else:
                predicciones.append("invalid")

    return predicciones, respuestas

# Bloque original 73
pred_qwen, respuestas_qwen = predecir_qwen(
    pares_val,
    batch_size=16
)

pares_qwen = pares_val.copy()

pares_qwen["prediccion"] = pred_qwen
pares_qwen["respuesta"] = respuestas_qwen
pares_qwen["real"] = pares_qwen["labels"].map(id_etiqueta)

print("Predicciones realizadas:", len(pred_qwen))
print("Respuestas inválidas:", pred_qwen.count("invalid"))

display(pares_qwen.head())

# Bloque original 75
resultados_qwen = []
predicciones_qwen = {}

for dimension in dimensiones:

    datos = pares_qwen[
        pares_qwen["dimension"] == dimension
    ]

    real = datos["real"]
    pred = datos["prediccion"]

    predicciones_qwen[dimension] = pred.to_numpy()

    resultados_qwen.append({
        "Dimension": dimension,
        "Accuracy": accuracy_score(real, pred),
        "F1_macro": f1_score(
            real,
            pred,
            labels=["negative", "neutral", "positive"],
            average="macro",
            zero_division=0
        ),
        "Invalidas": (pred == "invalid").sum()
    })

tabla_qwen = pd.DataFrame(resultados_qwen)

display(tabla_qwen.round(4))

print("F1 macro promedio:",
      round(tabla_qwen["F1_macro"].mean(), 4))

# Bloque original 77
tabla_comparativa = pd.DataFrame({
    "Dimension": dimensiones,
    "TF-IDF + RL": tabla_base.set_index("Dimension")
        .loc[dimensiones, "F1_macro"].values,
    "BETO": tabla_beto.set_index("Dimension")
        .loc[dimensiones, "F1_macro"].values,
    "Qwen": tabla_qwen.set_index("Dimension")
        .loc[dimensiones, "F1_macro"].values
})

display(tabla_comparativa.round(4))

promedios = tabla_comparativa.drop(
    columns="Dimension"
).mean()

print("\nF1 macro promedio por modelo:")
print(promedios.round(4))

# Bloque original 79
x = np.arange(3)
ancho = 0.25

plt.figure(figsize=(11, 6))

b1 = plt.bar(
    x - ancho,
    tabla_comparativa["TF-IDF + RL"],
    ancho,
    label="TF-IDF + RL",
    color="steelblue"
)

b2 = plt.bar(
    x,
    tabla_comparativa["BETO"],
    ancho,
    label="BETO",
    color="seagreen"
)

b3 = plt.bar(
    x + ancho,
    tabla_comparativa["Qwen"],
    ancho,
    label="Qwen",
    color="darkorange"
)

for barras in [b1, b2, b3]:
    plt.bar_label(barras, fmt="%.3f", padding=3)

plt.xticks(x, [
    "Entidad objetivo",
    "Empresas",
    "Consumidores"
])

plt.ylim(0, 1)
plt.ylabel("F1 macro")
plt.title("Comparación de modelos de sentimiento financiero")
plt.legend()
plt.grid(axis="y", alpha=0.2)

plt.tight_layout()
plt.savefig("comparacion_tres_modelos.png", dpi=300)
plt.show()

# Bloque original 80
# Guardamos los resultados y las respuestas del LLM

os.makedirs("results", exist_ok=True)

tabla_qwen.to_csv(
    "results/resultados_qwen.csv",
    index=False
)

pares_qwen.to_csv(
    "results/predicciones_qwen.csv",
    index=False
)

tabla_comparativa.to_csv(
    "results/comparacion_tres_modelos.csv",
    index=False
)

print("Resultados guardados correctamente")

# Bloque original 83
# Distribución de las clases predichas por Qwen

distribucion_qwen = pd.crosstab(
    pares_qwen["dimension"],
    pares_qwen["prediccion"]
)

display(distribucion_qwen)

distribucion_qwen.plot(
    kind="bar",
    figsize=(10, 5),
    color=["indianred", "gray", "seagreen"]
)

plt.title("Distribución de predicciones de Qwen")
plt.xlabel("Dimensión")
plt.ylabel("Cantidad de predicciones")
plt.xticks(rotation=0)
plt.legend(title="Sentimiento")
plt.tight_layout()

plt.savefig("distribucion_qwen.png", dpi=300)
plt.show()

# Bloque original 85
import gc

del modelo_qwen

gc.collect()
torch.cuda.empty_cache()

print("Memoria liberada")

# Bloque original 86
entrenamiento = pd.read_csv("data/train.csv")
validacion = pd.read_csv("data/validation.csv")

SEMILLA = 42

pares_train_sin = preparar_pares(entrenamiento)
pares_val_sin = preparar_pares(validacion)

# Quitamos el nombre de la entidad específica
for datos in [pares_train_sin, pares_val_sin]:

    datos.loc[
        datos["dimension"] == "target_sentiment",
        "objetivo"
    ] = "Entidad objetivo"

display(pares_val_sin.head())

print("Entrenamiento:", len(pares_train_sin))
print("Validación:", len(pares_val_sin))

# Bloque original 90
from datasets import Dataset

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
    set_seed
)

set_seed(SEMILLA)

nombre_modelo = "dccuchile/bert-base-spanish-wwm-cased"

tokenizer = AutoTokenizer.from_pretrained(nombre_modelo)

dataset_train_sin = Dataset.from_pandas(
    pares_train_sin,
    preserve_index=False
)

dataset_val_sin = Dataset.from_pandas(
    pares_val_sin,
    preserve_index=False
)

def tokenizar_sin(datos):

    return tokenizer(
        datos["text"],
        datos["objetivo"],
        truncation=True,
        max_length=128
    )

train_tokens_sin = dataset_train_sin.map(
    tokenizar_sin,
    batched=True
)

val_tokens_sin = dataset_val_sin.map(
    tokenizar_sin,
    batched=True
)

collator = DataCollatorWithPadding(tokenizer=tokenizer)

# Bloque original 92
set_seed(SEMILLA)

modelo_beto_sin = AutoModelForSequenceClassification.from_pretrained(
    nombre_modelo,
    num_labels=3,
    id2label=id_etiqueta,
    label2id=etiqueta_id
)

def calcular_metricas(resultado):

    logits, reales = resultado
    pred = np.argmax(logits, axis=1)

    return {
        "accuracy": accuracy_score(reales, pred),
        "f1_macro": f1_score(
            reales,
            pred,
            labels=[0, 1, 2],
            average="macro",
            zero_division=0
        )
    }

configuracion_sin = TrainingArguments(
    output_dir="modelo_beto_sin",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    num_train_epochs=3,
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1_macro",
    greater_is_better=True,
    save_total_limit=1,
    fp16=torch.cuda.is_available(),
    seed=SEMILLA,
    report_to="none"
)

trainer_sin = Trainer(
    model=modelo_beto_sin,
    args=configuracion_sin,
    train_dataset=train_tokens_sin,
    eval_dataset=val_tokens_sin,
    processing_class=tokenizer,
    data_collator=collator,
    compute_metrics=calcular_metricas
)

# Bloque original 93
# Entrenamiento del modelo sin entidad
trainer_sin.train()

# Bloque original 95
salida_sin = trainer_sin.predict(val_tokens_sin)

pred_sin = np.argmax(
    salida_sin.predictions,
    axis=1
)

pares_val_sin["prediccion"] = [
    id_etiqueta[i] for i in pred_sin
]

pares_val_sin["real"] = pares_val_sin["labels"].map(
    id_etiqueta
)

resultados_sin = []
predicciones_sin = {}

for dimension in dimensiones:

    datos = pares_val_sin[
        pares_val_sin["dimension"] == dimension
    ]

    real = datos["real"]
    pred = datos["prediccion"]

    predicciones_sin[dimension] = pred.to_numpy()

    resultados_sin.append({
        "Dimension": dimension,
        "Accuracy": accuracy_score(real, pred),
        "F1_macro": f1_score(
            real,
            pred,
            labels=["negative", "neutral", "positive"],
            average="macro",
            zero_division=0
        )
    })

tabla_sin = pd.DataFrame(resultados_sin)

display(tabla_sin.round(4))

print("F1 macro promedio:",
      round(tabla_sin["F1_macro"].mean(), 4))

# Bloque original 97
tabla_ablacion = pd.DataFrame({
    "Dimension": dimensiones,

    "Con entidad": tabla_beto.set_index("Dimension")
        .loc[dimensiones, "F1_macro"].values,

    "Sin entidad": tabla_sin.set_index("Dimension")
        .loc[dimensiones, "F1_macro"].values
})

tabla_ablacion["Diferencia"] = (
    tabla_ablacion["Con entidad"] -
    tabla_ablacion["Sin entidad"]
)

display(tabla_ablacion.round(4))

print("\nPromedios:")
print(tabla_ablacion.drop(columns="Dimension").mean())

# Bloque original 98
x = np.arange(3)
ancho = 0.35

plt.figure(figsize=(10, 5))

b1 = plt.bar(
    x - ancho/2,
    tabla_ablacion["Con entidad"],
    ancho,
    label="Con entidad",
    color="seagreen"
)

b2 = plt.bar(
    x + ancho/2,
    tabla_ablacion["Sin entidad"],
    ancho,
    label="Sin entidad",
    color="steelblue"
)

plt.bar_label(b1, fmt="%.3f", padding=3)
plt.bar_label(b2, fmt="%.3f", padding=3)

plt.xticks(x, [
    "Entidad objetivo",
    "Empresas",
    "Consumidores"
])

plt.ylim(0, 1)
plt.ylabel("F1 macro")
plt.title("Experimento de ablación de BETO")
plt.legend()
plt.grid(axis="y", alpha=0.2)

plt.tight_layout()
plt.savefig("comparacion_ablacion.png", dpi=300)
plt.show()

# Bloque original 99
# Guardamos los resultados del experimento

os.makedirs("results", exist_ok=True)

tabla_sin.to_csv(
    "results/resultados_beto_sin.csv",
    index=False
)

tabla_ablacion.to_csv(
    "results/resultados_ablacion.csv",
    index=False
)

pares_val_sin.to_csv(
    "results/predicciones_beto_sin.csv",
    index=False
)

trainer_sin.save_model("results/beto_sin_entidad")
tokenizer.save_pretrained("results/beto_sin_entidad")

print("Experimento guardado correctamente")

# Bloque original 102
import gc
import torch
import numpy as np
import pandas as pd

# Liberamos la memoria del modelo de ablación
del trainer_sin
del modelo_beto_sin

gc.collect()
torch.cuda.empty_cache()

pares_val = preparar_pares(validacion)

tokenizer = AutoTokenizer.from_pretrained(
    "results/beto_entrenado"
)

modelo_original = AutoModelForSequenceClassification.from_pretrained(
    "results/beto_entrenado"
)

dispositivo = "cuda" if torch.cuda.is_available() else "cpu"

modelo_original.to(dispositivo)
modelo_original.eval()

print("Modelo original recuperado")

# Bloque original 103
from tqdm.auto import tqdm

def predecir_beto(modelo, datos, tokenizador, batch=32):

    predicciones = []

    modelo.eval()

    for inicio in tqdm(range(0, len(datos), batch)):

        lote = datos.iloc[inicio:inicio + batch]

        entradas = tokenizador(
            lote["text"].tolist(),
            lote["objetivo"].tolist(),
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt"
        ).to(dispositivo)

        with torch.inference_mode():
            salida = modelo(**entradas)
            pred = salida.logits.argmax(dim=1)

        predicciones.extend(pred.cpu().tolist())

    # Corregido: Mapear 'predicciones' en lugar de 'pred', usando enteros estándar de Python
    return [id_etiqueta[i] for i in predicciones]


pares_val["prediccion"] = predecir_beto(
    modelo_original,
    pares_val,
    tokenizer
)

pares_val["real"] = pares_val["labels"].map(id_etiqueta)

pares_val.to_csv(
    "results/predicciones_beto.csv",
    index=False
)

print("Predicciones recuperadas:", len(pares_val))

# Bloque original 104
resultados = []

for dimension in dimensiones:

    datos = pares_val[
        pares_val["dimension"] == dimension
    ]

    resultados.append({
        "Dimension": dimension,
        "Accuracy": accuracy_score(
            datos["real"], datos["prediccion"]
        ),
        "F1_macro": f1_score(
            datos["real"],
            datos["prediccion"],
            labels=list(etiqueta_id),
            average="macro",
            zero_division=0
        )
    })

tabla_beto = pd.DataFrame(resultados)

display(tabla_beto.round(4))

print("F1 promedio:", tabla_beto["F1_macro"].mean())
tabla_beto.to_csv("results/resultados_beto.csv", index=False)


# Bloque original 105
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

entrenamiento = pd.read_csv("data/train.csv")

modelos_base = {}
predicciones_base = {}

for dimension in dimensiones:

    modelo = Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            max_features=20000
        )),
        ("rl", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        ))
    ])

    modelo.fit(
        entrenamiento["text"],
        entrenamiento[dimension]
    )

    modelos_base[dimension] = modelo

    predicciones_base[dimension] = modelo.predict(
        validacion["text"]
    )

print("Predicciones del baseline recuperadas")

# Bloque original 106
pares_sin = pd.read_csv(
    "results/predicciones_beto_sin.csv"
)

datos_estadisticos = validacion[
    ["id", "text"] + dimensiones
].copy()

for dimension in dimensiones:

    con = pares_val[
        pares_val["dimension"] == dimension
    ]

    sin = pares_sin[
        pares_sin["dimension"] == dimension
    ]

    assert con["id"].tolist() == validacion["id"].tolist()
    assert sin["id"].tolist() == validacion["id"].tolist()

    datos_estadisticos[dimension + "_beto"] = (
        con["prediccion"].to_numpy()
    )

    datos_estadisticos[dimension + "_sin"] = (
        sin["prediccion"].to_numpy()
    )

    datos_estadisticos[dimension + "_base"] = (
        predicciones_base[dimension]
    )

display(datos_estadisticos.head())

# Bloque original 107
def f1_promedio(real, pred):

    valores = []

    for j in range(3):

        valores.append(
            f1_score(
                real[:, j],
                pred[:, j],
                labels=[0, 1, 2],
                average="macro",
                zero_division=0
            )
        )

    return np.mean(valores)


def comparar_modelos(modelo_a, modelo_b, B=3000):

    rng = np.random.default_rng(42)

    real = datos_estadisticos[dimensiones].replace(
        etiqueta_id
    ).to_numpy(dtype=int)

    pred_a = datos_estadisticos[
        [d + "_" + modelo_a for d in dimensiones]
    ].replace(etiqueta_id).to_numpy(dtype=int)

    pred_b = datos_estadisticos[
        [d + "_" + modelo_b for d in dimensiones]
    ].replace(etiqueta_id).to_numpy(dtype=int)

    # Agrupamos los registros por titular normalizado
    textos = (
        datos_estadisticos["text"]
        .str.lower()
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
    )

    grupos = list(
        datos_estadisticos.groupby(textos).indices.values()
    )

    diferencia = (
        f1_promedio(real, pred_a) -
        f1_promedio(real, pred_b)
    )

    diferencias = []
    permutaciones = []

    for _ in tqdm(range(B)):

        # Bootstrap por grupos
        seleccion = rng.integers(
            0, len(grupos), len(grupos)
        )

        indices = np.concatenate(
            [grupos[i] for i in seleccion]
        )

        diferencias.append(
            f1_promedio(real[indices], pred_a[indices]) -
            f1_promedio(real[indices], pred_b[indices])
        )

        # Permutación pareada por titular
        mascara = np.zeros(len(real), dtype=bool)

        intercambiar = rng.random(len(grupos)) < 0.5

        for i in np.flatnonzero(intercambiar):
            mascara[grupos[i]] = True

        a = np.where(mascara[:, None], pred_b, pred_a)
        b = np.where(mascara[:, None], pred_a, pred_b)

        permutaciones.append(
            f1_promedio(real, a) -
            f1_promedio(real, b)
        )

    inferior, superior = np.percentile(
        diferencias, [2.5, 97.5]
    )

    p = (
        1 + np.sum(
            np.abs(permutaciones) >= abs(diferencia)
        )
    ) / (B + 1)

    return {
        "Comparacion": modelo_a + " vs " + modelo_b,
        "Diferencia": diferencia,
        "IC_inferior": inferior,
        "IC_superior": superior,
        "p_valor": p
    }

# Bloque original 108
prueba_baseline = comparar_modelos(
    "beto", "base", B=3000
)

prueba_ablacion = comparar_modelos(
    "beto", "sin", B=3000
)

tabla_estadistica = pd.DataFrame([
    prueba_baseline,
    prueba_ablacion
])

# Corrección por las dos comparaciones realizadas
tabla_estadistica["p_ajustado"] = (
    tabla_estadistica["p_valor"] * 2
).clip(upper=1)

tabla_estadistica["Significativa"] = (
    tabla_estadistica["p_ajustado"] < 0.05
)

display(tabla_estadistica.round(5))

tabla_estadistica.to_csv(
    "results/pruebas_estadisticas.csv",
    index=False
)

# Bloque original 109
plt.figure(figsize=(9, 4))

for i, fila in tabla_estadistica.iterrows():

    diferencia = fila["Diferencia"]

    plt.errorbar(
        diferencia,
        i,
        xerr=[[
            diferencia - fila["IC_inferior"]
        ], [
            fila["IC_superior"] - diferencia
        ]],
        fmt="o",
        capsize=6
    )

plt.axvline(0, color="red", linestyle="--")

plt.yticks(
    [0, 1],
    ["BETO vs Baseline", "BETO vs Sin entidad"]
)

plt.xlabel("Diferencia de F1 macro")
plt.title("Intervalos de confianza del 95 %")
plt.grid(axis="x", alpha=0.3)

plt.tight_layout()
plt.savefig("intervalos_confianza.png", dpi=300)
plt.show()

# Bloque original 112
# Recuperamos el conjunto de prueba
prueba = pd.read_csv("data/test.csv")

pares_test = preparar_pares(prueba)

print("Titulares y entidades:", len(prueba))
print("Pares de evaluación:", len(pares_test))

display(prueba.head())

# Bloque original 113
# Evaluación del modelo base

resultados_test = []
predicciones_test_base = {}

for dimension in dimensiones:

    real = prueba[dimension]

    pred = modelos_base[dimension].predict(
        prueba["text"]
    )

    predicciones_test_base[dimension] = pred

    resultados_test.append({
        "Modelo": "TF-IDF + RL",
        "Dimension": dimension,
        "Accuracy": accuracy_score(real, pred),
        "F1_macro": f1_score(
            real,
            pred,
            labels=list(etiqueta_id),
            average="macro",
            zero_division=0
        )
    })

display(pd.DataFrame(resultados_test).round(4))

# Bloque original 114
# Evaluación de BETO

pares_test["prediccion"] = predecir_beto(
    modelo_original,
    pares_test,
    tokenizer
)

pares_test["real"] = pares_test["labels"].map(
    id_etiqueta
)

for dimension in dimensiones:

    datos = pares_test[
        pares_test["dimension"] == dimension
    ]

    resultados_test.append({
        "Modelo": "BETO",
        "Dimension": dimension,
        "Accuracy": accuracy_score(
            datos["real"], datos["prediccion"]
        ),
        "F1_macro": f1_score(
            datos["real"],
            datos["prediccion"],
            labels=list(etiqueta_id),
            average="macro",
            zero_division=0
        )
    })

pares_test.to_csv(
    "results/predicciones_test_beto.csv",
    index=False
)

display(pd.DataFrame(resultados_test).round(4))

# Bloque original 116
import gc
from transformers import AutoModelForCausalLM

del modelo_original

gc.collect()
torch.cuda.empty_cache()

nombre_qwen = "Qwen/Qwen2.5-0.5B-Instruct"

tokenizer_qwen = AutoTokenizer.from_pretrained(
    nombre_qwen
)

tokenizer_qwen.padding_side = "left"

if tokenizer_qwen.pad_token is None:
    tokenizer_qwen.pad_token = tokenizer_qwen.eos_token

modelo_qwen = AutoModelForCausalLM.from_pretrained(
    nombre_qwen,
    torch_dtype=torch.float16 if torch.cuda.is_available()
    else torch.float32
)

modelo_qwen.to(dispositivo)
modelo_qwen.eval()

print("Qwen recuperado correctamente")

# Bloque original 117
import re
from tqdm.auto import tqdm

def crear_prompt(texto, objetivo):

    return f"""
Clasifica el sentimiento del siguiente titular financiero
desde la perspectiva del objetivo indicado.

Titular: {texto}
Objetivo: {objetivo}

Responde solamente con una de estas etiquetas:
positive, negative o neutral.
""".strip()


def predecir_qwen(datos, batch_size=16):

    predicciones = []
    respuestas = []

    for inicio in tqdm(range(0, len(datos), batch_size)):

        lote = datos.iloc[inicio:inicio + batch_size]
        prompts = []

        for _, fila in lote.iterrows():

            mensajes = [{
                "role": "user",
                "content": crear_prompt(
                    fila["text"],
                    fila["objetivo"]
                )
            }]

            prompt = tokenizer_qwen.apply_chat_template(
                mensajes,
                tokenize=False,
                add_generation_prompt=True
            )

            prompts.append(prompt)

        entradas = tokenizer_qwen(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512
        ).to(modelo_qwen.device)

        with torch.inference_mode():

            salidas = modelo_qwen.generate(
                **entradas,
                max_new_tokens=8,
                do_sample=False,
                pad_token_id=tokenizer_qwen.eos_token_id
            )

        nuevos_tokens = salidas[
            :, entradas["input_ids"].shape[1]:
        ]

        textos = tokenizer_qwen.batch_decode(
            nuevos_tokens,
            skip_special_tokens=True
        )

        for respuesta in textos:

            respuestas.append(respuesta)

            coincidencias = re.findall(
                r"\b(positive|negative|neutral)\b",
                respuesta.lower()
            )

            if len(set(coincidencias)) == 1:
                predicciones.append(coincidencias[0])
            else:
                predicciones.append("invalid")

    return predicciones, respuestas

# Bloque original 118
# Evaluación final de Qwen

pares_test_qwen = preparar_pares(prueba)

pred_qwen_test, respuestas_test = predecir_qwen(
    pares_test_qwen,
    batch_size=16
)

pares_test_qwen["prediccion"] = pred_qwen_test
pares_test_qwen["respuesta"] = respuestas_test

pares_test_qwen["real"] = pares_test_qwen[
    "labels"
].map(id_etiqueta)

for dimension in dimensiones:

    datos = pares_test_qwen[
        pares_test_qwen["dimension"] == dimension
    ]

    resultados_test.append({
        "Modelo": "Qwen",
        "Dimension": dimension,
        "Accuracy": accuracy_score(
            datos["real"], datos["prediccion"]
        ),
        "F1_macro": f1_score(
            datos["real"],
            datos["prediccion"],
            labels=list(etiqueta_id),
            average="macro",
            zero_division=0
        )
    })

pares_test_qwen.to_csv(
    "results/predicciones_test_qwen.csv",
    index=False
)

print("Respuestas inválidas:",
      pred_qwen_test.count("invalid"))

# Bloque original 120
tabla_test = pd.DataFrame(resultados_test)

display(tabla_test.round(4))

resumen_test = tabla_test.groupby("Modelo")[
    ["Accuracy", "F1_macro"]
].mean().sort_values(
    "F1_macro",
    ascending=False
)

print("\nResultados promedio en test:")
display(resumen_test.round(4))

tabla_test.to_csv(
    "results/resultados_finales_test.csv",
    index=False
)

resumen_test.to_csv(
    "results/resumen_final_test.csv"
)

# Bloque original 121
# Comparación gráfica de los resultados finales

# Corregido: Eliminar registros duplicados causados por la doble ejecución del bloque de BETO
tabla_test_limpia = tabla_test.drop_duplicates(subset=["Dimension", "Modelo"])

comparacion_test = tabla_test_limpia.pivot(
    index="Dimension",
    columns="Modelo",
    values="F1_macro"
)

comparacion_test = comparacion_test.loc[
    dimensiones,
    ["TF-IDF + RL", "BETO", "Qwen"]
]

ax = comparacion_test.plot(
    kind="bar",
    figsize=(11, 6),
    color=["steelblue", "seagreen", "darkorange"]
)

for barras in ax.containers:
    ax.bar_label(barras, fmt="%.3f", padding=3)

plt.xticks(
    range(3),
    ["Entidad objetivo", "Empresas", "Consumidores"],
    rotation=0
)

plt.ylim(0, 1)
plt.ylabel("F1 macro")
plt.xlabel("")
plt.title("Resultados finales en el conjunto de prueba")
plt.grid(axis="y", alpha=0.2)
plt.tight_layout()

plt.savefig("resultados_finales_test.png", dpi=300)
plt.show()

# Bloque original 122
# Eliminamos resultados repetidos

tabla_test = tabla_test.drop_duplicates().reset_index(drop=True)

assert len(tabla_test) == 9
assert not tabla_test.duplicated(
    ["Modelo", "Dimension"]
).any()

resumen_test = tabla_test.groupby("Modelo")[
    ["Accuracy", "F1_macro"]
].mean().sort_values("F1_macro", ascending=False)

display(tabla_test.round(4))
display(resumen_test.round(4))

tabla_test.to_csv(
    "results/resultados_finales_test.csv",
    index=False
)

resumen_test.to_csv(
    "results/resumen_final_test.csv"
)

# Bloque original 125
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)

etiquetas = ["negative", "neutral", "positive"]

titulos = [
    "Entidad objetivo",
    "Empresas",
    "Consumidores"
]

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

for i, dimension in enumerate(dimensiones):

    datos = pares_test[
        pares_test["dimension"] == dimension
    ]

    matriz = confusion_matrix(
        datos["real"],
        datos["prediccion"],
        labels=etiquetas
    )

    grafica = ConfusionMatrixDisplay(
        confusion_matrix=matriz,
        display_labels=etiquetas
    )

    grafica.plot(
        ax=axes[i],
        cmap="Blues",
        colorbar=False
    )

    axes[i].set_title(titulos[i])

    pd.DataFrame(
        matriz,
        index=etiquetas,
        columns=etiquetas
    ).to_csv(
        f"results/confusion_test_{dimension}.csv"
    )

plt.suptitle("Matrices de confusión de BETO")
plt.tight_layout()
plt.savefig("matrices_finales_beto.png", dpi=300)
plt.show()

# Bloque original 126
reportes = []

for dimension in dimensiones:

    datos = pares_test[
        pares_test["dimension"] == dimension
    ]

    reporte = classification_report(
        datos["real"],
        datos["prediccion"],
        labels=etiquetas,
        output_dict=True,
        zero_division=0
    )

    tabla = pd.DataFrame(reporte).T
    tabla["Dimension"] = dimension

    reportes.append(tabla)

    print("\n", dimension)
    display(tabla.round(4))

reporte_final = pd.concat(reportes)

reporte_final.to_csv(
    "results/reporte_clasificacion_beto.csv"
)

# Bloque original 129
# Identificamos las predicciones incorrectas

errores = pares_test[
    pares_test["real"] != pares_test["prediccion"]
].copy()

print("Total de errores:", len(errores))

display(
    errores.groupby("dimension").size()
)

muestras = []

for dimension in dimensiones:

    datos = errores[
        errores["dimension"] == dimension
    ]

    muestra = datos.sample(
        n=10,
        random_state=42
    )

    muestras.append(muestra)

errores_30 = pd.concat(
    muestras,
    ignore_index=True
)

errores_30 = errores_30[
    [
        "id",
        "text",
        "objetivo",
        "dimension",
        "real",
        "prediccion"
    ]
].copy()

errores_30["tipo_error"] = ""
errores_30["observacion"] = ""

display(errores_30)

errores_30.to_csv(
    "results/analisis_30_errores.csv",
    index=False
)
errores_30.to_csv("results/errores_nueva_ejecucion.csv", index=False)
