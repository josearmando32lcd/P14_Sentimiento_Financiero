# P14 — Sentimiento financiero dirigido
César Castillo Tapia, Giovanni Jiménez García y Jose Armando Gutierrez Morales. IPN UPIIT Tlaxcala.

## Resultados históricos
F1 macro en prueba: TF-IDF + RL 0.5042, BETO 0.6430, Qwen 0.2396.
Los CSV agregados y figuras proceden del respaldo original. La revisión humana de los errores sigue pendiente.

## Ejecución
1. Python 3.11 y GPU recomendada. `python -m pip install -r requirements.txt`.
2. Preparar datos según `data/README.md`.
3. `python run_all.py` (entrena nuevamente y evalúa; ejecutar en copia separada para no sobrescribir resultados históricos).
El notebook limpio contiene los mismos bloques de experimentación. `configs/experimento.json` documenta los parámetros; el código conserva los valores originales, no lee este JSON.

## Alcance
Se retiraron instalaciones intermedias, recuperación de sesión y evaluación duplicada. No se ha ejecutado el entrenamiento completo en este entorno. Las versiones adicionales fijadas son una propuesta de entorno, no una captura verificada del entorno original. No se incluyen pesos ni datos textuales por tamaño y derechos pendientes. El análisis cualitativo histórico se conserva en el respaldo privado; no se aplica automáticamente a nuevas predicciones.
