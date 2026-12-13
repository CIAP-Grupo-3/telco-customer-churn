# Predicción de Fuga de Clientes (Telco Churn)

Proyecto de Machine Learning orientado a predecir la fuga de clientes (*churn*) en una empresa de telecomunicaciones, priorizando la identificación temprana de clientes de alto riesgo para campañas de retención.

## Resumen de resultados

El modelo ganador fue **XGBoost afinado con 17 variables seleccionadas**, optimizado con Optuna bajo validación cruzada repetida (25 *folds*). Superó a la línea base de 19 variables en los 25/25 *folds*, logrando un salto de **+0.0830 en PR-AUC de validación** con una brecha train-val controlada (`0.0391`).

### Comparativa de modelos (Validación)

| Modelo | Variables | PR-AUC Train | PR-AUC Val | Brecha | Dif. vs. base | Folds ganados |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Línea base (CatBoost ref.) | 19 | 0.7141 | 0.6696 | 0.0444 | 0.0000 | 0/25 |
| Ampliado filtrado (CatBoost ref.) | 32 | 0.8090 | 0.7529 | 0.0561 | +0.0833 | 25/25 |
| Seleccionado (CatBoost ref.) | 17 | 0.7966 | 0.7516 | 0.0451 | +0.0819 | 25/25 |
| **XGBoost afinado (Ganador)** | **17** | **0.7917** | **0.7526** | **0.0391** | **+0.0830** | **25/25** |
| CatBoost afinado | 17 | 0.7985 | 0.7465 | 0.0520 | +0.0769 | 25/25 |
| LightGBM afinado | 17 | 0.7911 | 0.7399 | 0.0512 | +0.0703 | 25/25 |
| Regresión logística regularizada | 17 | 0.7330 | 0.7251 | 0.0080 | +0.0554 | 25/25 |

![Comparativa de modelos](outputs/01_comparativa_modelos.png)

---

### Evaluación en conjunto de prueba (Test)

El modelo final mantiene una calibración sólida (**Brier Score = 0.1220**, **ECE = 0.0161**) y un **PR-AUC de 0.7160** en datos no vistos. Al ajustar el umbral de decisión de `0.50` a un **umbral operativo de `0.40`**, el *recall* sube de 61.2% a 72.2%, capturando 41 bajas adicionales.

| Métrica | Umbral 0.50 | Umbral operativo (0.40) |
| :--- | :---: | :---: |
| **PR-AUC** | 0.7160 | 0.7160 |
| **Brier Score** | 0.1220 | 0.1220 |
| **ECE (Calibración)** | 0.0161 | 0.0161 |
| **F1-Score** | 0.6424 | 0.6683 |
| **Precisión** | 67.6% | 62.2% |
| **Recall** | 61.2% | 72.2% |
| **% de clientes contactados** | 24.1% | 30.8% |

#### Impacto de negocio: captura por deciles de riesgo

Contactando únicamente al **20% de clientes con mayor probabilidad de fuga**, el modelo captura más de la mitad de todas las bajas reales con un *lift* de **2.70x** frente a una campaña aleatoria:

| Top de riesgo | Clientes contactados | Bajas capturadas | % de bajas capturadas | Precisión | Lift vs. azar |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **Top 10%** | 141 | 117 | 31.3% | 83.0% | 3.13x |
| **Top 20%** | 282 | 202 | 54.0% | 71.6% | 2.70x |
| **Top 30%** | 423 | 262 | 70.1% | 61.9% | 2.33x |

![Matriz de confusión](outputs/02_matriz_confusion_final.png)
![Curva ROC](outputs/03_curva_roc_final.png)

---

### Importancia de variables y análisis de sensibilidad

El análisis de ablación confirmó que la señal más fuerte proviene de los referidos y la ubicación geográfica:
* **Sin `Number of Referrals` (16 variables):** el PR-AUC de validación cae de `0.7526` a `0.7065`.
* **Sin ubicación (`Zip Code`, latitud, longitud) (14 variables):** cae a `0.7225`.
* **Sin referidos ni ubicación (13 variables):** cae a `0.6677`, volviendo al nivel de la línea base.

![Importancia de variables](outputs/04_importancia_variables.png)

---

## Estructura del repositorio

```text
.
├── data/               # Datasets originales (principal, demografía, ubicación, población, servicios y estado)
├── models/             # Pipeline entrenado y serializado (.joblib)
├── notebooks/          # Notebooks de EDA, selección de variables, entrenamiento y evaluación
├── outputs/            # Gráficos (.png) y tablas de métricas finales (.csv)
├── README.md           # Documentación del proyecto
└── requirements.txt    # Dependencias de Python
```
## Cómo reproducir el proyecto

1. Clona este repositorio:
   ```bash
   git clone [https://github.com/CIAP-Grupo-3/telco-customer-churn.git](https://github.com/CIAP-Grupo-3/telco-customer-churn.git)
   cd telco-customer-churn
   ```
2. Instala las dependencias:
   ```bash
   pip install -r requirements.txt
   ```
3. Abre y ejecuta los notebooks ubicados en `notebooks/` en orden secuencial.
