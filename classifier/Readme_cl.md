# G3 — Segmentación de Clientes en Fuga mediante Clustering (`Telco Customer Churn`)

**Grupo 3 · CIAP**  
**Componente:** Aprendizaje No Supervisado (Clustering Mixto) + Explicabilidad + Integración con Dashboard  
**Archivo fuente:** `Copia_de_G3_Clustering (2).ipynb`

---

## 1. Propósito del Cuaderno y Flujo en el Dashboard

Este cuaderno implementa la segunda etapa operativa del sistema de retención de clientes de telecomunicaciones (**Telco Customer Churn**):

1. **Paso 1 — Modelo Supervisado (Clasificación):** Predice si un cliente está en riesgo de fuga (`Churn = Yes`) o si permanece (`Churn = No`). Si permanece, no requiere campaña de retención.
2. **Paso 2 — Modelo No Supervisado (este cuaderno):** Se ejecuta **estrictamente sobre los clientes fugados (`Churn == "Yes"`)** para identificar **qué arquetipo de abandono presentan** y asignar una **estrategia de retención diferenciada**.

> **¿Por qué entrenar el clustering solo con clientes fugados?**  
> Si se mezclaran clientes que permanecen con clientes que se fugan, los clústeres terminarían separando "leales vs. fugados" (tarea que ya resuelve el modelo supervisado). Al filtrar exclusivamente `Churn == "Yes"`, el algoritmo concentra toda su capacidad en descubrir **subgrupos internos de abandono** con comportamientos y causas distintas.

---

## 2. Requisitos e Instalación (Secciones 0 y 1)

### Bibliotecas utilizadas y por qué se eligió cada una

| Biblioteca | Uso en el cuaderno |
| :--- | :--- |
| `pandas`, `numpy` | Carga de archivos Excel, limpieza, estandarización de columnas y manipulación matricial. |
| `scikit-learn` | Partición estratificada (`train_test_split`), preprocesamiento (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`, `ColumnTransformer`, `Pipeline`), métricas (`silhouette_score`), clustering comparativo (`AgglomerativeClustering`), calibración (`CalibratedClassifierCV`) y árbol de reglas (`DecisionTreeClassifier`). |
| `kmodes` | Provee el algoritmo **`KPrototypes`**, necesario para agrupar **datos mixtos** (numéricos y categóricos) de forma nativa sin distorsionar las distancias. |
| `xgboost` | Entrenamiento del modelo supervisado de respaldo calibrado y del árbol explicativo para calcular probabilidades de fuga y valores SHAP cuando el cuaderno supervisado no ha corrido en la misma sesión. |
| `shap` | Cálculo de valores `TreeExplainer` para explicar qué variables empujan la fuga en cada clúster y en cada cliente individual. |
| `matplotlib`, `seaborn` | Gráfica comparativa del *Silhouette Score* (Gower) para $K \in [2, 8]$. |
| `joblib`, `json`, `pathlib` | Serialización del pipeline entrenado, exportación de metadatos y organización de archivos en `./G3_Clustering_Output`. |

### Configuración global
* **`SEED = 42`:** Garantiza reproducibilidad exacta en la partición de datos, inicialización de `KPrototypes`, entrenamiento de árboles y muestreo de clientes.
* **`OUTPUT_DIR = Path("./G3_Clustering_Output")`:** Centraliza todos los artefactos exportados en una sola carpeta para mantener limpio el entorno de Colab.

---

## 3. Carga de Datos, Prevención de *Data Leakage* y Partición (Sección 2)

### Qué hace el código
1. **Carga confiable desde Excel oficial:** Busca `Telco_customer_churn.xlsx` en `.` o `/content` y estandariza nombres clave (`Customer ID` $\rightarrow$ `customerID`, `Churn Value` $\rightarrow$ `Churn`, `Tenure Months` $\rightarrow$ `tenure`, `Monthly Charges` $\rightarrow$ `MonthlyCharges`, `Total Charges` $\rightarrow$ `TotalCharges`).
2. **Unión segura de tablas complementarias de IBM (si existen en el entorno):**
   * Intenta unir `Telco_customer_churn_services.xlsx`, `Telco_customer_churn_location.xlsx` y `Telco_customer_churn_population.xlsx` por `customerID` (`1:1`) y `Zip Code` (`m:1`), excluyendo columnas duplicadas o con fuga de datos.
   * Imputa `"None"` en valores faltantes de `Offer` y convierte `TotalCharges` a numérico (asignando `0.0` cuando `tenure == 0`).
3. **Eliminación estricta de *data leakage*, IDs y ruido:** Elimina columnas generadas después de la baja o que no corresponden a comportamiento agrupable (`Churn Score`, `Churn Reason`, `Churn Label`, `CLTV`, `Lat Long`, `Latitude`, `Longitude`, `Count`, `Country`, `State`, etc.).
4. **Partición estratificada `80% / 20%` (`SEED = 42`) y filtrado de fugados:**
   * Divide primero el dataset completo (`7.043` clientes) de forma estratificada por `Churn` para alinearse con el modelo supervisado.
   * Filtra `y == 1` (`Churn == "Yes"`) por separado en `Train` y `Test`.

### Salidas obtenidas en la ejecución
* **Dataset de trabajo:** `(7043, 33)`
* **Tablas IBM unidas:** `['services.xlsx', 'population.xlsx']`
* **Columnas eliminadas por leakage/IDs/ruido (10):** `['Churn Score', 'Churn Reason', 'Churn Label', 'CLTV', 'Lat Long', 'Latitude', 'Longitude', 'Count', 'Country', 'State']`
* **Total fugados:** `Train: 1495` | `Test: 374`

---

## 4. Selección de Variables con Criterios No Supervisados (Sección 3)

Todas las reglas se evalúan **únicamente sobre `X_train_churn`** para evitar fuga de información del conjunto de prueba.

### Reglas aplicadas
1. **Normalización semántica:** Reemplaza `"No internet service"` y `"No phone service"` por `"No"` para evitar categorías redundantes.
2. **Exclusión por colinealidad numérica:** `TotalCharges` tiene una correlación de Spearman de **`0.9710`** con `tenure` en clientes fugados (al igual que otros acumulados como `Total Refunds`, `Total Extra Data Charges`, `Total Long Distance Charges`). Se excluyen para no duplicar el peso de la antigüedad.
3. **Exclusión de variables geográficas y no accionables:** `City`, `Zip Code` y `Population` se reservan solo para perfilado descriptivo; `Gender` se excluye por dividirse ~50/50 sin diferenciación comercial accionable.
4. **Umbral de dominancia categórica (`<= 90%`) y cardinalidad (`<= 20`):** Si una sola categoría concentra más del 90 % de los fugados, aporta varianza casi nula. Por esta regla se descartan automáticamente:
   * `Dependents` (dominancia `94.7% > 90%`)
   * `Phone Service` (dominancia `91.0% > 90%`)

### Resultado de la selección (21 variables retenidas)
* **5 Numéricas (estandarizadas con `StandardScaler`):**  
  `tenure`, `MonthlyCharges`, `Number of Referrals`, `Avg Monthly Long Distance Charges`, `Avg Monthly GB Download`.
* **16 Categóricas:**  
  `Senior Citizen`, `Partner`, `Multiple Lines`, `Internet Service`, `Online Security`, `Online Backup`, `Device Protection`, `Tech Support`, `Streaming TV`, `Streaming Movies`, `Contract`, `Paperless Billing`, `Payment Method`, `Offer`, `Streaming Music`, `Unlimited Data`.

> **Salida tabular:** Se muestra una tabla diagnóstica con las 31 variables evaluadas, su tipo, cantidad de valores únicos, estado (`Retenida` / `Excluida`) y criterio exacto aplicado.

---

## 5. Algoritmo Mixto (`K-Prototypes`) y Selección de $K$ (Sección 4)

### ¿Por qué `K-Prototypes` y no `K-Means` ni Clustering Jerárquico?
* **Frente a `K-Means`:** `K-Means` requiere *One-Hot Encoding* y promedios euclidianos sobre ceros y unos, lo que distorsiona los centroides cuando predominan variables categóricas (16 de 21). `K-Prototypes` (Huang, 1998) combina distancia euclidiana en las variables numéricas estandarizadas con disimilitud por coincidencia (*matching dissimilarity*) en las categóricas, produciendo prototipos directamente interpretables.
* **Frente a `AgglomerativeClustering` (Jerárquico):** Aunque el algoritmo jerárquico sobre matriz de Gower se usa como referencia comparativa, **no posee método `.predict()`** para clasificar clientes nuevos en tiempo real dentro del Dashboard. `K-Prototypes` sí permite predecir sobre nuevos registros.

### Evaluación formal sin `PCA` (Matriz de Distancias de Gower + Silhouette Score)
Para evaluar la calidad de la separación en el espacio completo sin pérdida de información, se construye la **matriz de disimilitud de Gower** (`matriz_disimilitud_gower`):
* **Numéricas:** diferencia absoluta normalizada por rango.
* **Categóricas:** distancia de Hamming (`0` si coinciden, `1` si difieren).

Se evalúa el **Silhouette Score** (`metric="precomputed"`) desde $K = 2$ hasta $K = 8$:

| $K$ | Silhouette Gower (`K-Prototypes`) | Costo `K-Prototypes` | Silhouette Gower (Jerárquico) |
| :-: | :-: | :-: | :-: |
| **2** | `0.2144` | `9,123.7359` | `0.2313` |
| **3** | **`0.1262`** | **`8,128.5991`** | `0.1872` |
| **4** | `0.1061` | `7,287.0106` | `0.1616` |
| **5** | `0.0956` | `6,562.4865` | `0.1019` |
| **6** | `0.0630` | `6,108.0357` | `0.0687` |
| **7** | `0.0651` | `5,764.4621` | `0.0354` |
| **8** | `0.0627` | `5,521.7356` | `0.0086` |

### ¿Por qué se selecciona $K = 3$?
1. **$K = 2$** es demasiado grueso operativamente (mezcla perfiles de retención distintos en solo dos bloques).
2. **$K = 4$** crea un microclúster residual de solo **`71` clientes (`4.7%`)** que no justifica una campaña separada.
3. **$K = 3$** logra tres segmentos equilibrados, claros y accionables en `Train`:
   * **Grupo de Veteranos (`26.6%`, 398 clientes):** mediana de `43` meses, cargo promedio `$95.23`, Fibra Óptica.
   * **Grupo de Consumo Básico (`22.1%`, 330 clientes):** mediana de `4` meses, cargo promedio `$38.28`, DSL.
   * **Grupo Temprano Alto Valor (`51.3%`, 767 clientes):** mediana de `6` meses, cargo promedio `$80.03`, Fibra Óptica.

> **Salida gráfica:** Curva de *Silhouette Score (Gower)* comparando `K-Prototypes` vs. `Jerárquico` con línea vertical punteada en `K = 3`.

---

## 6. Entrenamiento del Estimador Portable y Estabilidad Train vs. Test (Sección 5)

Para que el Dashboard pueda cargar el modelo con `joblib.load(...)` y ejecutar `modelo.predict(df_clientes)` sin reescribir el preprocesamiento, se encapsula todo en la clase **`G3KPrototypesClusterer`** (heredando de `BaseEstimator, ClusterMixin`) dentro del archivo externo **`g3_cluster_utils.py`**.

* **Ajuste (`fit`):** Solo sobre `X_train_churn` (`n_clusters=3`, `init="Huang"`, `n_init=20`, `random_state=42`).
* **Evaluación (`predict`):** Sobre `X_test_churn` (374 fugados nunca vistos).

### Salidas de estabilidad (Train vs. Test)

| Partición de Fugados | N Clientes | Silhouette Score (Gower) | Costo `K-Prototypes` |
| :--- | :-: | :-: | :-: |
| **Train Fugados (80%)** | `1,495` | `0.1262` | `8,128.5991` |
| **Test Fugados (20%)** | `374` | `0.1318` | `NaN` |

| Cluster | Train Fugados (%) | Test Fugados (%) |
| :-: | :-: | :-: |
| **0** | `22.07%` | `23.26%` |
| **1** | `26.62%` | `24.06%` |
| **2** | `51.30%` | `52.67%` |

> **Interpretación:** El *Silhouette Score* incluso mejora levemente en Test (`0.1318` vs. `0.1262`) y las proporciones de los 3 segmentos varían menos de `2.6` puntos porcentuales, confirmando que la segmentación generaliza de forma estable.

---

## 7. Explicación Combinada: Perfiles, Reglas de Árbol, SHAP y Estrategias (Sección 6)

### Enlace con el modelo supervisado
1. Verifica si `modelo_final`, `SEL` y `X_test` del cuaderno supervisado ya existen en la memoria de la sesión (incluyendo `calibrador` y `UMBRAL`).
2. Si el cuaderno corre de forma independiente, entrena automáticamente un **modelo de respaldo alineado** (`XGBClassifier` calibrado con `CalibratedClassifierCV(method="sigmoid", cv=3)` sobre la misma partición `SEED=42`) y un árbol explicativo `XGBClassifier` para calcular valores **SHAP** (`TreeExplainer`).

### Perfil numérico y estratégico de los 3 segmentos (Test Fugados, $N = 374$)

El cuaderno asigna los nombres **dinámicamente** según antigüedad y gasto promedio (para evitar que un reordenamiento de etiquetas cambie la interpretación):

| Cluster | Arquetipo | Fugados (% Test) | Prob. Fuga Predicha | Antigüedad Mediana | Cargo Mensual Prom. | GB Descarga Prom. | Perfil Dominante (Cruce Categórico) |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :--- |
| **0** | **Fuga de Consumo Básico** *(Baja Antigüedad / Factura Baja)* | `87` (`23.26%`) | `37.05%` | `3.0` meses | `$36.65` | `14.18` GB | Month-to-month (`95%`), DSL (`69%`), Electronic check (`41%`), sin Streaming ni Seguridad/Soporte, sin Partner (`72%`). |
| **1** | **Fuga de Clientes Veteranos** *(Alta Antigüedad / Factura Alta)* | `90` (`24.06%`) | `46.28%` | `39.0` meses | `$94.36` | `24.80` GB | Fiber optic (`89%`), con Partner (`76%`), alto uso de Streaming TV (`74%`), Movies (`81%`) y Music (`63%`), sin Seguridad (`71%`) ni Soporte (`74%`). |
| **2** | **Fuga Temprana Alto Valor** *(Baja Antigüedad / Factura Alta)* | `197` (`52.67%`) | `65.91%` | `4.0` meses | `$78.85` | `21.94` GB | Month-to-month (`96%`), Fiber optic (`86%`), Electronic check (`61%`), Unlimited Data (`92%`), sin Seguridad (`87%`) ni Soporte (`87%`), sin Partner (`83%`). |

### Estrategias de retención enriquecidas (generadas automáticamente)
* **Cluster 0 (Consumo Básico):** Planes de entrada claros, facilidades de pago, oferta de permanencia con tarifa estable y ofertas enfocadas en hogares sin dependientes (`87%`).
* **Cluster 1 (Veteranos):** Revisión de plan por antigüedad, beneficios de fidelización, mejora contractual, atención guiada para adultos mayores (`37%` del grupo), ofertas para hogares sin dependientes (`96%`) y paquetes vinculados a contenido/streaming.
* **Cluster 2 (Temprana Alto Valor):** Acompañamiento temprano en los primeros meses, soporte técnico prioritario, ajuste de plan / migración a débito automático y ofertas para hogares sin dependientes (`94%`).

### Reglas de árbol en escala original (`DecisionTreeClassifier`)
Se ajusta un árbol de profundidad `max_depth=3` (`min_samples_leaf=15`) sobre las variables **sin estandarizar** (en dólares y meses reales) para resumir las fronteras de los clústeres:
* `MonthlyCharges <= $59.67` y `Avg Monthly Long Distance Charges <= $33.02` $\rightarrow$ **Cluster 0 (Consumo Básico)**.
* `MonthlyCharges > $59.67` y `tenure <= 27.5` meses (con `MonthlyCharges <= $98.25`) $\rightarrow$ **Cluster 2 (Temprana Alto Valor)**.
* `MonthlyCharges > $59.67` y `tenure > 27.5` meses (o factura `> $98.25`) $\rightarrow$ **Cluster 1 (Veteranos)**.

### Explicabilidad con SHAP y muestra auditada
* **Top 5 Drivers SHAP por clúster (`df_shap_resumen`):** Resume los 5 factores con mayor impacto absoluto promedio en cada segmento (por ejemplo, `tenure` y `Contract_Month-to-month` en Clusters 0 y 2; `Number of Referrals` y `Contract_Month-to-month` en Cluster 1).
* **Top 3 Factores SHAP por cliente:** Se agrega la columna `Top_3_Factores_SHAP_Cliente` a cada cliente de Test.
* **Muestra auditada de 20 clientes por segmento:** Se extraen aleatoriamente (`SEED=42`) 20 clientes reales de cada clúster (**60 filas en total**) para inspección humana y validación de negocio.

---

## 8. Artefactos Exportados y Verificación para Dashboard (Sección 7)

Todos los archivos se guardan dentro de `./G3_Clustering_Output/`:

| Archivo | Propósito |
| :--- | :--- |
| `G3_pipeline_clustering.joblib` | Modelo `G3KPrototypesClusterer` entrenado y listo para `.predict()`. |
| `g3_cluster_utils.py` | **Requerido junto al `.joblib`:** define la clase `G3KPrototypesClusterer` para deserializar el modelo en el Dashboard. |
| `G3_clusters_metadata.json` | Metadatos completos: algoritmo, $K$, columnas exactas, nombres de clústeres, estrategias y archivos requeridos. |
| `G3_metricas_clustering_k.csv` | Tabla de *Silhouette Score* (Gower) y costo para $K = 2 \dots 8$. |
| `G3_evaluacion_clustering_train_test.csv` | Tabla de estabilidad Train vs. Test. |
| `G3_perfil_numerico_clusters.csv` | Resumen numérico, probabilidad de fuga y estrategia por segmento. |
| `G3_perfil_categorico_clusters.csv` | Cruce demográfico, geográfico y de servicios (moda y porcentaje) por segmento. |
| `G3_shap_resumen_clusters.csv` | Top 5 drivers SHAP por clúster. |
| `G3_muestra_20_clientes_por_segmento.csv` | Muestra auditada de 60 clientes (20 por segmento) con todas sus variables y SHAP individual. |
| `G3_clientes_clusters_test.csv` | Asignación de clúster, probabilidad de fuga, estrategia y Top 3 SHAP para los 374 clientes fugados de Test. |

### Verificación final ejecutada
Al final de la celda 7, el cuaderno recarga `G3_pipeline_clustering.joblib` desde disco y ejecuta `.predict(X_test_churn.head(5))`:
```text
Verificación OK - Clústeres predichos (Top 5 Test): [0 2 2 2 1]
```

---

## 9. Cómo Ejecutar y Cómo Integrar en el Dashboard

### En Google Colab
1. Sube `Telco_customer_churn.xlsx` (y opcionalmente `Telco_customer_churn_services.xlsx`, `Telco_customer_churn_location.xlsx`, `Telco_customer_churn_population.xlsx`) a `/content`.
2. Ejecuta todas las celdas en orden (`Runtime -> Run all`).
3. Descarga la carpeta `G3_Clustering_Output`.

### En el Dashboard (Python / Streamlit)
Asegúrate de colocar **`G3_pipeline_clustering.joblib`**, **`g3_cluster_utils.py`** y **`G3_clusters_metadata.json`** en el mismo directorio del proyecto:

```python
import json
import joblib
import g3_cluster_utils  # Necesario para registrar la clase al cargar el joblib

modelo_cluster = joblib.load("G3_pipeline_clustering.joblib")
with open("G3_clusters_metadata.json", "r", encoding="utf-8") as f:
    meta = json.load(f)

# df_fugados: DataFrame con los clientes clasificados como Churn == "Yes" en el Paso 1
clusters = modelo_cluster.predict(df_fugados)
nombres = [meta["nombres_clusters"][str(c)] for c in clusters]
estrategias = [meta["estrategias_clusters"][str(c)] for c in clusters]
```