# Segmentación de clientes en fuga — Grupo 3

Este documento describe el funcionamiento, decisiones metodológicas, resultados y artefactos generados en el módulo de **clustering** del proyecto **Telco Customer Churn** para el Grupo 3. El objetivo de este módulo es agrupar **únicamente a los clientes que se dieron de baja (`Churn == "Yes"`)** en perfiles diferenciados, cruzar esos grupos con variables demográficas, geográficas y de uso, y entregar un modelo y tablas listas para integrarse al dashboard.

---

## Rol en el proyecto y lógica de trabajo

En el flujo del proyecto, primero se identifica qué clientes presentan riesgo de fuga y el dashboard prioriza casos; después, **solo sobre los clientes que efectivamente se fugan (`Churn == "Yes"`)**, este módulo analiza qué tipos de clientes se van y qué estrategia de retención conviene aplicar en cada caso.

Agrupar únicamente a los clientes fugados evita que los segmentos queden dominados por la diferencia entre clientes que se quedan y clientes que se van, permitiendo que cada clúster represente un patrón real de abandono. Para mantener coherencia con el resto del equipo, se conserva la partición 80/20 (`SEED = 42`), quedando `1,495` clientes fugados en entrenamiento y `374` en prueba.

En cuanto a los datos, el cuaderno `notebooks/G3_Clustering.ipynb` lee los archivos ubicados en `data/` (`WA_Fn-UseC_-Telco-Customer-Churn.csv` y las tablas ampliadas de IBM `Telco_customer_churn_services.xlsx`, `Telco_customer_churn_location.xlsx` y `Telco_customer_churn_population.xlsx`), estandariza nombres de columnas clave y excluye columnas de fuga o posteriores a la baja (`Churn Score`, `Churn Reason`, `Churn Label`, `Churn Category`, `Customer Status`, `Satisfaction Score`), identificadores internos (`Service ID`, `Location ID`), campos geográficos sin acción directa (`Lat Long`, `Latitude`, `Longitude`, `Count`, `Country`, `State`) y variables duplicadas o inconsistentes (`Total Revenue`, `Referred a Friend`, `City`, `Device Protection Plan`, `Premium Tech Support`, entre otras).

---

## Selección de variables y algoritmo (`K-Prototypes`)

Antes de entrenar el clustering, se evalúan las columnas sobre los clientes fugados de entrenamiento para descartar lo que aporta ruido, duplica información o no permite tomar decisiones comerciales:

- Se excluyen variables acumuladas o colineales con antigüedad y gasto (como `TotalCharges` y cargos acumulados).
- Se excluyen variables categóricas con dominancia superior al `90 %` (`Dependents`, `Phone Service`), ya que su baja variación aporta poca distinción entre grupos.
- Se excluyen variables de alta cardinalidad (`> 20` categorías) y `Gender` por no resultar accionables para definir estrategias de retención.

En la última corrida quedaron **21 variables** seleccionadas para el clustering:

- **Numéricas (5):** `tenure`, `MonthlyCharges`, `Number of Referrals`, `Avg Monthly Long Distance Charges` y `Avg Monthly GB Download`.
- **Categóricas (16):** `Senior Citizen`, `Partner`, `Multiple Lines`, `Internet Service`, `Online Security`, `Online Backup`, `Device Protection`, `Tech Support`, `Streaming TV`, `Streaming Movies`, `Contract`, `Paperless Billing`, `Payment Method`, `Offer`, `Streaming Music` y `Unlimited Data`.

Dado que se mezclan variables numéricas y categóricas, se emplea **K-Prototypes** (`init="Huang"`, `n_init=20`, `random_state=42`) en lugar de K-Means. Las variables numéricas se imputan por mediana y se estandarizan, mientras que las categóricas se normalizan (unificando respuestas equivalentes como `"No internet service"` y `"No phone service"` a `"No"`), se imputan por moda y se comparan por coincidencia.

Para elegir el número de grupos ($K$) sin aplicar `PCA` sobre los grupos, se calcula la **matriz de disimilitud mixta de Gower** (diferencia normalizada por rango en numéricas y disimilitud de Hamming en categóricas) sobre las variables en su espacio completo y se mide el **Silhouette Score** para $K$ entre `2` y `8`, contrastando también con clustering jerárquico (`linkage="average"` sobre Gower).

Se seleccionó **$K = 3$** por equilibrio entre separación, interpretabilidad y estabilidad entre entrenamiento y prueba:

- **Train fugados (`1,495` clientes):** *Silhouette* de Gower `0.1262` y costo `8,128.5991` (`22.07%` en Clúster 0, `26.62%` en Clúster 1 y `51.30%` en Clúster 2).
- **Test fugados (`374` clientes):** *Silhouette* de Gower `0.1318` (`23.26%` en Clúster 0, `24.06%` en Clúster 1 y `52.67%` en Clúster 2).

---

## Segmentos resultantes, cruce enriquecido y estrategias

Una vez formados los 3 grupos, se cruzan con variables demográficas, geográficas y de uso, y se revisan junto con un árbol de decisión en escala original, valores SHAP y una muestra estratificada de `20` clientes por segmento (`60` registros en total) para orientar las acciones de retención:

- **Fuga de consumo básico (Clúster 0 — `87` clientes en test, `23.26 %`):** Antigüedad mediana de `3.0` meses, cargo mensual promedio de `$36.65`, población mediana en el código postal de `17,015.0` y consumo promedio de `14.18` GB. Predominan contratos mes a mes (`95 %`), internet DSL (`69 %`), sin pareja (`72 %`) ni dependientes (`87 %`). El enfoque se orienta a planes de entrada claros, facilidades de pago y alternativas de permanencia con tarifa estable.
- **Fuga de clientes veteranos (Clúster 1 — `90` clientes en test, `24.06 %`):** Antigüedad mediana de `39.0` meses, cargo mensual promedio de `$94.36`, población mediana en el código postal de `20,653.0` y consumo promedio de `24.80` GB. Predominan fibra óptica (`89 %`), contratos mes a mes (`63 %`), mayor uso de streaming (`Streaming TV` `74 %`, `Streaming Movies` `81 %`, `Streaming Music` `63 %`) y clientes con pareja (`76 %`), mayormente sin dependientes (`96 %`). El enfoque se centra en revisar planes por antigüedad, fidelización y beneficios ligados a contenido.
- **Fuga temprana alto valor (Clúster 2 — `197` clientes en test, `52.67 %`):** Antigüedad mediana de `4.0` meses, cargo mensual promedio de `$78.85`, población mediana en el código postal de `14,697.0` y consumo promedio de `21.94` GB. Predominan contratos mes a mes (`96 %`), fibra óptica (`86 %`), datos ilimitados (`92 %`), sin seguridad online (`87 %`) ni soporte técnico (`87 %`), y en su mayoría sin pareja (`83 %`) ni dependientes (`94 %`). El enfoque prioriza acompañamiento en los primeros meses, soporte técnico y ajustes de plan o débito automático.

---

## Artefactos e integración con el dashboard

Los archivos generados por el cuaderno quedan organizados en `model/` y `outputs/`:

- `notebooks/G3_Clustering.ipynb`: cuaderno principal con todo el proceso de carga, limpieza, selección de variables, búsqueda de $K$, entrenamiento, cruce demográfico/geográfico/uso, explicabilidad y exportación.
- `model/G3_pipeline_clustering.joblib`: estimador `G3KPrototypesClusterer` entrenado (`fit` / `predict`).
- `model/g3_cluster_utils.py`: clase `G3KPrototypesClusterer` y columnas utilizadas; debe mantenerse disponible junto al `.joblib` al cargar el modelo.
- `model/G3_clusters_metadata.json`: nombres de segmentos, estrategias asociadas, variables de entrada y archivos requeridos por el dashboard.
- `outputs/G3_metricas_clustering_k.csv`: métricas de evaluación para $K = 2$ a $8$ sobre distancia mixta de Gower.
- `outputs/G3_evaluacion_clustering_train_test.csv`: comparación de *Silhouette Score* y distribución porcentual entre entrenamiento y prueba.
- `outputs/G3_perfil_numerico_clusters.csv`: resumen numérico, probabilidad predicha y estrategias por segmento.
- `outputs/G3_perfil_categorico_clusters.csv`: cruce categórico, demográfico, geográfico y de servicios por segmento.
- `outputs/G3_shap_resumen_clusters.csv`: resumen de los principales factores SHAP por segmento.
- `outputs/G3_muestra_20_clientes_por_segmento.csv`: muestra de `20` clientes por segmento (`60` filas) con sus factores SHAP individuales.
- `outputs/G3_clientes_clusters_test.csv`: tabla final de prueba con clúster asignado, nombre del segmento, estrategia, probabilidad y top 3 factores SHAP.

Para utilizar el modelo desde el dashboard, se carga `model/G3_pipeline_clustering.joblib` (teniendo `model/g3_cluster_utils.py` accesible) junto con `model/G3_clusters_metadata.json`, y se llama a `.predict(df_clientes_fuga)` sobre el DataFrame de clientes fugados para obtener el índice del clúster y mapear su nombre y estrategia desde los metadatos.

---

## Instalación y ejecución local

### 1. Requisitos previos
- Python `3.10` o superior.
- Archivos de datos ubicados en `data/` (`WA_Fn-UseC_-Telco-Customer-Churn.csv` o `Telco_customer_churn.xlsx`, junto con las tablas ampliadas de IBM `Telco_customer_churn_services.xlsx`, `Telco_customer_churn_location.xlsx` y `Telco_customer_churn_population.xlsx`).

### 2. Configuración del entorno e instalación de dependencias
Desde la carpeta `clustering/`, crea y activa un entorno virtual e instala los paquetes necesarios:

```bash
python -m venv .venv
source .venv/bin/activate   # En Windows: .venv\Scripts\activate
pip install -r requirements.txt
