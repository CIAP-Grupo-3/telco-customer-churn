# Clustering de clientes en fuga — Grupo 3

Esta carpeta reúne el desarrollo de la segmentación no supervisada para clientes con fuga (`Churn == "Yes"`) del proyecto Telco Customer Churn, alineada con la partición del cuaderno principal y lista para conectarse al dashboard.

## Cómo encaja en el proyecto

En el dashboard primero se identifica qué clientes tienen riesgo de fuga y, solo sobre quienes se fugan, entra este módulo para agruparlos por similitud y asignarles una estrategia de retención distinta. Trabajar únicamente con clientes fugados evita que los grupos queden mezclados o dominados por clientes que permanecieron en la empresa.

Los datos parten de la base `Telco_customer_churn.xlsx` (con nombres estandarizados como `customerID`, `Churn`, `tenure`, `MonthlyCharges` y `TotalCharges`) e incorporan las tablas ampliadas de IBM disponibles (`services.xlsx`, `location.xlsx` y `population.xlsx`), excluyendo columnas de fuga o posteriores a la baja (`Churn Score`, `Churn Reason`, `Churn Label`, `Churn Category`, `Customer Status`, `Satisfaction Score`), identificadores internos (`Service ID`, `Location ID`), campos geográficos sin aporte directo de acción (`Lat Long`, `Latitude`, `Longitude`, `Count`, `Country`, `State`) y variables duplicadas o inconsistentes (`Total Revenue`, `Referred a Friend`, `City`, `Device Protection Plan`, `Premium Tech Support`, entre otras). Se conserva la misma partición 80/20 con semilla `42`, quedando `1,495` clientes fugados en entrenamiento y `374` en prueba.

## Qué variables entran y por qué se usa K-Prototypes

En el diagnóstico sobre los fugados de entrenamiento se retiran variables redundantes o colineales con antigüedad/gasto (como `TotalCharges`), variables con dominancia mayor al 90 % (`Dependents`, `Phone Service`), variables de alta cardinalidad (`> 20` categorías) y `Gender` por no ser accionable comercialmente. En la última corrida quedaron 21 variables para el clustering:
* Numéricas: `tenure`, `MonthlyCharges`, `Number of Referrals`, `Avg Monthly Long Distance Charges` y `Avg Monthly GB Download`.
* Categóricas: `Senior Citizen`, `Partner`, `Multiple Lines`, `Internet Service`, `Online Security`, `Online Backup`, `Device Protection`, `Tech Support`, `Streaming TV`, `Streaming Movies`, `Contract`, `Paperless Billing`, `Payment Method`, `Offer`, `Streaming Music` y `Unlimited Data`.

Como el conjunto mezcla variables numéricas y categóricas, se usa **K-Prototypes** (`init="Huang"`, `n_init=20`, `random_state=42`) en lugar de K-Means, estandarizando las numéricas con imputación por mediana y tratando las categóricas por coincidencia con imputación por moda. Para elegir $K$ se evalúan valores de $2$ a $8$ mediante el **Silhouette Score** sobre una matriz de distancias mixtas de Gower en el espacio completo, sin usar PCA para no perder información, y comparando también con clustering jerárquico sobre la misma distancia.

Se eligió **$K = 3$** porque ofrece grupos claros, interpretables y estables entre entrenamiento y prueba:
* **Train fugados (1,495):** Silhouette de Gower `0.1262` y costo `8,128.5991` (proporciones: `22.07%` en Clúster 0, `26.62%` en Clúster 1 y `51.30%` en Clúster 2).
* **Test fugados (374):** Silhouette de Gower `0.1318` (proporciones: `23.26%` en Clúster 0, `24.06%` en Clúster 1 y `52.67%` en Clúster 2).

## Segmentos obtenidos y enfoque de retención

Una vez armados los segmentos, se cruzan con variables demográficas, geográficas y de uso, y se complementan con un árbol de decisión en escala original, valores SHAP y una muestra de 20 clientes por grupo (`60` en total) para orientar las acciones:

* **Fuga de consumo básico (Clúster 0 — 87 clientes en test, 23.26 %):** Antigüedad mediana de `3.0` meses, factura promedio de `\$36.65`, población mediana en ZIP de `17,015.0` y `14.18` GB de descarga promedio. Predominan contratos mes a mes (`95 %`), internet DSL (`69 %`), clientes sin pareja (`72 %`) ni dependientes (`87 %`). El enfoque apunta a planes de entrada claros, facilidades de pago y permanencia con tarifa estable.
* **Fuga de clientes veteranos (Clúster 1 — 90 clientes en test, 24.06 %):** Antigüedad mediana de `39.0` meses, factura promedio de `\$94.36`, población mediana en ZIP de `20,653.0` y `24.80` GB de descarga promedio. Predomina fibra óptica (`89 %`), contratos mes a mes (`63 %`), mayor uso de streaming (`Streaming TV` `74 %`, `Streaming Movies` `81 %`, `Streaming Music` `63 %`) y clientes con pareja (`76 %`), sin dependientes (`96 %`). El enfoque se centra en revisar planes por antigüedad, fidelización y beneficios ligados a contenido.
* **Fuga temprana alto valor (Clúster 2 — 197 clientes en test, 52.67 %):** Antigüedad mediana de `4.0` meses, factura promedio de `\$78.85`, población mediana en ZIP de `14,697.0` y `21.94` GB de descarga promedio. Predominan contratos mes a mes (`96 %`), fibra óptica (`86 %`), datos ilimitados (`92 %`), ausencia de seguridad online (`87 %`) y soporte técnico (`87 %`), y hogares sin pareja (`83 %`) ni dependientes (`94 %`). El enfoque prioriza acompañamiento en los primeros meses, soporte técnico y ajustes de plan o débito automático.

## Archivos de esta carpeta

* `G3_Clustering_2.ipynb`: cuaderno completo de preparación, selección de variables, validación de $K$, entrenamiento, perfilado enriquecido y exportación.
* `G3_Clustering_Output/G3_pipeline_clustering.joblib`: modelo `G3KPrototypesClusterer` entrenado (`fit` / `predict`).
* `G3_Clustering_Output/g3_cluster_utils.py`: clase `G3KPrototypesClusterer` y columnas utilizadas (necesario al cargar el `.joblib`).
* `G3_Clustering_Output/G3_clusters_metadata.json`: nombres de segmentos, estrategias, variables y archivos requeridos por el dashboard.
* `G3_Clustering_Output/G3_metricas_clustering_k.csv`: métricas de $K=2$ a $8$ sobre distancia de Gower.
* `G3_Clustering_Output/G3_evaluacion_clustering_train_test.csv`: métricas y proporciones entre entrenamiento y prueba.
* `G3_Clustering_Output/G3_perfil_numerico_clusters.csv`: resumen numérico, probabilidad predicha y estrategias por segmento.
* `G3_Clustering_Output/G3_perfil_categorico_clusters.csv`: cruce categórico, demográfico, geográfico y de servicios por segmento.
* `G3_Clustering_Output/G3_shap_resumen_clusters.csv`: resumen de factores SHAP por segmento.
* `G3_Clustering_Output/G3_muestra_20_clientes_por_segmento.csv`: 20 clientes por segmento (`60` filas) con sus factores SHAP individuales.
* `G3_Clustering_Output/G3_clientes_clusters_test.csv`: segmento, nombre, estrategia, probabilidad y top 3 factores SHAP para el conjunto de prueba.

Para usarlo desde el dashboard, basta cargar `G3_pipeline_clustering.joblib` (teniendo `g3_cluster_utils.py` accesible) y `G3_clusters_metadata.json`, y llamar a `.predict(df_clientes
