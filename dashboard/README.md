# Dashboard Comercial · Retención de Clientes

Aplicación interactiva en **Streamlit** para consultar clientes por `customerID`, estimar su probabilidad calibrada de fuga, identificar su segmento, mostrar la estrategia de retención correspondiente y visualizar la explicabilidad individual de la predicción.

---

## Archivos en `dashboard/`

* `app.py`: interfaz principal en Streamlit, carga de modelos/datos, predicción calibrada, asignación de estrategia y gráfico de explicabilidad.
* `g3_cluster_utils.py`: utilidades y clase necesaria para cargar el pipeline de segmentación.
* `pipeline_utils.py` (o `pipeline_utiles.py`): transformadores y utilidades de preprocesamiento.
* `modelo_churn_g3.json` y `meta_churn_g3.json`: modelo XGBoost en formato JSON y metadatos/calibración asociados.
* `G3_pipeline_clustering.joblib`, `G3_clusters_metadata.json` y `G3_clientes_clusters_test.csv`: pipeline, etiquetas y asignaciones de segmentación.
* `WA_Fn-UseC_-Telco-Customer-Churn.csv`, `Telco_customer_churn_services.xlsx`, `Telco_customer_churn_location.xlsx`, `Telco_customer_churn_population.xlsx` y `G3_clientes_demo.csv`: fuentes de datos consumidas por `cargar_dataset_unificado`.

---

## Guía de ejecución en el entorno local

1. Abra una terminal y entre a la carpeta `dashboard`:
   ```bash
   cd dashboard
2. Instale los siguientes requerimientos
   ```bash
   pip install streamlit pandas numpy scikit-learn xgboost matplotlib shap joblib openpyxl
3. Ejecute la aplicación
   ```bash
   streamlit run app.py
