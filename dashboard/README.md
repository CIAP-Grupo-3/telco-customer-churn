# Dashboard Comercial · Retención de Clientes

Aplicación interactiva en **Streamlit** para consultar clientes por `customerID`, estimar su probabilidad calibrada de fuga, identificar su segmento de riesgo, presentar la estrategia de retención accionable correspondiente y visualizar la explicabilidad individual de cada predicción.

---

## Arquitectura y funcionamiento

El dashboard opera bajo un enfoque de **doble motor** integrado en `app.py`:

1. **Unificación y preprocesamiento (`cargar_dataset_unificado` y `preparar_datos_churn`):**
   - Integra el dataset base de clientes con las tablas de servicios, ubicación y población (`Zip Code`), normalizando etiquetas categóricas (`"No internet service"` y `"No phone service"` a `"No"`) e imputando `TotalCharges = 0.0` en clientes nuevos (`tenure == 0`).
   - Alinea las columnas requeridas según `meta_churn_g3.json`, convierte variables numéricas y aplica las categorías exactas (`pd.Categorical`) esperadas por el modelo.
2. **Predicción calibrada y decisión operativa (`predecir_probabilidad_calibrada`):**
   - Calcula la probabilidad bruta mediante **XGBoost** (`modelo_churn_g3.json`) y aplica la calibración configurada en la metadata para obtener una probabilidad bien calibrada.
   - Evalúa la probabilidad calibrada contra el umbral operativo (`0.398` por defecto o el especificado en `meta_churn_g3.json`) para clasificar el estado del cliente (`Contactar` vs. `Estable`).
3. **Segmentación condicional y asignación de estrategia (`asignar_cluster_cliente` y `elegir_estrategia_id`):**
   - La segmentación y la estrategia se activan **únicamente cuando el cliente supera el umbral de fuga** (`en_fuga == True`). Si el cliente es estable, se indica `"No aplica (Cliente estable)"` sin activar estrategias.
   - Para clientes en riesgo, determina el clúster priorizando el registro precalculado en `G3_clientes_clusters_test.csv` por `customerID`, luego el pipeline `G3_pipeline_clustering.joblib` y, como respaldo, reglas sobre tipo de contrato, antigüedad y cargo mensual.
   - Selecciona una de las cuatro estrategias orientadas a resolución inmediata en llamada (*Plan de Menor Costo*, *Débito Automático y Pago Fácil*, *Contrato Anual + Soporte Inmediato* o *Beneficio por Antigüedad*) y despliega un panel explicativo con su utilidad y el motivo de asignación según el perfil del cliente.
4. **Explicabilidad individual (`calcular_shap_individual` y `render_barplot_shap`):**
   - Calcula el aporte de cada variable a la predicción mediante `shap.TreeExplainer` (con respaldo nativo vía `pred_contribs=True` en `xgb.DMatrix`) y genera un gráfico de barras horizontales que distingue las variables que incrementan o reducen el riesgo de fuga.

---

## Archivos en `dashboard/`

- `app.py`: interfaz principal en Streamlit, carga cacheada de recursos/datos, preprocesamiento, predicción calibrada, asignación condicional de segmento/estrategia, tarjetas HTML personalizadas y visualización SHAP.
- `g3_cluster_utils.py`: definiciones y clase `G3KPrototypesClusterer` requeridas para deserializar y ejecutar el pipeline de clustering.
- `pipeline_utils.py` (o `pipeline_utiles.py`): transformadores y utilidades auxiliares de preprocesamiento.
- `modelo_churn_g3.json` y `meta_churn_g3.json`: modelo XGBoost serializado en formato JSON y metadatos técnicos (`features`, `cat_cols`, `num_cols`, `cat_categories`, `preprocesamiento`, `umbral_operativo`, parámetros del calibrador y versiones).
- `G3_pipeline_clustering.joblib`, `G3_clusters_metadata.json` y `G3_clientes_clusters_test.csv`: pipeline entrenado de segmentación, etiquetas descriptivas de clústeres y asignaciones de evaluación.
- `WA_Fn-UseC_-Telco-Customer-Churn.csv`, `Telco_customer_churn_services.xlsx`, `Telco_customer_churn_location.xlsx`, `Telco_customer_churn_population.xlsx` y `G3_clientes_demo.csv`: fuentes de datos unificadas al iniciar la aplicación (con respaldo automático a `G3_clientes_demo.csv`).

---

## Componentes de la interfaz

- **Selector de cliente:** desplegable por `customerID` para cargar el registro individual a evaluar.
- **Ficha de perfil del cliente (`render_perfil_cliente`):** cinco tarjetas con los datos clave del cliente: antigüedad en meses, cargo mensual, tipo de contrato, servicio de internet y soporte técnico.
- **Indicadores clave (KPIs):** tres columnas superiores con la probabilidad calibrada de fuga en porcentaje, el estado de retención (`Contactar` o `Estable`) y el segmento asignado según el clustering.
- **Cuadrícula de estrategias y detalle (`render_grid_estrategias`):** cuatro tarjetas con ícono, segmento objetivo y resumen de acción, resaltando la estrategia seleccionada cuando el cliente está en fuga y mostrando debajo un recuadro con cómo sirve la estrategia y por qué se asignó al cliente.
- **Gráfico de explicabilidad (`render_barplot_shap`):** barras horizontales ordenadas por impacto absoluto que muestran qué variables elevan (`#ff0051`) o reducen (`#008bfb`) la probabilidad de fuga.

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
