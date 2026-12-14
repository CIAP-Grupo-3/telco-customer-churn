# Clustering de clientes en fuga — Grupo 3

Esta carpeta contiene el desarrollo de la segmentación no supervisada para clientes con fuga (`Churn == "Yes"`) del proyecto Telco Customer Churn, alineada con la partición del cuaderno principal y preparada para su integración en el dashboard.

## Estructura de la carpeta

```text
clustering/
├── README.md
├── notebooks/
│   └── G3_Clustering.ipynb
├── model/
│   ├── G3_pipeline_clustering.joblib
│   ├── g3_cluster_utils.py
│   └── G3_clusters_metadata.json
├── outputs/
│   ├── G3_metricas_clustering_k.csv
│   ├── G3_evaluacion_clustering_train_test.csv
│   ├── G3_perfil_numerico_clusters.csv
│   ├── G3_perfil_categorico_clusters.csv
│   ├── G3_shap_resumen_clusters.csv
│   ├── G3_muestra_20_clientes_por_segmento.csv
│   └── G3_clientes_clusters_test.csv
└── data/
    ├── WA_Fn-UseC_-Telco-Customer-Churn.csv
    ├── Telco_customer_churn_services.xlsx
    ├── Telco_customer_churn_location.xlsx
    └── Telco_customer_churn_population.xlsx
