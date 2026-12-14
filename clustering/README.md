# Segmentación de clientes en fuga — Grupo 3

Este documento describe el funcionamiento, decisiones metodológicas, resultados y artefactos generados en el módulo de **clustering** del proyecto **Telco Customer Churn** para el Grupo 3. El objetivo de este módulo es agrupar **únicamente a los clientes que se dieron de baja (`Churn == "Yes"`)** en perfiles diferenciados, cruzar esos grupos con variables demográficas, geográficas y de uso, y entregar un modelo y tablas listas para integrarse al dashboard.

---

## Instalación y ejecución local

### 1. Requisitos previos
- Python `3.10` o superior.
- Archivos de datos ubicados en `data/` (`Telco_customer_churn.xlsx` o `WA_Fn-UseC_-Telco-Customer-Churn.csv`, junto con las tablas opcionales de IBM `Telco_customer_churn_services.xlsx`, `Telco_customer_churn_location.xlsx` y `Telco_customer_churn_population.xlsx`).

### 2. Configuración del entorno e instalación de dependencias
Desde la carpeta `clustering/`, crea y activa un entorno virtual e instala los paquetes necesarios:

```bash
python -m venv .venv
source .venv/bin/activate   # En Windows: .venv\Scripts\activate
pip install -r requirements.txt
