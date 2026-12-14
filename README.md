# Predicción de Fuga y Retención Inteligente de Clientes (Telco Churn)

**Equipo 3 · CIAP**

Solución de **analítica predictiva y prescriptiva (Machine Learning)** diseñada para anticipar el abandono de clientes (*churn*) en empresas de telecomunicaciones y activar campañas de retención personalizadas mediante un **Dashboard comercial interactivo**.

---

## Modelo de negocio y problemática

En el sector de telecomunicaciones —basado en **ingresos recurrentes por suscripción**— la rentabilidad depende directamente de la permanencia del cliente (*Lifetime Value*). Actualmente, el **27% de la cartera abandona el servicio**, lo que erosiona los ingresos mensuales y obliga a invertir en adquisición de nuevos usuarios (un proceso varias veces más costoso que retener a los actuales).

El reto no es solo detectar quién se va, sino **proteger el margen comercial**: ofrecer descuentos masivos o reactivos reduce las ganancias al subsidiar a clientes que igual se iban a quedar. Esta solución transforma la retención en una operación **focalizada, proactiva y rentable**.

---

## Datos y origen de la información

El proyecto se construyó utilizando el conjunto de datos público **IBM Telco Customer Churn** (~7.043 clientes reales simulados de una operadora en California), integrando información de:
- **Perfil y ubicación:** demografía y población por zona.
- **Relación comercial:** antigüedad (*tenure*), tipo de contrato y método de pago.
- **Servicios y facturación:** cargos mensuales, gasto acumulado, internet, telefonía y servicios adicionales.

---

## La Solución: Dashboard Comercial de Doble Motor

Nuestro entregable principal es un **Dashboard operativo** que traduce la analítica avanzada en decisiones diarias para el equipo comercial, conectando dos etapas de análisis de forma secuencial:

```text
[Datos del Cliente]
        │
        ▼
┌───────────────────────────────────────────┐
│ MOTOR 1 · Modelo de Clasificación de Fuga │
│ Estima el nivel de riesgo de abandono     │
└───────────────────┬───────────────────────┘
                    │
        ┌───────────┴───────────┐
        ▼                       ▼
   Riesgo < 40%            Riesgo ≥ 40%
 (Cliente Estable)       (Alerta de Fuga)
        │                       │
        ▼                       ▼
  No se ejecuta la       ┌──────────────────────────────────────────┐
  segmentación ni se     │ MOTOR 2 · Modelo de Segmentación         │
  gasta presupuesto      │ Asigna uno de los 3 perfiles de fuga     │
  en retención.          └───────────────────┬──────────────────────┘
                                             │
                                             ▼
                                 [Recomendación de Oferta
                                  Personalizada en Dashboard]
```

### ¿Cómo funciona el flujo de uso?
1. **Filtro inteligente de riesgo (Clasificación):** Al consultar o ingresar un cliente en el dashboard, el primer modelo evalúa su probabilidad de abandonar el servicio. Si el cliente se clasifica como **estable** (por debajo del umbral operativo del `40%`), el sistema detiene el flujo: **no se segmenta ni se emiten ofertas innecesarias**, protegiendo el margen comercial.
2. **Diagnóstico del perfil (Clustering):** Únicamente cuando el cliente activa la alerta de fuga, el segundo modelo identifica a qué arquetipo pertenece para recomendarle al asesor la acción de retención exacta.

---

## Metodología general (Resumen técnico)

Para garantizar resultados confiables en producción y evitar sesgos, se aplicó una metodología estándar de ciencia de datos:
- **Validación rigurosa:** División estricta de datos (`80% entrenamiento / 20% prueba`) previa a cualquier transformación para evitar fuga de datos (*data leakage*), eliminando variables posteriores a la baja.
- **Motor 1 (Clasificación):** Modelo supervisado basado en **XGBoost calibrado** para estimar probabilidades reales de abandono, optimizado para priorizar clientes de alto riesgo.
- **Motor 2 (Segmentación):** Algoritmo **K-Prototypes** (especializado en combinar variables numéricas y categóricas) aplicado exclusivamente sobre clientes en riesgo, complementado con interpretabilidad de negocio (**SHAP** y reglas de decisión).

*(Todo el detalle matemático, métricas y notebooks se encuentran en las subcarpetas técnicas del repositorio).*

---

## Segmentos de fuga detectados y acciones recomendadas

| Segmento (Arquetipo) | Perfil del cliente en riesgo | Estrategia de retención recomendada |
| :--- | :--- | :--- |
| **1. Fuga Temprana Alto Valor** | Baja antigüedad y factura mensual alta. | Acompañamiento temprano en primeros meses, revisión proactiva de plan/soporte y beneficios por débito automático. |
| **2. Fuga de Consumo Básico** | Baja antigüedad y factura mensual baja. | Planes de entrada claros, facilidades de pago digital y migración a contrato con tarifa estable. |
| **3. Fuga de Clientes Veteranos** | Alta antigüedad y factura mensual alta. | Revisión personalizada por antigüedad, beneficios de fidelización y mejora contractual por lealtad acumulada. |

---

## Impacto comercial y financiero comprobado

Validado sobre **1.409 clientes nunca vistos** por la solución, el enfoque permite maximizar el retorno de inversión (ROI) de las campañas de retención:
- **Focalización extrema (Top 10% de riesgo · 141 clientes):** 8 de cada 10 clientes contactados (**83.0% de acierto**) realmente iban a cancelar, logrando frenar el **31.3%** de todas las bajas (más de **3 veces más efectivo** que contactar clientes al azar).
- **Cobertura amplia y ahorro de margen (Top 30% de riesgo · 423 clientes):** Captura el **70.1%** de las fugas totales mientras protege a **871 clientes fieles** sin molestarlos ni regalar descuentos innecesarios, preservando los ingresos recurrentes y la rentabilidad anual.

---

## Video de la demo

Puedes ver la demostración del funcionamiento del dashboard en [este video de YouTube](https://youtu.be/EvaTa4xPNi0).

---

## Estructura del repositorio y documentación técnica

Para mantener la solución modular y reproducible, todo el detalle metodológico, los algoritmos utilizados y las métricas técnicas se encuentran documentados dentro de cada carpeta:

- 📁 **[`data/`](data/):** Fuentes de datos utilizadas para construir la solución.
- 📁 **[`classifier/`](classifier/README_classifire.md):** Documentación técnica, notebooks y validación del modelo de clasificación de fuga.
- 📁 **[`clustering/`](clustering/README.md):** Documentación técnica, notebooks y perfilamiento del modelo de segmentación de clientes.
- 📁 **[`dashboard/`](dashboard/):** Código fuente e instrucciones de despliegue de la aplicación interactiva.

---

## Instalación rápida

1. Clona el repositorio:
   ```bash
   git clone [https://github.com/CIAP-Grupo-3/telco-customer-churn.git](https://github.com/CIAP-Grupo-3/telco-customer-churn.git)
   cd telco-customer-churn
   ```
2. Instala las dependencias:
   ```bash
   pip install -r requirements.txt
   ```
3. Consulta las instrucciones dentro de [`dashboard/`](dashboard/) para levantar la aplicación.

---

## Integrantes (Equipo 3)

- **Jeremías Alexsander Moreira Reyes**
- **Camila Estefania Llanos Vélez**
- **Erick Joel Tomalá Baque**
