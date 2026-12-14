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
