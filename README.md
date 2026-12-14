# Predicción de Fuga y Retención Inteligente de Clientes (Telco Churn)

**Equipo 3 · CIAP**

Solución analítica integral diseñada para anticipar el abandono de clientes (*churn*) en una empresa de telecomunicaciones y activar campañas de retención personalizadas a través de un **Dashboard comercial interactivo**.

---

## Problemática de negocio

Actualmente, el **27% de la cartera de clientes abandona el servicio**, impactando directamente los ingresos recurrentes y el margen anual. Dado que adquirir un cliente nuevo cuesta varias veces más que retener a uno actual, el negocio necesita pasar de descuentos reactivos y masivos a una **retención focalizada** solo en quienes realmente están en riesgo.

## La Solución: Dashboard Comercial de Doble Motor

Nuestro entregable principal es un **Dashboard operativo** que traduce la analítica avanzada en decisiones diarias para el equipo comercial, integrando la inferencia secuencial de dos modelos de Machine Learning:

```text
[Datos del Cliente]
        │
        ▼
┌─────────────────────────────────────────┐
│ MOTOR 1 · Clasificador de Fuga (XGBoost)│
│ Calcula la probabilidad real de fuga    │
└───────────────────┬─────────────────────┘
                    │
        ┌───────────┴───────────┐
        ▼                       ▼
  Probabilidad < 0.40     Probabilidad ≥ 0.40
 (Cliente Estable / No)   (Alerta de Fuga / Sí)
        │                       │
        ▼                       ▼
  No se ejecuta el       ┌────────────────────────────────────────┐
  clustering ni se       │ MOTOR 2 · Segmentación (K-Prototypes)  │
  gasta presupuesto      │ Asigna uno de los 3 arquetipos de fuga │
  en retención.          └───────────────────┬────────────────────┘
                                             │
                                             ▼
                                 [Recomendación de Oferta
                                  Personalizada en Dashboard]
```

### ¿Cómo funciona el flujo de decisión?
1. **Filtro inteligente de riesgo (Clasificación):** Al ingresar un cliente, el modelo supervisado estima su probabilidad calibrada de fuga. Si el cliente es clasificado como **No Fuga** (por debajo del umbral operativo de `0.40`), el sistema detiene el flujo: **no se ejecuta el modelo de clustering ni se emiten ofertas innecesarias**, protegiendo el margen comercial.
2. **Diagnóstico del perfil (Clustering):** Únicamente cuando el cliente supera la alerta de riesgo, el segundo motor asigna su perfil de fuga para recomendar la acción de retención exacta.

---

## Segmentos de fuga detectados y acciones recomendadas

| Segmento (Arquetipo) | Perfil del cliente en riesgo | Estrategia de retención recomendada |
| :--- | :--- | :--- |
| **1. Fuga Temprana Alto Valor** | Baja antigüedad y factura mensual alta. | Acompañamiento temprano en primeros meses, revisión proactiva de plan/soporte y beneficios por débito automático. |
| **2. Fuga de Consumo Básico** | Baja antigüedad y factura mensual baja. | Planes de entrada claros, facilidades de pago digital y migración a contrato con tarifa estable. |
| **3. Fuga de Clientes Veteranos** | Alta antigüedad y factura mensual alta. | Revisión personalizada por antigüedad, beneficios de fidelización y mejora contractual por lealtad acumulada. |

---

## Impacto comercial comprobado

Validado sobre **1.409 clientes nunca vistos**:
* **Focalización extrema (Top 10% de riesgo · 141 clientes):** 8 de cada 10 clientes contactados (**83.0% de precisión**) iban a cancelar, frenando el **31.3%** de todas las bajas (*Lift* de **3.13x** frente al azar).
* **Cobertura amplia (Top 30% de riesgo · 423 clientes):** Captura el **70.1%** de las fugas totales mientras protege a **871 clientes fieles** sin molestarlos con campañas innecesarias.

---

## Video de la demo

Puede ver la demostración del funcionamiento del dashboard producto del proyecto en el siguiente enlace de Youtube: (https://youtu.be/EvaTa4xPNi0)

---

## Estructura del repositorio y documentación técnica

Para mantener la solución modular y reproducible, el detalle metodológico y técnico de cada componente se encuentra dentro de su carpeta correspondiente:

* 📁 **[`data/`](data/):** Dataset base de Telco y tablas complementarias de IBM (`services`, `location`, `population`, `status`).
* 📁 **[`classifier/`](classifier/README.md):** Metodología del modelo supervisado (`XGBoost`), justificación de métricas (`PR-AUC`), manejo de desbalanceo, optimización con Optuna y análisis de sensibilidad.
* 📁 **[`clustering/`](clustering/README.md):** Segmentación no supervisada (`K-Prototypes`), selección de variables, elección de $K=3$ con *Silhouette Score* (distancia Gower) y explicabilidad con árboles y SHAP.
* 📁 **[`dashboard/`](dashboard/):** Código fuente e instrucciones de despliegue del Dashboard interactivo.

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
