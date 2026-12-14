# Predicción de Churn en Telco — Grupo 3 (Entrega Final)

Modelo de aprendizaje automático para predecir **qué clientes de una empresa de telecomunicaciones se darán de baja (churn)**, con el fin de contactarlos antes de que se vayan.

El trabajo integra el dataset clásico *Telco Customer Churn* de IBM con tres tablas ampliadas (servicios, ubicación y población), **audita la fuga de datos**, selecciona variables, ajusta y compara cuatro algoritmos, calibra las probabilidades y evalúa **una sola vez** sobre un conjunto de prueba bloqueado.

> Todo el trabajo está en un único notebook de Google Colab: `G3_Telco_Churn_Prediccion_Final.ipynb`.

---

## Resultado en una mirada

| Concepto | Valor |
|---|---|
| Clientes totales | 7043 (5634 entrenamiento / 1409 prueba) |
| Tasa de bajas | ≈ 26.5 % (374 bajas en la prueba) |
| Métrica principal | **PR-AUC** (`average_precision_score`) |
| Línea base (19 variables, solo CSV original) | PR-AUC 0.6696 en validación cruzada |
| Modelo ganador | **XGBoost afinado**, 17 variables, calibrado con sigmoide |
| PR-AUC en validación cruzada (25 folds nuevos) | 0.7526 (brecha train–val 0.039) |
| **PR-AUC en X_test (cifra a reportar)** | **0.716** — IC 95 % bootstrap [0.667, 0.760] |
| Umbral operativo | 0.398 → recall 0.722, precisión 0.622, F1 0.668 |
| Top 10 % de mayor riesgo | 83.0 % de precisión, lift 3.13× |
| Top 20 % de mayor riesgo | captura el 54 % de las bajas con 72 % de acierto |

**Advertencia importante:** la mejora sobre la línea base depende casi por completo de `Number of Referrals` y de la ubicación (`Zip Code`, latitud, longitud), variables de las tablas ampliadas de IBM cuya disponibilidad *antes* de la baja no se puede confirmar. Sin ellas el modelo queda al nivel de la línea base (PR-AUC 0.668). Ver [Limitaciones y advertencias](#limitaciones-y-advertencias).

---

## Datos

| Archivo | Contenido | Uso |
|---|---|---|
| `WA_Fn-UseC_-Telco-Customer-Churn.csv` | Datos base: demografía, servicios contratados, contrato, cargos y la variable objetivo `Churn` | Base del proyecto (19 variables) |
| `Telco_customer_churn_services.xlsx` | Referidos, ofertas, consumo de datos, reembolsos, ingresos, etc. | 11 variables candidatas |
| `Telco_customer_churn_location.xlsx` | Ciudad, código postal, latitud y longitud | 4 variables candidatas |
| `Telco_customer_churn_population.xlsx` | Población por código postal | 1 variable candidata |
| `Telco_customer_churn_status.xlsx` | Estado del cliente, motivo de baja, puntaje de churn | **Excluido por completo** (revela la respuesta) |

Total de variables candidatas: **35** (19 base + 11 servicios + 4 ubicación + 1 población).

Las columnas `Satisfaction Score`, `Churn Score`, `Customer Status`, `Churn Category` y `Churn Reason` ni siquiera se cargan: solo existen después de la baja o la predicen casi perfecto.

---

## Cómo ejecutarlo

1. Abre el notebook en Google Colab.
2. Sube a la carpeta de trabajo (`/content`) los 4 archivos de datos: el CSV y los 3 Excel (`services`, `location`, `population`).
3. Ejecuta las celdas en orden. En Colab normalmente solo faltan `catboost` y `optuna`; la primera celda los instala si hace falta.
4. Los cálculos pesados (importancia, selección, Optuna, validación cruzada) **guardan puntos de control en disco** (`ckpt_*.csv` y `optuna_g3_final.db`). Si Colab se desconecta, al volver a ejecutar se retoma donde quedó.
5. Si cambias variables, folds o código, pon `REINICIAR = True` en la primera celda para borrar los puntos de control.

### Archivos que genera

| Archivo | Qué contiene |
|---|---|
| `outputs/01_comparativa_modelos.png` | Comparativa de modelos / auditoría y PR-AUC por etapa |
| `outputs/02_matriz_confusion_final.png` | Matriz de confusión de la evaluación final en `X_test` |
| `outputs/03_curva_roc_final.png` | Curva ROC / evaluación final en `X_test` |
| `outputs/04_importancia_variables.png` | Importancia de variables e impacto en negocio |
| `resultados_optuna.csv` | Mejor ensayo de cada algoritmo |
| `resultados_comparacion_final.csv` | Comparación en 25 folds nuevos |
| `resultados_sensibilidad.csv` | Ablación sin referidos / sin ubicación |
| `resultados_test_final.csv` y `resultados_test_top_riesgo.csv` | Resultados únicos sobre `X_test` |
| `mejores_parametros.json` | Hiperparámetros de cada algoritmo |
| `variables_seleccionadas_clustering.txt` | Lista final de 17 variables |
| `modelo_churn_g3.joblib` | Modelo, calibrador, umbral y reglas de preprocesamiento listos para un dashboard |

---

## Herramientas utilizadas y por qué

| Librería | Para qué se usó |
|---|---|
| **pandas / numpy** | Lectura, unión y limpieza de las tablas; cálculos numéricos |
| **openpyxl** | Leer los archivos `.xlsx` con `pd.read_excel` |
| **scikit-learn** | Partición train/test, validación cruzada (`StratifiedKFold`, `RepeatedStratifiedKFold`, `StratifiedGroupKFold`), métricas, información mutua, regresión logística, calibración isotónica, `Pipeline`, `ColumnTransformer`, `StandardScaler`, `OneHotEncoder` |
| **CatBoost** | Algoritmo de árboles que maneja variables categóricas de forma nativa; también es el modelo de referencia para medir importancia y para la selección de variables |
| **LightGBM** | Algoritmo de *gradient boosting* rápido, candidato en la comparación |
| **XGBoost** | Otro candidato de *boosting* (con `enable_categorical`); resultó el ganador |
| **Optuna** | Búsqueda automática de hiperparámetros (muestreador TPE). El estudio se guarda en SQLite para poder retomarlo |
| **matplotlib** | Los gráficos para las diapositivas / reportes (PNG a 300 dpi) |
| **joblib** | Guardar el paquete final del modelo |
| **hashlib** | Firma MD5 de la configuración para evitar mezclar puntos de control viejos con datos distintos |

**¿Por qué cuatro algoritmos?** Para no depender de una sola familia de modelos: tres de *boosting* (CatBoost, LightGBM, XGBoost) y una regresión logística con penalización Elastic Net, que es simple, interpretable y sirve de contraste.

**¿Por qué árboles poco profundos y penalizaciones fuertes?** Porque el objetivo es **evitar el sobreajuste**. Los rangos de búsqueda fuerzan árboles de profundidad 2–6 y regularización alta (`l2_leaf_reg`, `reg_lambda`, `min_child_samples`, `subsample`, `C`).

---

## Métricas

| Métrica | Qué mide | Por qué se usa |
|---|---|---|
| **PR-AUC** | Qué tan bien el modelo ordena a los clientes que se van, resumiendo la curva Precisión–Recall | Es la **métrica principal**: la clase de bajas es minoritaria (~27 %) y la exactitud (*accuracy*) engaña en datos desbalanceados |
| **Brecha Train–Val** | Diferencia entre el PR-AUC en entrenamiento y en validación | Indicador de sobreajuste |
| **Brier score** | Error cuadrático de las probabilidades (menor es mejor) | Evalúa la calidad de las probabilidades, no solo el orden |
| **ECE** | Error de calibración esperado (10 intervalos) | Mide si "70 %" realmente significa que ~70 % se va |
| **Precisión / Recall / F1** | Aciertos entre los alertados / bajas detectadas / balance de ambos | Evaluar el umbral de decisión |
| **Lift** | Cuántas veces mejor que elegir al azar al contactar a un grupo | Traduce el modelo a impacto de negocio |

---

## Metodología paso a paso

### 0. Partición de los datos

Partición **estratificada 80/20** (`train_test_split`, `random_state=42`): 5634 clientes de entrenamiento y 1409 de prueba, manteniendo la misma proporción de bajas. **Todas** las decisiones (qué variables usar, qué hiperparámetros, qué umbral) se toman solo con `X_train`. El conjunto de prueba se usa **una única vez**, al final.

### 1. Auditoría de fuga de datos

La *fuga de datos* ocurre cuando el modelo usa información que no estaría disponible al momento de predecir (o que revela la respuesta). Se comprobó con los datos de entrenamiento:

| Revisión | Resultado | Decisión |
|---|---|---|
| `Quarter` | 1 solo valor (Q3) | Se excluye: constante |
| `Contract` de services ≠ CSV | 212 clientes, **churn 0 %** (resto 28 %) | Se excluye: contradice al CSV y separa la respuesta |
| `Internet Type = Cable` con fibra en el CSV | 42 clientes, **churn 100 %** | Se excluye: contradice al CSV y separa la respuesta |
| `Tenure in Months` = `tenure` | 99.9 % iguales | Se excluye: columna repetida |
| `Total Charges` = `TotalCharges` | 99.9 % iguales | Se excluye: columna repetida |
| `Total Revenue` vs `TotalCharges` | Casi idéntica (Spearman 0.98) | Se filtra en la selección |
| `Referred a Friend` = (`Number of Referrals` > 0) | 100 % | Se filtra en la selección |

La conclusión es que la tabla `services` se generó conociendo el resultado. Además, para las variables que **sí** se conservan hay dos alertas:

| Patrón | Valor |
|---|---|
| Churn en San Diego vs resto de ciudades | 66.5 % vs 24.8 % |
| Churn con 0 / 1 / 2 o más referidos | 32.4 % / 46.4 % / 5.5 % (no es monótono) |

Se dejaron entrar porque la estrategia aprobada lo pedía, pero luego se mide cuánto depende el resultado de ellas.

![Comparativa de modelos](outputs/01_comparativa_modelos.png)

### 2. Selección de variables (todo dentro de `X_train`)

Con validación cruzada de 5 folds (`StratifiedKFold`, semilla 2027), en tres pasos:

**Paso 1 — Filtro de colinealidad.** Se elimina una variable si es función exacta de otra, suma exacta de otras, o si dos variables son casi idénticas (**Spearman ≥ 0.95** para numéricas, **V de Cramér ≥ 0.90** para categóricas); en ese caso se conserva la que más información mutua tiene con el churn (`mutual_info_classif`).

| Variable eliminada | Motivo |
|---|---|
| `Referred a Friend` | Se deduce exactamente de `Number of Referrals` |
| `Total Revenue` | Spearman 0.98 con `TotalCharges` |
| `City` | V de Cramér 0.94 con `Zip Code` |

Pasó de 35 a **32 variables**.

**Paso 2 — Importancia de variables.** En cada fold se entrena CatBoost y se miden dos cosas: su **importancia interna** y la **importancia por permutación** (cuánto cae el PR-AUC en validación al barajar la variable, 3 repeticiones). Se promedian los rankings de ambas medidas.

| Variable | Caída de PR-AUC (permutación) |
|---|---|
| `Number of Referrals` | 0.0920 |
| `InternetService` | 0.0682 |
| `Contract` | 0.0598 |
| `Zip Code` | 0.0487 |
| `tenure` | 0.0305 |

Con importancia ≤ 0 (ruido): `DeviceProtection` y `PhoneService`.

**Paso 3 — Selección secuencial.** Se agregan las variables una a una en el orden del ranking y se mide el PR-AUC de train y validación para cada tamaño. Se elige el **conjunto más pequeño** cuyo PR-AUC de validación queda a menos de 0.003 del máximo y cuya brecha no supera la del modelo completo.

Resultado: **17 variables** (máximo PR-AUC de validación 0.7568).

| Modelo (CatBoost de referencia, 5 folds) | Variables | PR-AUC Train | PR-AUC Val | Brecha |
|---|---|---|---|---|
| Base | 19 | 0.7155 | 0.6698 | 0.0458 |
| Ampliado filtrado | 32 | 0.8079 | 0.7553 | 0.0526 |
| Después de la selección | 17 | 0.7948 | 0.7543 | 0.0404 |

<details>
<summary>Las 17 variables seleccionadas</summary>

1. Number of Referrals *(services)*
2. InternetService
3. Contract
4. Zip Code *(location)*
5. tenure
6. PaymentMethod
7. Total Long Distance Charges *(services)*
8. TotalCharges
9. MonthlyCharges
10. Partner
11. Latitude *(location)*
12. PaperlessBilling
13. Longitude *(location)*
14. Avg Monthly GB Download *(services)*
15. StreamingTV
16. MultipleLines
17. Streaming Music *(services)*

Siete provienen de las tablas ampliadas de IBM; el resto, del CSV original.
</details>

> La selección se hizo con los mismos folds en los que se mide su resultado, así que ese PR-AUC es algo optimista. Por eso se vuelve a medir con folds nuevos más abajo.

![Importancia de variables](outputs/04_importancia_variables.png)

### 3. Modelado y ajuste con Optuna

Se ajustan los cuatro algoritmos sobre las 17 variables, con validación cruzada de 5 folds (semilla 31415).

- **Función objetivo:** PR-AUC de validación **menos una penalización** cuando la brecha train–val supera 0.05. Así Optuna no premia modelos que solo memorizan.
- **Ensayos:** CatBoost 20, LightGBM 40, XGBoost 25, regresión logística 30.
- **Almacenamiento:** el estudio se guarda en `optuna_g3_final.db` y se retoma solo si se interrumpe.

| Algoritmo | PR-AUC Train | PR-AUC Val | Brecha |
|---|---|---|---|
| CatBoost | 0.8020 | 0.7511 | 0.0510 |
| LightGBM | 0.7910 | 0.7410 | 0.0500 |
| XGBoost | 0.7914 | 0.7532 | 0.0382 |
| Regresión logística (Elastic Net) | 0.7349 | 0.7238 | 0.0111 |

Estos números salen de los mismos folds donde Optuna eligió los parámetros, así que son optimistas.

### 4. Confirmación en 25 folds nuevos

Para comparar de forma justa se reevalúa cada candidato en **25 folds nuevos** (`RepeatedStratifiedKFold`, 5 folds × 5 repeticiones, semilla 90210), los mismos con los que se obtuvo la línea base de 0.6696. "Folds ganados" cuenta en cuántos de los 25 el modelo supera a la línea base.

| Modelo | Variables | PR-AUC Train | PR-AUC Val | Brecha | Dif. vs base | Folds ganados |
|---|---|---|---|---|---|---|
| Línea base 19 variables (CatBoost ref.) | 19 | 0.7141 | 0.6696 | 0.0444 | 0.0000 | 0/25 |
| Ampliado filtrado (CatBoost ref.) | 32 | 0.8090 | 0.7529 | 0.0561 | +0.0833 | 25/25 |
| Seleccionado (CatBoost ref.) | 17 | 0.7966 | 0.7516 | 0.0451 | +0.0819 | 25/25 |
| CatBoost afinado | 17 | 0.7985 | 0.7465 | 0.0520 | +0.0769 | 25/25 |
| LightGBM afinado | 17 | 0.7911 | 0.7399 | 0.0512 | +0.0703 | 25/25 |
| **XGBoost afinado** | 17 | 0.7917 | **0.7526** | **0.0391** | +0.0830 | 25/25 |
| Regresión logística regularizada | 17 | 0.7330 | 0.7251 | 0.0080 | +0.0554 | 25/25 |
| Conservador (sin geografía ni referidos) | 13 | 0.7286 | 0.6674 | 0.0613 | −0.0023 | 11/25 |

**Ganador: XGBoost afinado** (mejor PR-AUC de validación entre los cuatro algoritmos afinados; en caso de empate, menor brecha).

<details>
<summary>Hiperparámetros congelados del ganador</summary>

```json
{
  "n_estimators": 500,
  "learning_rate": 0.0249,
  "max_depth": 2,
  "min_child_weight": 18,
  "subsample": 0.5013,
  "colsample_bytree": 0.7494,
  "reg_lambda": 7.84,
  "reg_alpha": 0.0911,
  "gamma": 1.11,
  "max_cat_threshold": 25
}
```
</details>

### 5. Calibración y umbral operativo

Con las predicciones *out-of-fold* del modelo ganador sobre `X_train`, se comparan calibración **sigmoide (Platt)** e **isotónica** usando *Brier score* y *ECE*.

- **Calibrador elegido:** **Sigmoide**, por ofrecer probabilidades bien calibradas sin sobreajustar los extremos.
- **Umbral operativo:** **`0.398`** (redondeado a `0.40` en el dashboard), seleccionado sobre `X_train` para equilibrar la captura de bajas (*recall*) y la precisión de las alertas comerciales.

### 6. Evaluación final en `X_test`

El conjunto de prueba (`1.409` clientes, `374` bajas) se evalúa **una única vez** con el modelo congelado y calibrado:

- **PR-AUC:** **0.716** (IC 95 % bootstrap: `[0.667, 0.760]`).
- **Con umbral `0.398`:** Recall **0.722**, Precisión **0.622**, F1 **0.668**.
- **Top 10 % de riesgo (141 clientes):** **83.0 %** de precisión, capturando el **31.3 %** de todas las bajas (*Lift* **3.13×**).
- **Top 20 % de riesgo (282 clientes):** **72.0 %** de precisión, capturando el **54.0 %** de todas las bajas.
- **Top 30 % de riesgo (423 clientes):** captura el **70.1 %** de las bajas totales.

![Matriz de confusión final](outputs/02_matriz_confusion_final.png)

![Curva ROC final](outputs/03_curva_roc_final.png)

---

## Limitaciones y advertencias

1. **Dependencia de variables ampliadas:** El análisis de ablación demuestra que casi toda la ganancia sobre la línea base proviene de `Number of Referrals` y de la ubicación (`Zip Code`, `Latitude`, `Longitude`). Sin ellas (modelo conservador de 13 variables), el PR-AUC vuelve a `0.6674`. Antes de llevar el modelo a producción, el negocio debe confirmar que el conteo de referidos se registra *antes* del evento de baja.
2. **Sensibilidad geográfica:** En el dataset de IBM, ciertos códigos postales (como San Diego, con 66.5 % de churn) concentran tasas atípicas de abandono. Al evaluar con `StratifiedGroupKFold` agrupando por `Zip Code`, el rendimiento cae ligeramente, lo que indica que el modelo puede perder precisión si la empresa se expande a zonas geográficas nuevas no vistas en entrenamiento.
3. **Uso operativo:** El paquete `modelo_churn_g3.joblib` encapsula el preprocesamiento, el clasificador, el calibrador y el umbral operativo para integrarse directamente con el motor de segmentación y el dashboard comercial.
