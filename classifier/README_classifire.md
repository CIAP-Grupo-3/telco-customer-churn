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

**Advertencia importante:** la mejora sobre la línea base depende casi por completo de `Number of Referrals` y de la ubicación (`Zip Code`, latitud, longitud), variables de las tablas ampliadas de IBM cuya disponibilidad *antes* de la baja no se puede confirmar. Sin ellas el modelo queda al nivel de la línea base (PR-AUC 0.668). Ver [Limitaciones](#limitaciones-y-advertencias).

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

## Cómo ejecutarlo

1. Abre el notebook en Google Colab.
2. Sube a la carpeta de trabajo (`/content`) los 4 archivos de datos: el CSV y los 3 Excel (`services`, `location`, `population`).
3. Ejecuta las celdas en orden. En Colab normalmente solo faltan `catboost` y `optuna`; la primera celda los instala si hace falta.
4. Los cálculos pesados (importancia, selección, Optuna, validación cruzada) **guardan puntos de control en disco** (`ckpt_*.csv` y `optuna_g3_final.db`). Si Colab se desconecta, al volver a ejecutar se retoma donde quedó.
5. Si cambias variables, folds o código, pon `REINICIAR = True` en la primera celda para borrar los puntos de control.

### Archivos que genera

| Archivo | Qué contiene |
|---|---|
| `graficos/01_auditoria_y_sobreajuste.png` | PR-AUC en train y validación por etapa |
| `graficos/02_feature_selection_importancia.png` | Importancia de las variables seleccionadas |
| `graficos/03_evaluacion_final_test.png` | Curva Precision–Recall y matrices de confusión en X_test |
| `graficos/04_impacto_negocio_top_riesgo.png` | Bajas capturadas al contactar el Top 10/20/30 % |
| `resultados_optuna.csv` | Mejor ensayo de cada algoritmo |
| `resultados_comparacion_final.csv` | Comparación en 25 folds nuevos |
| `resultados_sensibilidad.csv` | Ablación sin referidos / sin ubicación |
| `resultados_test_final.csv` y `resultados_test_top_riesgo.csv` | Resultados únicos sobre X_test |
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
| **matplotlib** | Los cuatro gráficos para las diapositivas (PNG a 300 dpi) |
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
| `Total Revenue` = cargos − reembolsos + extras + larga distancia | 100 % de las filas | Se filtra en la selección |
| `Referred a Friend` = (`Number of Referrals` > 0) | 100 % | Se filtra en la selección |

La conclusión es que la tabla `services` se generó conociendo el resultado. Además, para las variables que **sí** se conservan hay dos alertas:

| Patrón | Valor |
|---|---|
| Churn en San Diego vs resto de ciudades | 66.5 % vs 24.8 % |
| Churn con 0 / 1 / 2 o más referidos | 32.4 % / 46.4 % / 5.5 % (no es monótono) |

Se dejaron entrar porque la estrategia aprobada lo pedía, pero luego se mide cuánto depende el resultado de ellas.

![Auditoría y sobreajuste](graficos/01_auditoria_y_sobreajuste.png)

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

![Importancia de variables](graficos/02_feature_selection_importancia.png)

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

### 5. Sensibilidad: ¿de qué depende la mejora?

Mismo modelo ganador y mismos 25 folds, quitando las variables que la auditoría marcó como dudosas:

| Variante | Variables | PR-AUC Val | Dif. vs base | Folds ganados |
|---|---|---|---|---|
| Ganador con todas las seleccionadas | 17 | 0.7526 | +0.0830 | 25/25 |
| Sin `Number of Referrals` | 16 | 0.7065 | +0.0369 | 25/25 |
| Sin ubicación (Zip Code, latitud, longitud) | 14 | 0.7225 | +0.0529 | 24/25 |
| **Sin referidos ni ubicación** | 13 | **0.6677** | −0.0020 | 11/25 |

**Lectura:** al quitar referidos y ubicación, el modelo vuelve al nivel de la línea base (0.670). La mejora depende de esas variables.

**Prueba de estrés geográfica.** Con `StratifiedGroupKFold` agrupado por `Zip Code`, cada código postal queda completo en train *o* en validación (zonas no vistas):

| | PR-AUC |
|---|---|
| Train | 0.7953 |
| Validación (Zip Codes no vistos) | 0.7230 |
| Brecha | 0.0723 (vs 0.0391 en los 25 folds) |

Muestra que la señal de ubicación se debilita en zonas nuevas. Es solo diagnóstico: el 99.4 % de los clientes de `X_test` tiene un código postal que sí aparece en entrenamiento.

### 6. Calibración y umbral operativo

Un modelo puede ordenar bien a los clientes pero dar probabilidades poco realistas. Con el modelo ganador se generan **probabilidades fuera de muestra** (*out-of-fold*) en `X_train` y se comparan tres opciones, ajustando cada calibrador en folds distintos a los que se evalúan:

| Método | PR-AUC | Brier | ECE |
|---|---|---|---|
| Sin calibrar | 0.7499 | 0.1154 | 0.0125 |
| **Sigmoide (Platt)** | 0.7493 | **0.1152** | **0.0079** |
| Isotónica | 0.7377 | 0.1166 | 0.0117 |

Se elige la **sigmoide** (menor Brier y ECE).

**Umbral operativo:** el que maximiza el F1 sobre las probabilidades calibradas de validación → **0.398**. En validación: F1 0.693, precisión 0.663, recall 0.726, 29.0 % de clientes contactados.

### 7. Evaluación final única sobre X_test

Se entrena el modelo ganador **una sola vez** con todo `X_train`, con parámetros, calibrador y umbral ya congelados, y se evalúa en `X_test`. No se vuelve a ajustar nada después de ver este resultado.

| | Umbral 0.50 | Umbral operativo (0.398) |
|---|---|---|
| **PR-AUC** | 0.7160 | 0.7160 |
| Brier | 0.1220 | 0.1220 |
| ECE | 0.0161 | 0.0161 |
| F1 | 0.6424 | 0.6683 |
| Precisión | 0.6755 | 0.6221 |
| Recall | 0.6123 | 0.7219 |
| % contactado | 24.1 % | 30.8 % |
| Verdaderos negativos | 925 | 871 |
| Falsos positivos | 110 | 164 |
| Falsos negativos | 145 | 104 |
| Verdaderos positivos | 229 | 270 |

(PR-AUC, Brier y ECE no dependen del umbral.)

**Incertidumbre.** Bootstrap de las mismas predicciones (2000 remuestreos): PR-AUC **0.716, IC 95 % [0.667, 0.760]**, con solo 374 bajas en la prueba. El valor de validación cruzada (0.753) cae dentro de ese intervalo.

![Evaluación final](graficos/03_evaluacion_final_test.png)

**Impacto de negocio: contactar solo a los clientes de mayor riesgo**

| Top de riesgo | Clientes contactados | Bajas capturadas | % de bajas capturadas | Precisión | Lift vs azar |
|---|---|---|---|---|---|
| 10 % | 141 | 117 | 31.3 % | 83.0 % | 3.13× |
| 20 % | 282 | 202 | 54.0 % | 71.6 % | 2.70× |
| 30 % | 423 | 262 | 70.1 % | 61.9 % | 2.33× |

![Impacto de negocio](graficos/04_impacto_negocio_top_riesgo.png)

**¿Por qué X_test (0.716) queda por debajo de la validación cruzada (0.753)?** Lo más probable es una combinación de: (a) la varianza de un único conjunto de prueba con 374 bajas; (b) el optimismo acumulado de elegir variables e hiperparámetros sobre `X_train`; y (c) la dependencia de variables no validadas (referidos y ubicación).

### 8. Preparación de datos e inferencia sobre clientes nuevos

El notebook exporta el modelo y las reglas de preprocesamiento para poder usarlos en un dashboard o con datos nuevos:

- **`modelo_churn_g3.joblib`** guarda el modelo, el calibrador (sigmoide), el umbral (0.398), la lista de variables, las categorías exactas del entrenamiento y las reglas de limpieza.
- **`preparar_datos_churn` / `predecir_churn`** limpian datos crudos (`TotalCharges` vacío en clientes nuevos, `Zip Code` como `90001.0`, "No internet service" → "No", categorías nunca vistas → nulo) y devuelven probabilidad cruda, probabilidad calibrada y alerta.
- **Verificación de extremo a extremo:** las predicciones del paquete cargado desde disco coinciden con las de la sección 7 (diferencia máxima 0.0) y generan 434 alertas sobre 1409 clientes.
- **Demostración:** se simulan 3 clientes "sucios" llegando desde producción (uno con `TotalCharges` en blanco, tenure 0 y un código postal nunca visto). El pipeline los procesa sin errores y devuelve probabilidades de 0.16, 0.71 y 0.01.

---

## Reproducibilidad

| Elemento | Detalle |
|---|---|
| Semilla global | `SEED = 42` (partición, modelos, bootstrap) |
| Folds de selección de variables | `random_state=2027` |
| Folds de Optuna | `random_state=31415` |
| Folds de confirmación (5×5) | `random_state=90210` |
| Probabilidades fuera de muestra | `random_state=777` |
| Prueba geográfica | `random_state=2031` |
| Puntos de control | `ckpt_*.csv` y `optuna_g3_final.db` (se retoma si Colab se desconecta) |
| Protección contra mezclas | Firma MD5 de variables + semilla + partición; si cambia, el notebook se detiene y pide `REINICIAR = True` |
| Memoria | Un solo DataFrame con tipos livianos (`X_train` ≈ 0.7 MB); los Excel se liberan tras la unión |

## Conclusiones y recomendaciones

1. **Rendimiento honesto:** PR-AUC 0.716 en X_test (IC 95 % 0.667–0.760). Esta es la cifra que debe reportarse.
2. **Segmentos con más churn en entrenamiento:** contrato mensual (43 %), fibra óptica (42 %) y clientes con 12 meses o menos (47 %).
3. **Acciones sugeridas:** ofrecer cambio a contrato anual, reforzar el servicio de fibra óptica y acompañar a los clientes nuevos durante su primer año.
4. **Campaña de retención:** contactar al 20 % de mayor riesgo captura el 54 % de las bajas con 72 % de acierto.

## Limitaciones y advertencias

- **Variables sin validación temporal.** Las tablas ampliadas de IBM son una fotografía trimestral (Q3) sin fecha por variable. No se puede confirmar que `Number of Referrals`, `Offer` o la ubicación existieran antes de la baja. La auditoría indica que esas tablas se generaron conociendo el resultado, por lo que **no se puede descartar fuga** en las columnas conservadas.
- **La mejora es exploratoria.** Sin referidos ni ubicación, el PR-AUC es 0.668 (línea base 0.670). La versión defendible sin confirmación de negocio es la conservadora; confirmar con el área correspondiente que esas variables se conocen antes de la baja **antes de llevar el modelo a producción**.
- **La línea base no se midió en X_test**, solo en validación cruzada, por lo que no es comparable con el PR-AUC de prueba. La mejora está medida únicamente en validación cruzada.
- **Prueba pequeña.** Con 374 bajas, el PR-AUC de prueba tiene un intervalo amplio (±0.04).
- **Umbral por F1.** El umbral operativo maximiza el F1 y no incorpora costos de la oferta de retención ni el valor del cliente.
- **Selección e hiperparámetros** se hicieron sobre `X_train`; aun con folds nuevos, parte del optimismo es inevitable.

## Autoría

Grupo 3 — *(agrega aquí los nombres de los integrantes, la materia y el año)*.
