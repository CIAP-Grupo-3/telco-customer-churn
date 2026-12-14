import json
import os
import sys
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

try:
    import shap
    TIENE_SHAP = True
except ImportError:
    TIENE_SHAP = False

# Cambia a "dark" si quieres toda la app en modo oscuro
TEMA_FIJO = "light"

st.set_page_config(page_title="Retención de Clientes · G3 CIAP", layout="wide")
try:
    st._config.set_option("theme.base", TEMA_FIJO)
except Exception:
    pass

UMBRAL_DECISION = 0.398

ETIQUETAS_VARIABLES = {
    "tenure": "Antigüedad (meses)",
    "MonthlyCharges": "Cargo mensual ($)",
    "TotalCharges": "Cargo total ($)",
    "Contract": "Tipo de contrato",
    "InternetService": "Servicio de internet",
    "PaymentMethod": "Método de pago",
    "PaperlessBilling": "Facturación electrónica",
    "OnlineSecurity": "Seguridad en línea",
    "Dependents": "Dependientes",
    "TechSupport": "Soporte técnico",
    "Partner": "Pareja",
    "SeniorCitizen": "Adulto mayor",
    "StreamingTV": "TV por streaming",
    "StreamingMovies": "Películas por streaming",
    "MultipleLines": "Múltiples líneas",
    "Number of Referrals": "N.º de referidos",
    "Offer": "Oferta",
    "Avg Monthly Long Distance Charges": "Cargo prom. larga distancia",
    "Avg Monthly GB Download": "Descarga prom. (GB)",
    "Streaming Music": "Música en streaming",
    "Unlimited Data": "Datos ilimitados",
    "Total Refunds": "Reembolsos totales",
    "Total Extra Data Charges": "Cargos extra por datos",
    "Total Long Distance Charges": "Cargos larga distancia",
    "Zip Code": "Código postal",
    "Latitude": "Latitud",
    "Longitude": "Longitud",
    "Population": "Población",
}

SERV_COLS = [
    "Referred a Friend", "Number of Referrals", "Offer",
    "Avg Monthly Long Distance Charges", "Avg Monthly GB Download",
    "Streaming Music", "Unlimited Data", "Total Refunds",
    "Total Extra Data Charges", "Total Long Distance Charges", "Total Revenue"
]
UBIC_COLS = ["City", "Zip Code", "Latitude", "Longitude"]

ESTRATEGIAS_GRID = [
    {
        "id": "optimizacion_plan",
        "titulo": "Plan de Menor Costo",
        "segmento": "Fuga por Precio / Consumo Básico",
        "accion": "Ajustar el plan a un nivel de menor cuota mensual o retirar adicionales sin uso para aliviar el gasto recurrente.",
        "como_sirve": (
            "Reduce de forma directa la presión sobre la factura mensual cuando el costo percibido es un factor de salida; "
            "al cliente le sirve porque paga solo por lo que realmente usa y al negocio porque conserva la cuenta activa."
        ),
        "color": "#008bfb",
        "svg": '<svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="#008bfb" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="12" y1="1" x2="12" y2="23"/><path d="M17 5H9.5a3.5 3.5 0 0 0 0 7h5a3.5 3.5 0 0 1 0 7H6"/></svg>'
    },
    {
        "id": "onboarding_pago",
        "titulo": "Débito Automático y Pago Fácil",
        "segmento": "Ingreso Reciente / Pago Manual",
        "accion": "Facilitar el cobro mediante débito automático o ajuste de fecha de pago junto con beneficios de domiciliación.",
        "como_sirve": (
            "Evita fricciones operativas, olvidos o cobros en momentos poco favorables, especialmente en clientes con menor "
            "antigüedad o pago manual; al cliente le da comodidad y previsibilidad, y reduce el riesgo de baja por gestión de pago."
        ),
        "color": "#f59e0b",
        "svg": '<svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="#f59e0b" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="2" y="5" width="20" height="14" rx="2"/><line x1="2" y1="10" x2="22" y2="10"/><path d="M7 15h.01"/><path d="M11 15h2"/></svg>'
    },
    {
        "id": "contrato_fibra",
        "titulo": "Contrato Anual + Soporte Inmediato",
        "segmento": "Fuga Temprana Alto Valor",
        "accion": "Estabilizar la tarifa con un acuerdo anual promocional y resolver o priorizar cualquier incidencia de servicio.",
        "como_sirve": (
            "En clientes de mayor cargo mensual o etapas tempranas, las alzas de tarifa o la fricción técnica suelen detonar "
            "la fuga; esta combinación protege el valor de la cuenta y le brinda al cliente estabilidad de precio y respaldo."
        ),
        "color": "#ff0051",
        "svg": '<svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="#ff0051" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="M12 8v4"/><path d="M12 16h.01"/></svg>'
    },
    {
        "id": "fidelizacion_base",
        "titulo": "Beneficio por Antigüedad",
        "segmento": "Fuga de Clientes Veteranos",
        "accion": "Reconocer la permanencia del cliente con una mejora de paquete o ventaja exclusiva sin subir su cuota actual.",
        "como_sirve": (
            "Los clientes con mayor antigüedad esperan reconocimiento por su historial; darle más valor sin subir la cuota "
            "refuerza el vínculo y previene que busquen alternativas percibiendo falta de retribución."
        ),
        "color": "#10b981",
        "svg": '<svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="#10b981" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"/></svg>'
    }
]


def formatear_valor_perfil(val):
    texto = str(val).strip()
    return texto.replace("-", " ")


@st.cache_data
def cargar_dataset_unificado(base_dir="."):
    ruta_csv = os.path.join(base_dir, "WA_Fn-UseC_-Telco-Customer-Churn.csv")
    ruta_ser = os.path.join(base_dir, "Telco_customer_churn_services.xlsx")
    ruta_loc = os.path.join(base_dir, "Telco_customer_churn_location.xlsx")
    ruta_pop = os.path.join(base_dir, "Telco_customer_churn_population.xlsx")

    if not os.path.exists(ruta_csv):
        return pd.read_csv(os.path.join(base_dir, "G3_clientes_demo.csv"))

    df = pd.read_csv(ruta_csv)
    if "TotalCharges" in df.columns and df["TotalCharges"].dtype == object:
        df["TotalCharges"] = pd.to_numeric(
            df["TotalCharges"].astype(str).str.strip().replace("", np.nan),
            errors="coerce",
        )
        if "tenure" in df.columns:
            df.loc[df["TotalCharges"].isna() & (df["tenure"] == 0), "TotalCharges"] = 0.0

    if os.path.exists(ruta_ser):
        df_ser = pd.read_excel(ruta_ser).rename(columns={"Customer ID": "customerID"})
        ser_disp = ["customerID"] + [c for c in SERV_COLS if c in df_ser.columns and c != "customerID"]
        df = df.merge(df_ser[ser_disp].drop_duplicates("customerID"), on="customerID", how="left")

    if os.path.exists(ruta_loc):
        df_loc = pd.read_excel(ruta_loc).rename(columns={"Customer ID": "customerID"})
        loc_disp = ["customerID"] + [c for c in UBIC_COLS if c in df_loc.columns and c != "customerID"]
        df = df.merge(df_loc[loc_disp].drop_duplicates("customerID"), on="customerID", how="left")

    if "Zip Code" in df.columns and os.path.exists(ruta_pop):
        df_pop = pd.read_excel(ruta_pop)
        if "Zip Code" in df_pop.columns and "Population" in df_pop.columns:
            df["Zip Code"] = df["Zip Code"].astype("string").str.strip().str.replace(r"\.0$", "", regex=True)
            df_pop["Zip Code"] = df_pop["Zip Code"].astype("string").str.strip().str.replace(r"\.0$", "", regex=True)
            df = df.merge(df_pop[["Zip Code", "Population"]].drop_duplicates("Zip Code"), on="Zip Code", how="left")

    if "Offer" in df.columns:
        df["Offer"] = df["Offer"].fillna("None")
    if "SeniorCitizen" in df.columns:
        df["SeniorCitizen"] = df["SeniorCitizen"].astype(str)

    for c in df.select_dtypes(include=["object", "string"]).columns:
        if c != "customerID":
            df[c] = df[c].replace({"No internet service": "No", "No phone service": "No"})

    return df


def preparar_datos_churn(df_entrada: pd.DataFrame, paquete: dict) -> pd.DataFrame:
    features = paquete["features"]
    faltantes = [c for c in features if c not in df_entrada.columns]
    if faltantes:
        raise ValueError(f"Faltan columnas requeridas para predecir: {faltantes}")

    df_proc = df_entrada[features].copy()
    reglas = paquete.get("preprocesamiento", {})

    for col in reglas.get("cols_a_str", []):
        if col in df_proc.columns:
            df_proc[col] = (
                df_proc[col]
                .astype("string")
                .str.strip()
                .str.replace(r"\.0$", "", regex=True)
            )

    for col, valor in reglas.get("fillna_str", {}).items():
        if col in df_proc.columns:
            df_proc[col] = df_proc[col].astype("string").str.strip().fillna(valor)

    for col in paquete.get("num_cols", []):
        s_num = df_proc[col]
        if s_num.dtype == object or pd.api.types.is_string_dtype(s_num):
            s_num = s_num.astype("string").str.strip().replace("", np.nan)
        df_proc[col] = pd.to_numeric(s_num, errors="coerce")

    if "TotalCharges" in df_proc.columns and "tenure" in df_proc.columns:
        mask_nuevo = df_proc["TotalCharges"].isna() & (df_proc["tenure"] == 0)
        df_proc.loc[mask_nuevo, "TotalCharges"] = 0.0

    reemplazos = reglas.get("reemplazos_globales_cat", {})
    for col, categorias in paquete.get("cat_categories", {}).items():
        s = df_proc[col].astype("string").str.strip().replace(reemplazos)
        serie = s.astype(object).where(s.notna(), np.nan)
        df_proc[col] = pd.Categorical(serie, categories=categorias)

    return df_proc


def predecir_probabilidad_calibrada(df_entrada: pd.DataFrame, paquete: dict):
    X_listo = preparar_datos_churn(df_entrada, paquete)
    p_raw = np.asarray(paquete["modelo"].predict_proba(X_listo)[:, 1], dtype=float)

    metodo = paquete.get("metodo_calibracion", "sin_calibrar")
    calibrador = paquete.get("calibrador")
    eps = float(paquete.get("clip_eps", 1e-6))

    if metodo == "sigmoide_logit" and calibrador is not None:
        p_clip = np.clip(p_raw, eps, 1.0 - eps)
        logits = np.log(p_clip / (1.0 - p_clip)).reshape(-1, 1)
        p_cal = np.asarray(calibrador.predict_proba(logits)[:, 1], dtype=float)
    elif metodo == "isotonica" and calibrador is not None:
        p_cal = np.asarray(calibrador.predict(p_raw), dtype=float)
    else:
        p_cal = p_raw

    umbral = float(paquete.get("umbral_operativo", UMBRAL_DECISION))
    return float(p_cal[0]), bool(p_cal[0] >= umbral), umbral, X_listo


def calcular_shap_individual(modelo, X_listo: pd.DataFrame):
    nombres_vars = list(X_listo.columns)
    if TIENE_SHAP:
        try:
            explainer = shap.TreeExplainer(modelo)
            vals = explainer.shap_values(X_listo)
            if isinstance(vals, list):
                vals = vals[-1]
            arr = np.asarray(vals)
            if arr.ndim == 3:
                shap_vals = arr[0, :, -1]
            else:
                shap_vals = arr[0]
            return np.asarray(shap_vals[:len(nombres_vars)], dtype=float), nombres_vars
        except Exception:
            pass

    booster = modelo.get_booster() if hasattr(modelo, "get_booster") else modelo
    dmat = xgb.DMatrix(X_listo, enable_categorical=True)
    contribs = booster.predict(dmat, pred_contribs=True)[0]
    return np.asarray(contribs[:len(nombres_vars)], dtype=float), nombres_vars


def obtener_paleta_tema():
    if TEMA_FIJO == "dark":
        return {
            "es_oscuro": True,
            "fig_bg": "#0e1117",
            "ax_bg": "#0e1117",
            "texto_principal": "#f0f6fc",
            "texto_secundario": "#9da7b3",
            "borde_suave": "rgba(139, 148, 158, 0.25)",
            "borde_mpl": "#30363d",
            "grid_mpl": "#8b949e",
            "cero_mpl": "#8b949e",
            "card_activa_bg": "#161b22",
            "card_inactiva_bg": "#0e1117",
            "perfil_bg": "#161b22",
        }
    return {
        "es_oscuro": False,
        "fig_bg": "#ffffff",
        "ax_bg": "#ffffff",
        "texto_principal": "#1e293b",
        "texto_secundario": "#475569",
        "borde_suave": "rgba(15, 23, 42, 0.16)",
        "borde_mpl": "#cbd5e1",
        "grid_mpl": "#94a3b8",
        "cero_mpl": "#64748b",
        "card_activa_bg": "#f8fafc",
        "card_inactiva_bg": "#ffffff",
        "perfil_bg": "#f8fafc",
    }


def render_barplot_shap(shap_vals, nombres_vars, paleta):
    etiquetas = [ETIQUETAS_VARIABLES.get(v.split("__")[-1], v.split("__")[-1]) for v in nombres_vars]
    orden = np.argsort(np.abs(shap_vals))[::-1]

    vals_ord = shap_vals[orden][::-1]
    labs_ord = [etiquetas[i] for i in orden][::-1]
    colores = ["#ff0051" if v >= 0 else "#008bfb" for v in vals_ord]

    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    fig.patch.set_facecolor(paleta["fig_bg"])
    ax.set_facecolor(paleta["ax_bg"])

    ax.barh(labs_ord, vals_ord, color=colores, height=0.62, edgecolor="none")
    ax.axvline(0, color=paleta["cero_mpl"], linewidth=1.0, linestyle="--")

    ax.tick_params(axis="both", colors=paleta["texto_principal"], labelsize=9.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(paleta["borde_mpl"])
    ax.spines["bottom"].set_color(paleta["borde_mpl"])
    ax.xaxis.grid(True, linestyle=":", alpha=0.35, color=paleta["grid_mpl"])
    ax.set_axisbelow(True)
    ax.set_xlabel("Impacto en la predicción", color=paleta["texto_secundario"], fontsize=9.5)

    max_abs = max(float(np.max(np.abs(vals_ord))) * 1.18, 0.05)
    ax.set_xlim(-max_abs, max_abs)

    elementos_leyenda = [
        Patch(facecolor="#ff0051", edgecolor="none", label="Aumenta la probabilidad de fuga"),
        Patch(facecolor="#008bfb", edgecolor="none", label="Reduce la probabilidad de fuga"),
    ]
    leyenda = ax.legend(
        handles=elementos_leyenda,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.13),
        ncol=2,
        frameon=False,
        fontsize=9,
    )
    for texto_leg in leyenda.get_texts():
        texto_leg.set_color(paleta["texto_principal"])

    plt.tight_layout()
    st.pyplot(fig, width="stretch")
    plt.close(fig)


def _reconstruir_calibrador(meta: dict):
    metodo = meta.get("metodo_calibracion")
    coef = meta.get("coef_calibrador")
    intercept = meta.get("intercept_calibrador")
    if metodo == "sigmoide_logit" and coef is not None and intercept is not None:
        cal = LogisticRegression()
        cal.classes_ = np.array([0, 1])
        cal.coef_ = np.asarray(coef, dtype=float)
        cal.intercept_ = np.asarray(intercept, dtype=float)
        cal.n_features_in_ = cal.coef_.shape[1]
        return cal
    return None


@st.cache_resource
def cargar_recursos():
    paquete = None
    ruta_modelo_json = "modelo_churn_g3.json"
    ruta_meta_json = "meta_churn_g3.json"

    if os.path.exists(ruta_modelo_json) and os.path.exists(ruta_meta_json):
        modelo = xgb.XGBClassifier()
        modelo.load_model(ruta_modelo_json)

        with open(ruta_meta_json, "r", encoding="utf-8") as f:
            meta = json.load(f)

        paquete = {
            "modelo": modelo,
            "algoritmo": meta.get("algoritmo"),
            "calibrador": _reconstruir_calibrador(meta),
            "metodo_calibracion": meta.get("metodo_calibracion", "sin_calibrar"),
            "clip_eps": meta.get("clip_eps", 1e-6),
            "umbral_operativo": meta.get("umbral_operativo", UMBRAL_DECISION),
            "features": meta.get("features", []),
            "cat_cols": meta.get("cat_cols", []),
            "num_cols": meta.get("num_cols", []),
            "cat_categories": meta.get("cat_categories", {}),
            "preprocesamiento": meta.get("preprocesamiento", {}),
            "versiones": meta.get("versiones", {}),
        }

    pipe_cluster = None
    if os.path.exists("G3_pipeline_clustering.joblib"):
        try:
            import g3_cluster_utils
            sys.modules["__main__"].G3KPrototypesClusterer = g3_cluster_utils.G3KPrototypesClusterer
        except Exception:
            pass
        try:
            pipe_cluster = joblib.load("G3_pipeline_clustering.joblib")
        except Exception:
            pipe_cluster = None

    meta_cluster = {}
    if os.path.exists("G3_clusters_metadata.json"):
        with open("G3_clusters_metadata.json", "r", encoding="utf-8") as f:
            meta_cluster = json.load(f)

    return paquete, pipe_cluster, meta_cluster


def asignar_cluster_cliente(cliente_df, pipe_cluster, meta_cluster, df_clusters_test):
    if "customerID" in cliente_df.columns and df_clusters_test is not None and "Cluster" in df_clusters_test.columns:
        cid = str(cliente_df["customerID"].iloc[0])
        match = df_clusters_test[df_clusters_test["customerID"].astype(str) == cid]
        if not match.empty:
            return int(match["Cluster"].iloc[0])

    if pipe_cluster is not None:
        cols_req = meta_cluster.get("columnas_entrada", list(cliente_df.columns))
        cols_disp = [c for c in cols_req if c in cliente_df.columns]
        try:
            return int(pipe_cluster.predict(cliente_df[cols_disp])[0])
        except Exception:
            pass

    contrato = str(cliente_df["Contract"].iloc[0]) if "Contract" in cliente_df.columns else ""
    tenure_val = float(cliente_df["tenure"].iloc[0]) if "tenure" in cliente_df.columns else 12.0
    cargo_val = float(cliente_df["MonthlyCharges"].iloc[0]) if "MonthlyCharges" in cliente_df.columns else 70.0
    if contrato == "Month-to-month" and (tenure_val <= 18 or cargo_val >= 70.0):
        return 0
    if cargo_val < 40.0:
        return 1
    return 2


def elegir_estrategia_id(cluster_id, nombre_cluster, fila_cliente, en_fuga):
    if not en_fuga:
        return None

    texto = str(nombre_cluster).lower()
    if "veterano" in texto:
        return "fidelizacion_base"
    if "básico" in texto or "basico" in texto:
        return "optimizacion_plan"
    if "temprana" in texto or "alto valor" in texto:
        return "contrato_fibra"

    contrato = str(fila_cliente.get("Contract", ""))
    internet = str(fila_cliente.get("InternetService", ""))
    pago = str(fila_cliente.get("PaymentMethod", ""))
    tenure_v = float(fila_cliente.get("tenure", 12))
    cargo_v = float(fila_cliente.get("MonthlyCharges", 70))

    if cluster_id == 0 or (contrato == "Month-to-month" and internet == "Fiber optic"):
        return "contrato_fibra"
    if tenure_v <= 6 or pago == "Electronic check":
        return "onboarding_pago"
    if cargo_v >= 75.0 or cluster_id == 1:
        return "optimizacion_plan"
    return "fidelizacion_base"


def construir_motivo_asignacion(fila_cliente, nombre_cluster) -> str:
    partes = []
    if "tenure" in fila_cliente.index and pd.notna(fila_cliente["tenure"]):
        partes.append(f"antigüedad de {int(float(fila_cliente['tenure']))} meses")
    if "MonthlyCharges" in fila_cliente.index and pd.notna(fila_cliente["MonthlyCharges"]):
        partes.append(f"cargo mensual de ${float(fila_cliente['MonthlyCharges']):.2f}")
    if "Contract" in fila_cliente.index and pd.notna(fila_cliente["Contract"]):
        partes.append(f"contrato {formatear_valor_perfil(fila_cliente['Contract'])}")
    if "PaymentMethod" in fila_cliente.index and pd.notna(fila_cliente["PaymentMethod"]):
        partes.append(f"pago mediante {formatear_valor_perfil(fila_cliente['PaymentMethod'])}")

    resumen_cliente = ", ".join(partes)
    if resumen_cliente:
        return (
            f"Se asignó dentro del segmento «{nombre_cluster}» por su nivel de riesgo de fuga "
            f"y su perfil actual ({resumen_cliente})."
        )
    return f"Se asignó dentro del segmento «{nombre_cluster}» por su nivel de riesgo de fuga y perfil actual."


def render_perfil_cliente(fila, paleta):
    campos = [
        ("Antigüedad", f"{int(fila['tenure'].iloc[0])} meses"),
        ("Cargo mensual", f"${float(fila['MonthlyCharges'].iloc[0]):.2f}"),
        ("Contrato", formatear_valor_perfil(fila["Contract"].iloc[0])),
        ("Internet", formatear_valor_perfil(fila["InternetService"].iloc[0])),
        ("Soporte técnico", formatear_valor_perfil(fila["TechSupport"].iloc[0]))
    ]
    cols = st.columns(5)
    for col_ui, (etiqueta, valor) in zip(cols, campos):
        html_metrica = (
            f'<div style="background:{paleta["perfil_bg"]}; border:1px solid {paleta["borde_suave"]}; '
            f'border-radius:10px; padding:12px 14px; min-height:86px;">'
            f'<div style="font-size:12px; color:{paleta["texto_secundario"]}; margin-bottom:6px; line-height:1.25;">{etiqueta}</div>'
            f'<div style="font-size:18px; font-weight:700; color:{paleta["texto_principal"]}; '
            f'line-height:1.25; white-space:normal; overflow-wrap:break-word; word-break:break-word;">{valor}</div>'
            f'</div>'
        )
        with col_ui:
            st.markdown(html_metrica, unsafe_allow_html=True)


def render_metrica_sin_truncar(col_ui, etiqueta, valor, paleta):
    html_metrica = (
        f'<div style="padding-top:2px;">'
        f'<div style="font-size:14px; color:{paleta["texto_secundario"]}; margin-bottom:6px; line-height:1.25;">{etiqueta}</div>'
        f'<div style="font-size:28px; font-weight:600; color:{paleta["texto_principal"]}; '
        f'line-height:1.2; white-space:normal; overflow-wrap:break-word; word-break:break-word;">{valor}</div>'
        f'</div>'
    )
    with col_ui:
        st.markdown(html_metrica, unsafe_allow_html=True)


def render_grid_estrategias(estrategia_activa_id, nombre_cluster, fila_cliente, paleta):
    cols = st.columns(2)
    estrategia_activa_obj = None

    for idx, item in enumerate(ESTRATEGIAS_GRID):
        activa = (estrategia_activa_id is not None and item["id"] == estrategia_activa_id)
        if activa:
            estrategia_activa_obj = item
        borde_color = item["color"] if activa else paleta["borde_suave"]
        grosor_borde = "2px" if activa else "1px"
        fondo_card = paleta["card_activa_bg"] if activa else paleta["card_inactiva_bg"]
        opacidad = "1.0" if activa else "0.38"
        sombra = f"box-shadow:0 0 16px {item['color']}33;" if activa else ""

        insignia = (
            f'<span style="background:{item["color"]}; color:#ffffff; padding:2px 8px; '
            f'border-radius:999px; font-size:11px; font-weight:600; white-space:nowrap;">Estrategia seleccionada</span>'
            if activa else ""
        )

        html_card = (
            f'<div style="background:{fondo_card}; border:{grosor_borde} solid {borde_color}; '
            f'border-radius:12px; padding:16px; margin-bottom:14px; opacity:{opacidad}; {sombra}">'
            f'<div style="display:flex; align-items:center; justify-content:space-between; gap:8px; margin-bottom:8px;">'
            f'<div style="display:flex; align-items:center; gap:10px; min-width:0;">'
            f'<div style="flex-shrink:0;">{item["svg"]}</div>'
            f'<div style="min-width:0;">'
            f'<div style="font-size:15px; font-weight:700; color:{paleta["texto_principal"]}; line-height:1.25;">{item["titulo"]}</div>'
            f'<div style="font-size:12px; color:{paleta["texto_secundario"]}; line-height:1.25;">{item["segmento"]}</div>'
            f'</div>'
            f'</div>'
            f'{insignia}'
            f'</div>'
            f'<div style="font-size:13.5px; color:{paleta["texto_principal"]}; line-height:1.45;">{item["accion"]}</div>'
            f'</div>'
        )
        with cols[idx % 2]:
            st.markdown(html_card, unsafe_allow_html=True)

    if estrategia_activa_obj is not None:
        motivo_texto = construir_motivo_asignacion(fila_cliente, nombre_cluster)
        detalle_html = (
            f'<div style="background:{paleta["card_activa_bg"]}; border-left:4px solid {estrategia_activa_obj["color"]}; '
            f'border-top:1px solid {paleta["borde_suave"]}; border-right:1px solid {paleta["borde_suave"]}; '
            f'border-bottom:1px solid {paleta["borde_suave"]}; border-radius:10px; padding:14px 16px; margin-top:4px;">'
            f'<div style="font-size:14px; font-weight:700; color:{estrategia_activa_obj["color"]}; margin-bottom:8px;">'
            f'{estrategia_activa_obj["titulo"]}</div>'
            f'<p style="font-size:13.5px; color:{paleta["texto_principal"]}; line-height:1.5; margin:0 0 8px 0;">'
            f'{estrategia_activa_obj["como_sirve"]}</p>'
            f'<p style="font-size:13.5px; color:{paleta["texto_principal"]}; line-height:1.5; margin:0;">'
            f'{motivo_texto}</p>'
            f'</div>'
        )
        st.markdown(detalle_html, unsafe_allow_html=True)


# --- Carga de datos y modelos ---
paleta = obtener_paleta_tema()
paquete, pipe_cluster, meta_cluster = cargar_recursos()
if paquete is None:
    st.error("No se encontraron `modelo_churn_g3.json` y `meta_churn_g3.json` en la carpeta del dashboard.")
    st.stop()

df_demo = cargar_dataset_unificado(".")
df_clusters_test = pd.read_csv("G3_clientes_clusters_test.csv") if os.path.exists("G3_clientes_clusters_test.csv") else None
nombres_clusters = {int(k): v for k, v in meta_cluster.get("nombres_clusters", {}).items()}

st.title("Gestión de Retención de Clientes")
st.caption("Consulta individual por código de cliente · Grupo 3 CIAP")

if "customerID" in df_demo.columns:
    lista_ids = df_demo["customerID"].astype(str).tolist()
    cliente_id_sel = st.selectbox("Código de cliente (customerID)", lista_ids)
    fila_sel = df_demo[df_demo["customerID"].astype(str) == cliente_id_sel].iloc[[0]].copy()
else:
    idx_sel = st.selectbox("Cliente", list(range(len(df_demo))), format_func=lambda i: f"Cliente #{i+1}")
    fila_sel = df_demo.iloc[[idx_sel]].copy()

render_perfil_cliente(fila_sel, paleta)

prob_fuga, en_fuga, _, X_listo = predecir_probabilidad_calibrada(fila_sel, paquete)

if en_fuga:
    cluster_id = asignar_cluster_cliente(fila_sel, pipe_cluster, meta_cluster, df_clusters_test)
    nombre_cluster = nombres_clusters.get(cluster_id, f"Segmento {cluster_id}")
    estrategia_id = elegir_estrategia_id(cluster_id, nombre_cluster, fila_sel.iloc[0], en_fuga)
else:
    cluster_id = None
    nombre_cluster = "No aplica (Cliente estable)"
    estrategia_id = None

shap_vals, nombres_vars = calcular_shap_individual(paquete["modelo"], X_listo)

st.divider()

k1, k2, k3 = st.columns(3)
k1.metric("Probabilidad de fuga", f"{prob_fuga * 100:.1f}%")
k2.metric("Estado de retención", "Contactar" if en_fuga else "Estable")
render_metrica_sin_truncar(k3, "Segmento asignado", nombre_cluster, paleta)

st.markdown("### Estrategias de retención por segmento")
if en_fuga:
    render_grid_estrategias(estrategia_id, nombre_cluster, fila_sel.iloc[0], paleta)
else:
    st.info("Cliente por debajo del umbral de fuga: no se asigna segmento ni estrategia de retención.")

st.markdown("### Explicabilidad de la predicción")
render_barplot_shap(shap_vals, nombres_vars, paleta)
