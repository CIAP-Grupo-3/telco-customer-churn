import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from imblearn.over_sampling import SMOTENC

NUM_CANDIDATAS = ["tenure", "MonthlyCharges"]
CAT_CANDIDATAS = [
    "gender", "SeniorCitizen", "Partner", "Dependents",
    "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod"
]

def cols_numericas(df_):
    return [c for c in df_.columns if c in NUM_CANDIDATAS]

def cols_categoricas(df_):
    return [c for c in df_.columns if c in CAT_CANDIDATAS]

class LimpiadorTelco(BaseEstimator, TransformerMixin):
    def __init__(self, eliminar_total_charges=True):
        self.eliminar_total_charges = eliminar_total_charges

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X_out = X.copy()
        if "TotalCharges" in X_out.columns:
            X_out["TotalCharges"] = pd.to_numeric(X_out["TotalCharges"], errors="coerce")
            if "tenure" in X_out.columns:
                mascara_cero = (X_out["tenure"] == 0) & (X_out["TotalCharges"].isna())
                X_out.loc[mascara_cero, "TotalCharges"] = 0.0
            if self.eliminar_total_charges:
                X_out = X_out.drop(columns=["TotalCharges"], errors="ignore")

        X_out = X_out.replace({
            "No internet service": "No",
            "No phone service": "No"
        })

        if "SeniorCitizen" in X_out.columns:
            X_out["SeniorCitizen"] = X_out["SeniorCitizen"].astype(str)

        return X_out

class SelectorMI(BaseEstimator, TransformerMixin):
    def __init__(self, k=11, random_state=42):
        self.k = k
        self.random_state = random_state

    def fit(self, X, y):
        num_cols = [c for c in ["tenure", "MonthlyCharges", "TotalCharges"] if c in X.columns]
        cat_cols = [c for c in X.columns if c not in num_cols]

        pre_mi = ColumnTransformer([
            ("num", Pipeline([
                ("imputar", SimpleImputer(strategy="median")),
                ("escalar", StandardScaler())
            ]), num_cols),
            ("cat", Pipeline([
                ("imputar", SimpleImputer(strategy="most_frequent")),
                ("codificar", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))
            ]), cat_cols)
        ])

        X_mi = pre_mi.fit_transform(X)
        nombres = num_cols + cat_cols
        discretas = [False] * len(num_cols) + [True] * len(cat_cols)

        puntajes = np.mean([
            mutual_info_classif(X_mi, y, discrete_features=discretas, random_state=self.random_state + s)
            for s in range(5)
        ], axis=0)

        orden = np.argsort(-puntajes)[:min(self.k, len(nombres))]
        self.columnas_seleccionadas_ = [nombres[i] for i in orden]
        return self

    def transform(self, X):
        return X[self.columnas_seleccionadas_].copy()

class SMOTENCDinamico(BaseEstimator):
    def __init__(self, n_num=2, k_total=11, random_state=42):
        self.n_num = n_num
        self.k_total = k_total
        self.random_state = random_state

    def fit_resample(self, X, y):
        indices_cat = list(range(self.n_num, X.shape[1]))
        smote = SMOTENC(categorical_features=indices_cat, random_state=self.random_state)
        return smote.fit_resample(X, y)