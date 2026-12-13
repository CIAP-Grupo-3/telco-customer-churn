import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from kmodes.kprototypes import KPrototypes

COLS_NUM_CLUSTER = ['Zip Code', 'Latitude', 'Longitude', 'tenure', 'MonthlyCharges', 'Churn Score', 'CLTV', 'Number of Referrals', 'Avg Monthly Long Distance Charges', 'Avg Monthly GB Download', 'Total Refunds', 'Total Extra Data Charges', 'Total Long Distance Charges', 'Population']
COLS_CAT_CLUSTER = ['Lat Long', 'Gender', 'Senior Citizen', 'Partner', 'Multiple Lines', 'Internet Service', 'Online Security', 'Online Backup', 'Device Protection', 'Tech Support', 'Streaming TV', 'Streaming Movies', 'Contract', 'Paperless Billing', 'Payment Method', 'Churn Reason', 'Service ID', 'Offer', 'Device Protection Plan', 'Premium Tech Support', 'Streaming Music', 'Unlimited Data', 'Location ID']

class G3KPrototypesClusterer(BaseEstimator, ClusterMixin):
    """
    Estimador de clustering para datos mixtos (numéricos + categóricos)
    compatible con scikit-learn (fit / predict) y serializable con joblib.
    """
    def __init__(self, n_clusters=3, init="Huang", n_init=20, random_state=42):
        self.n_clusters = n_clusters
        self.init = init
        self.n_init = n_init
        self.random_state = random_state

    def _preparar_matriz(self, X, fit=False):
        df_t = X.copy()
        for c in df_t.select_dtypes(include=["object", "string", "category"]).columns:
            df_t[c] = df_t[c].astype(str).replace({"No internet service": "No", "No phone service": "No"})
        if "SeniorCitizen" in df_t.columns:
            df_t["SeniorCitizen"] = df_t["SeniorCitizen"].astype(str)

        X_num = df_t[COLS_NUM_CLUSTER].apply(pd.to_numeric, errors="coerce")
        X_cat = df_t[COLS_CAT_CLUSTER].astype(str).copy()

        if fit:
            self.imp_num_ = SimpleImputer(strategy="median")
            self.scl_num_ = StandardScaler()
            self.imp_cat_ = SimpleImputer(strategy="most_frequent")
            num_arr = self.scl_num_.fit_transform(self.imp_num_.fit_transform(X_num))
            cat_arr = self.imp_cat_.fit_transform(X_cat)
        else:
            num_arr = self.scl_num_.transform(self.imp_num_.transform(X_num))
            cat_arr = self.imp_cat_.transform(X_cat)

        matriz_mix = np.hstack([num_arr, cat_arr]).astype(object)
        idx_cat = list(range(len(COLS_NUM_CLUSTER), len(COLS_NUM_CLUSTER) + len(COLS_CAT_CLUSTER)))
        return matriz_mix, idx_cat, pd.DataFrame(num_arr, columns=COLS_NUM_CLUSTER), pd.DataFrame(cat_arr, columns=COLS_CAT_CLUSTER)

    def fit(self, X, y=None):
        matriz_mix, idx_cat, _, _ = self._preparar_matriz(X, fit=True)
        self.idx_cat_ = idx_cat
        self.model_ = KPrototypes(
            n_clusters=self.n_clusters,
            init=self.init,
            n_init=self.n_init,
            random_state=self.random_state
        )
        self.labels_ = self.model_.fit_predict(matriz_mix, categorical=self.idx_cat_)
        return self

    def predict(self, X):
        matriz_mix, _, _, _ = self._preparar_matriz(X, fit=False)
        return self.model_.predict(matriz_mix, categorical=self.idx_cat_)
