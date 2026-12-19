"""
Preprocesador de producción - Proyecto: Predicción del precio de viviendas (Ames, Iowa)

Reproduce, para una o varias viviendas nuevas, exactamente las mismas transformaciones de
scripts/preprocessing/main.py y scripts/feature_extraction/main.py:

  datos crudos (79 variables de Kaggle)  ->  202 características que espera el modelo

Funciona en dos pasos:
  - fit(train_crudo): aprende con train.csv todos los parámetros (medianas, modas, variables
    sesgadas, columnas del one-hot, variables eliminadas). Se ejecuta UNA vez al construir el
    artefacto de producción (scripts/deployment/main.py).
  - transform(df_nuevo): aplica esos parámetros a datos nuevos. No necesita train.csv.

Los parámetros se guardan como un diccionario simple (to_dict / from_dict) para que el artefacto
no dependa de la ruta de este módulo al cargarse.

A diferencia del preprocesamiento por lotes, aquí CUALQUIER variable puede venir vacía: todas
tienen un valor de imputación (mediana o moda de train). Las categorías desconocidas quedan en
0 en el one-hot y las escalas ordinales desconocidas se codifican como 0.
"""

import numpy as np
import pandas as pd

LLAVE = "Id"
OBJETIVO = "SalePrice"

CATEGORICAS_NA_ES_NINGUNO = [
    "Alley", "BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2",
    "FireplaceQu", "GarageType", "GarageFinish", "GarageQual", "GarageCond",
    "PoolQC", "Fence", "MiscFeature", "MasVnrType",
]
NUMERICAS_NA_ES_CERO = [
    "BsmtFinSF1", "BsmtFinSF2", "BsmtUnfSF", "TotalBsmtSF", "BsmtFullBath", "BsmtHalfBath",
    "GarageCars", "GarageArea", "MasVnrArea",
]
ESCALA_CALIDAD = {"Ninguno": 0, "Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5}
ORDINALES = {
    "ExterQual": ESCALA_CALIDAD, "ExterCond": ESCALA_CALIDAD, "BsmtQual": ESCALA_CALIDAD,
    "BsmtCond": ESCALA_CALIDAD, "HeatingQC": ESCALA_CALIDAD, "KitchenQual": ESCALA_CALIDAD,
    "FireplaceQu": ESCALA_CALIDAD, "GarageQual": ESCALA_CALIDAD, "GarageCond": ESCALA_CALIDAD,
    "PoolQC": ESCALA_CALIDAD,
    "BsmtExposure": {"Ninguno": 0, "No": 1, "Mn": 2, "Av": 3, "Gd": 4},
    "BsmtFinType1": {"Ninguno": 0, "Unf": 1, "LwQ": 2, "Rec": 3, "BLQ": 4, "ALQ": 5, "GLQ": 6},
    "BsmtFinType2": {"Ninguno": 0, "Unf": 1, "LwQ": 2, "Rec": 3, "BLQ": 4, "ALQ": 5, "GLQ": 6},
    "GarageFinish": {"Ninguno": 0, "Unf": 1, "RFn": 2, "Fin": 3},
    "Functional": {"Sal": 0, "Sev": 1, "Maj2": 2, "Maj1": 3, "Mod": 4, "Min2": 5, "Min1": 6, "Typ": 7},
    "PavedDrive": {"N": 0, "P": 1, "Y": 2},
    "LotShape": {"IR3": 0, "IR2": 1, "IR1": 2, "Reg": 3},
    "LandSlope": {"Sev": 0, "Mod": 1, "Gtl": 2},
    "CentralAir": {"N": 0, "Y": 1},
}
# Variables que se tratan como texto (categorías codificadas con números)
COMO_TEXTO = ["MSSubClass", "MoSold", "YrSold"]

UMBRAL_SESGO = 0.75
UMBRAL_CASI_CONSTANTE = 0.999


class Preprocesador:
    def __init__(self, parametros: dict | None = None):
        self.p = parametros

    # ------------------------------------------------------------------
    # Pasos comunes
    # ------------------------------------------------------------------
    @staticmethod
    def _a_texto(serie: pd.Series) -> pd.Series:
        """Convierte códigos numéricos a texto sin decimales (60.0 -> '60')."""
        num = pd.to_numeric(serie, errors="coerce")
        return num.map(lambda v: str(int(v)) if pd.notna(v) else np.nan).where(num.notna(), serie)

    def _limpiar_y_rellenar_estructurales(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["MSSubClass"] = self._a_texto(df["MSSubClass"])
        malos = df["GarageYrBlt"] > df["YrSold"] + 1
        df.loc[malos, "GarageYrBlt"] = df.loc[malos, "YearRemodAdd"]
        for c in CATEGORICAS_NA_ES_NINGUNO:
            df[c] = df[c].fillna("Ninguno")
        for c in NUMERICAS_NA_ES_CERO:
            df[c] = df[c].fillna(0)
        df["GarageYrBlt"] = df["GarageYrBlt"].fillna(df["YearBuilt"])
        return df

    @staticmethod
    def _nuevas_variables(df: pd.DataFrame) -> pd.DataFrame:
        df["TotalSF"] = df["TotalBsmtSF"] + df["1stFlrSF"] + df["2ndFlrSF"]
        df["TotalBaths"] = (df["FullBath"] + 0.5 * df["HalfBath"]
                            + df["BsmtFullBath"] + 0.5 * df["BsmtHalfBath"])
        df["TotalPorchSF"] = (df["OpenPorchSF"] + df["EnclosedPorch"] + df["3SsnPorch"]
                              + df["ScreenPorch"] + df["WoodDeckSF"])
        df["HouseAge"] = (df["YrSold"] - df["YearBuilt"]).clip(lower=0)
        df["YearsSinceRemod"] = (df["YrSold"] - df["YearRemodAdd"]).clip(lower=0)
        df["IsRemodeled"] = (df["YearRemodAdd"] != df["YearBuilt"]).astype(int)
        df["IsNew"] = (df["YrSold"] == df["YearBuilt"]).astype(int)
        df["HasGarage"] = (df["GarageArea"] > 0).astype(int)
        df["HasBsmt"] = (df["TotalBsmtSF"] > 0).astype(int)
        df["Has2ndFloor"] = (df["2ndFlrSF"] > 0).astype(int)
        df["HasPool"] = (df["PoolArea"] > 0).astype(int)
        df["HasFireplace"] = (df["Fireplaces"] > 0).astype(int)
        df["MoSold"] = Preprocesador._a_texto(df["MoSold"])
        df["YrSold"] = Preprocesador._a_texto(df["YrSold"])
        return df

    @staticmethod
    def _interacciones(df: pd.DataFrame) -> pd.DataFrame:
        df["Qual_x_Cond"] = df["OverallQual"] * df["OverallCond"]
        df["ExterQual_x_KitchenQual"] = df["ExterQual"] * df["KitchenQual"]
        df["Qual_x_GarageCars"] = df["OverallQual"] * df["GarageCars"]
        df["Qual_x_Age"] = df["OverallQual"] / (1 + df["HouseAge"])
        return df

    # ------------------------------------------------------------------
    # Aprendizaje de parámetros con train.csv
    # ------------------------------------------------------------------
    def fit(self, train: pd.DataFrame, columnas_modelo: list[str]) -> "Preprocesador":
        train = train.copy()
        train = train.drop_duplicates(subset=[c for c in train.columns if c != LLAVE])
        atipicos = (train["GrLivArea"] > 4000) & (train[OBJETIVO] < 300000)
        train = train.loc[~atipicos].reset_index(drop=True)
        columnas_entrada = [c for c in train.columns if c not in (LLAVE, OBJETIVO)]
        tipos = {c: ("texto" if c == "MSSubClass" or not pd.api.types.is_numeric_dtype(train[c]) else "numero")
                 for c in columnas_entrada}

        train["MSSubClass"] = train["MSSubClass"].astype(str)
        casi_constantes = [c for c in columnas_entrada
                           if train[c].value_counts(normalize=True, dropna=False).iloc[0] >= UMBRAL_CASI_CONSTANTE]
        train = train.drop(columns=casi_constantes)
        train = self._limpiar_y_rellenar_estructurales(train)

        mediana_barrio = train.groupby("Neighborhood")["LotFrontage"].median()
        mediana_global = train["LotFrontage"].median()
        train["LotFrontage"] = (train["LotFrontage"].fillna(train["Neighborhood"].map(mediana_barrio))
                                .fillna(mediana_global))

        imputacion = {}
        for c in train.columns:
            if c in (LLAVE, OBJETIVO):
                continue
            if pd.api.types.is_numeric_dtype(train[c]):
                imputacion[c] = float(train[c].median())
            else:
                imputacion[c] = train[c].mode().iloc[0]
            train[c] = train[c].fillna(imputacion[c])

        X = train.drop(columns=[LLAVE, OBJETIVO])
        for c, mapa in ORDINALES.items():
            X[c] = X[c].map(mapa).fillna(0).astype(int)
        X = self._nuevas_variables(X)
        numericas = X.select_dtypes("number").columns
        binarias = [c for c in numericas if X[c].nunique() <= 2]
        continuas = [c for c in numericas if c not in binarias and c not in ORDINALES]
        asim = X[continuas].skew()
        sesgadas = asim[asim.abs() > UMBRAL_SESGO].index.tolist()
        categoricas = X.select_dtypes(exclude="number").columns.tolist()

        self.p = {
            "columnas_entrada": columnas_entrada,
            "tipos_entrada": tipos,
            "casi_constantes": casi_constantes,
            "mediana_barrio_lotfrontage": {k: float(v) for k, v in mediana_barrio.dropna().items()},
            "mediana_global_lotfrontage": float(mediana_global),
            "imputacion": imputacion,
            "sesgadas": sesgadas,
            "categoricas": categoricas,
            "categorias_validas": {c: sorted(map(str, train[c].dropna().unique()))
                                   for c in train.columns if c in categoricas and c in train},
            "columnas_modelo": list(columnas_modelo),
        }
        return self

    # ------------------------------------------------------------------
    # Aplicación a datos nuevos
    # ------------------------------------------------------------------
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.p is None:
            raise RuntimeError("El preprocesador no ha sido ajustado.")
        p = self.p
        df = df.copy()
        for c in p["columnas_entrada"]:
            if c not in df:
                df[c] = np.nan
        df = df[p["columnas_entrada"]]
        for c, tipo in p["tipos_entrada"].items():
            if tipo == "numero":
                df[c] = pd.to_numeric(df[c], errors="coerce")
            else:
                df[c] = df[c].astype(object).where(df[c].notna(), np.nan)
        df = df.drop(columns=p["casi_constantes"])

        df = self._limpiar_y_rellenar_estructurales(df)
        df["LotFrontage"] = (df["LotFrontage"]
                             .fillna(df["Neighborhood"].map(p["mediana_barrio_lotfrontage"]))
                             .fillna(p["mediana_global_lotfrontage"]))
        for c, valor in p["imputacion"].items():
            df[c] = df[c].fillna(valor)

        for c, mapa in ORDINALES.items():
            df[c] = df[c].map(mapa).fillna(0).astype(int)
        df = self._nuevas_variables(df)
        df[p["sesgadas"]] = np.log1p(df[p["sesgadas"]].astype(float).clip(lower=0))
        df = pd.get_dummies(df, columns=p["categoricas"], dtype=int)
        df = self._interacciones(df)
        X = df.reindex(columns=p["columnas_modelo"], fill_value=0).astype(float)
        if X.isna().any().any():
            raise ValueError("Quedaron valores faltantes después del preprocesamiento.")
        return X

    def advertencias(self, df: pd.DataFrame) -> list[list[str]]:
        """Por cada vivienda, lista de variables vacías (imputadas) o con categorías desconocidas."""
        p = self.p
        avisos = [[] for _ in range(len(df))]
        estructurales = set(CATEGORICAS_NA_ES_NINGUNO) | set(NUMERICAS_NA_ES_CERO) | {"GarageYrBlt"}
        for c in p["columnas_entrada"]:
            if c in estructurales:
                continue  # vacío significa "no tiene"
            col = df[c] if c in df else pd.Series(np.nan, index=df.index)
            vacios = col.isna().to_numpy()
            for i in np.flatnonzero(vacios):
                avisos[i].append(f"{c}: vacío, se imputó")
            if c in p["categorias_validas"]:
                texto = self._a_texto(col)
                nuevos = (~vacios) & ~texto.isin(p["categorias_validas"][c]).to_numpy()
                for i in np.flatnonzero(nuevos):
                    avisos[i].append(f"{c}: categoría '{col.iloc[i]}' no vista en entrenamiento")
        return avisos

    # ------------------------------------------------------------------
    def to_dict(self) -> dict:
        return self.p

    @classmethod
    def from_dict(cls, parametros: dict) -> "Preprocesador":
        return cls(parametros)
