"""
Preprocesamiento - Proyecto: Predicción del precio de viviendas (Ames, Iowa)

Entrada : data/raw/train.csv y data/raw/test.csv (generados por scripts/data_acquisition/main.py)
Salida  : data/processed/train_procesado.csv
          data/processed/test_procesado.csv
          data/processed/reporte_preprocesamiento.txt

Etapas:
  1. Limpieza de datos
     - Revisión de duplicados.
     - Corrección de tipos (MSSubClass es una categoría, no un número).
     - Corrección de valores imposibles (año de garaje en el futuro).
     - Eliminación de atípicos documentados por el autor del dataset (solo en train).
     - Eliminación de variables casi constantes.
  2. Manejo de valores faltantes
     - "NA" que significa "no tiene" -> categoría "Ninguno" y áreas/conteos en 0.
     - Faltantes reales -> imputación con estadísticos calculados SOLO con train
       (mediana por barrio para LotFrontage, mediana para numéricas, moda para categóricas).
  3. Transformación de datos
     - Variable objetivo: log(1 + SalePrice).
     - Codificación ordinal de las escalas de calidad.
     - Nuevas variables (área total, edad, baños totales, indicadores).
     - log(1 + x) en variables numéricas muy sesgadas.
     - One-hot encoding de las categóricas nominales.

Todos los parámetros (medianas, modas, variables sesgadas, categorías) se aprenden
con train y se aplican igual a test, para evitar fuga de información (data leakage).
El escalamiento (p. ej. StandardScaler) se deja para la etapa de modelamiento,
dentro del pipeline de cada modelo, para que se ajuste solo con los datos de
entrenamiento de cada partición de la validación cruzada.

Uso (desde la raíz del repositorio):
  python scripts/preprocessing/main.py
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Configuración
# ---------------------------------------------------------------------------
RAIZ_REPO = Path(__file__).resolve().parents[2]
DIR_ENTRADA = RAIZ_REPO / "data" / "raw"
DIR_SALIDA = RAIZ_REPO / "data" / "processed"

LLAVE = "Id"
OBJETIVO = "SalePrice"

# Variables categóricas donde NA significa "la vivienda no tiene ese elemento"
CATEGORICAS_NA_ES_NINGUNO = [
    "Alley", "BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2",
    "FireplaceQu", "GarageType", "GarageFinish", "GarageQual", "GarageCond",
    "PoolQC", "Fence", "MiscFeature", "MasVnrType",
]
# Variables numéricas que valen 0 cuando la vivienda no tiene sótano / garaje / enchape
NUMERICAS_NA_ES_CERO = [
    "BsmtFinSF1", "BsmtFinSF2", "BsmtUnfSF", "TotalBsmtSF", "BsmtFullBath", "BsmtHalfBath",
    "GarageCars", "GarageArea", "MasVnrArea",
]

# Escalas ordinales -> números (mayor número = mejor)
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

UMBRAL_SESGO = 0.75        # |asimetría| a partir de la cual se aplica log(1 + x)
UMBRAL_CASI_CONSTANTE = 0.999  # proporción del valor más frecuente para descartar una variable


# ---------------------------------------------------------------------------
# 1. Limpieza
# ---------------------------------------------------------------------------
def limpiar(train: pd.DataFrame, test: pd.DataFrame, log: list[str]):
    log.append("1. LIMPIEZA DE DATOS")

    # Duplicados
    dup_train = train.drop(columns=[LLAVE]).duplicated().sum()
    dup_test = test.drop(columns=[LLAVE]).duplicated().sum()
    train = train.drop_duplicates(subset=[c for c in train.columns if c != LLAVE])
    log.append(f"   - Filas duplicadas: {dup_train} en train, {dup_test} en test (se eliminan las de train).")

    # Tipos: MSSubClass es un código de categoría
    for df in (train, test):
        df["MSSubClass"] = df["MSSubClass"].astype(str)
    log.append("   - MSSubClass se convierte a texto (es una categoría codificada con números).")

    # Valores imposibles: año del garaje posterior al año de venta (error de digitación, p. ej. 2207)
    for nombre, df in (("train", train), ("test", test)):
        malos = df["GarageYrBlt"] > df["YrSold"] + 1
        if malos.any():
            ids = df.loc[malos, LLAVE].tolist()
            df.loc[malos, "GarageYrBlt"] = df.loc[malos, "YearRemodAdd"]
            log.append(f"   - {nombre}: GarageYrBlt posterior a la venta en Id {ids}; "
                       "se reemplaza por YearRemodAdd.")

    # Atípicos documentados por De Cock (2011): casas muy grandes vendidas muy baratas
    atipicos = (train["GrLivArea"] > 4000) & (train[OBJETIVO] < 300000)
    log.append(f"   - Atípicos (GrLivArea > 4000 pies² y SalePrice < 300.000): "
               f"{int(atipicos.sum())} filas eliminadas de train, Id {train.loc[atipicos, LLAVE].tolist()}.")
    train = train.loc[~atipicos].reset_index(drop=True)

    # Variables casi constantes (no aportan información)
    casi_constantes = [
        c for c in train.columns
        if c not in (LLAVE, OBJETIVO)
        and train[c].value_counts(normalize=True, dropna=False).iloc[0] >= UMBRAL_CASI_CONSTANTE
    ]
    train = train.drop(columns=casi_constantes)
    test = test.drop(columns=casi_constantes)
    log.append(f"   - Variables casi constantes (≥ {UMBRAL_CASI_CONSTANTE:.1%} con el mismo valor) "
               f"eliminadas: {casi_constantes}.")
    return train, test


# ---------------------------------------------------------------------------
# 2. Valores faltantes
# ---------------------------------------------------------------------------
def tratar_faltantes(train: pd.DataFrame, test: pd.DataFrame, log: list[str]):
    log.append("\n2. MANEJO DE VALORES FALTANTES")
    log.append(f"   - Faltantes antes: {int(train.isna().sum().sum())} celdas en train, "
               f"{int(test.isna().sum().sum())} en test.")

    # 2.1 NA = "no tiene"
    for df in (train, test):
        for c in CATEGORICAS_NA_ES_NINGUNO:
            if c in df:
                df[c] = df[c].fillna("Ninguno")
        for c in NUMERICAS_NA_ES_CERO:
            if c in df:
                df[c] = df[c].fillna(0)
        # Sin garaje: el año del garaje se toma igual al de construcción de la casa
        df["GarageYrBlt"] = df["GarageYrBlt"].fillna(df["YearBuilt"])
    log.append(f"   - NA = 'no tiene' -> 'Ninguno' en {len(CATEGORICAS_NA_ES_NINGUNO)} categóricas "
               "(incluye MasVnrType, que pandas lee como nulo cuando dice 'None').")
    log.append(f"   - NA = 'no tiene' -> 0 en {len(NUMERICAS_NA_ES_CERO)} numéricas de sótano, garaje y enchape.")
    log.append("   - GarageYrBlt vacío (sin garaje) -> YearBuilt.")

    # 2.2 LotFrontage: mediana por barrio, aprendida con train
    mediana_barrio = train.groupby("Neighborhood")["LotFrontage"].median()
    mediana_global = train["LotFrontage"].median()
    for df in (train, test):
        df["LotFrontage"] = (df["LotFrontage"]
                             .fillna(df["Neighborhood"].map(mediana_barrio))
                             .fillna(mediana_global))
    log.append("   - LotFrontage -> mediana del barrio (Neighborhood) calculada en train.")

    # 2.3 Resto: mediana (numéricas) o moda (categóricas) de train
    imputados = []
    for c in test.columns:
        if c == LLAVE:
            continue
        if train[c].isna().any() or test[c].isna().any():
            if pd.api.types.is_numeric_dtype(train[c]):
                valor = train[c].median()
            else:
                valor = train[c].mode().iloc[0]
            train[c] = train[c].fillna(valor)
            test[c] = test[c].fillna(valor)
            imputados.append(f"{c}={valor}")
    log.append(f"   - Imputación con mediana/moda de train: {imputados}.")
    log.append(f"   - Faltantes después: {int(train.isna().sum().sum())} en train, "
               f"{int(test.isna().sum().sum())} en test.")
    return train, test


# ---------------------------------------------------------------------------
# 3. Transformación
# ---------------------------------------------------------------------------
def nuevas_variables(df: pd.DataFrame) -> pd.DataFrame:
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
    # Mes y año de venta se tratan como categorías (estacionalidad / efecto de la crisis de 2008)
    df["MoSold"] = df["MoSold"].astype(str)
    df["YrSold"] = df["YrSold"].astype(str)
    return df


def transformar(train: pd.DataFrame, test: pd.DataFrame, log: list[str]):
    log.append("\n3. TRANSFORMACIÓN DE DATOS")

    # 3.1 Variable objetivo
    asim_antes = train[OBJETIVO].skew()
    y = np.log1p(train[OBJETIVO])
    log.append(f"   - SalePrice -> log(1 + SalePrice). Asimetría: {asim_antes:.2f} -> {y.skew():.2f}.")

    ids_train, ids_test = train[LLAVE], test[LLAVE]
    X_train = train.drop(columns=[LLAVE, OBJETIVO])
    X_test = test.drop(columns=[LLAVE])

    # 3.2 Codificación ordinal
    for df in (X_train, X_test):
        for c, mapa in ORDINALES.items():
            if c in df:
                df[c] = df[c].map(mapa).fillna(0).astype(int)
    log.append(f"   - Codificación ordinal (0 = no tiene / peor ... mayor = mejor) en {len(ORDINALES)} variables.")

    # 3.3 Nuevas variables
    X_train = nuevas_variables(X_train)
    X_test = nuevas_variables(X_test)
    log.append("   - Nuevas variables: TotalSF, TotalBaths, TotalPorchSF, HouseAge, YearsSinceRemod, "
               "IsRemodeled, IsNew, HasGarage, HasBsmt, Has2ndFloor, HasPool, HasFireplace.")
    log.append("   - MoSold y YrSold pasan a categóricas.")

    # 3.4 log(1 + x) en numéricas sesgadas (asimetría calculada en train)
    numericas = X_train.select_dtypes("number").columns
    binarias = [c for c in numericas if X_train[c].nunique() <= 2]
    continuas = [c for c in numericas if c not in binarias and c not in ORDINALES]
    asimetria = X_train[continuas].skew()
    sesgadas = asimetria[asimetria.abs() > UMBRAL_SESGO].index.tolist()
    for df in (X_train, X_test):
        df[sesgadas] = np.log1p(df[sesgadas].clip(lower=0))
    log.append(f"   - log(1 + x) en {len(sesgadas)} numéricas con |asimetría| > {UMBRAL_SESGO}: {sesgadas}.")

    # 3.5 One-hot encoding de categóricas nominales (columnas definidas por train)
    categoricas = X_train.select_dtypes(exclude="number").columns.tolist()
    X_train = pd.get_dummies(X_train, columns=categoricas, dtype=int)
    X_test = pd.get_dummies(X_test, columns=categoricas, dtype=int)
    X_test = X_test.reindex(columns=X_train.columns, fill_value=0)
    log.append(f"   - One-hot encoding de {len(categoricas)} categóricas nominales: {categoricas}. "
               "Las categorías que solo aparecen en test se descartan.")
    log.append(f"   - Resultado: {X_train.shape[1]} variables predictoras.")

    train_out = pd.concat([ids_train, X_train, y.rename("SalePrice_log")], axis=1)
    test_out = pd.concat([ids_test, X_test], axis=1)
    return train_out, test_out


# ---------------------------------------------------------------------------
# Programa principal
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocesa el dataset House Prices.")
    parser.add_argument("--input-dir", type=Path, default=DIR_ENTRADA)
    parser.add_argument("--output-dir", type=Path, default=DIR_SALIDA)
    args = parser.parse_args()

    train = pd.read_csv(args.input_dir / "train.csv")
    test = pd.read_csv(args.input_dir / "test.csv")
    log = [f"Datos de entrada: train {train.shape}, test {test.shape}\n"]

    train, test = limpiar(train, test, log)
    train, test = tratar_faltantes(train, test, log)
    train_out, test_out = transformar(train, test, log)

    # Verificaciones finales
    assert train_out.isna().sum().sum() == 0, "Quedaron faltantes en train"
    assert test_out.isna().sum().sum() == 0, "Quedaron faltantes en test"
    assert list(train_out.columns[:-1]) == list(test_out.columns), "train y test no tienen las mismas columnas"

    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_out.to_csv(args.output_dir / "train_procesado.csv", index=False)
    test_out.to_csv(args.output_dir / "test_procesado.csv", index=False)
    log.append(f"\nDatos de salida: train {train_out.shape}, test {test_out.shape} "
               f"(train incluye Id y SalePrice_log; test incluye Id).")
    log.append(f"Archivos guardados en {args.output_dir}")

    reporte = "\n".join(log)
    (args.output_dir / "reporte_preprocesamiento.txt").write_text(reporte, encoding="utf-8")
    print(reporte)


if __name__ == "__main__":
    main()
