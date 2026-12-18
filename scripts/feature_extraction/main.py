"""
Extracción de características - Proyecto: Predicción del precio de viviendas (Ames, Iowa)

Entrada : data/processed/train_procesado.csv y test_procesado.csv
          (generados por scripts/preprocessing/main.py)
Salida  : data/features/train_features.csv
          data/features/test_features.csv
          docs/modeling/features/  -> reporte, listas de variables y figura de importancia

Pasos:
  1. Nuevas características: interacciones de la calidad con estado, garaje y antigüedad.
  2. Filtro de variables sin información:
       - columnas constantes;
       - variables binarias (one-hot / indicadores) con muy pocos casos en train;
       - variables casi duplicadas (|correlación| > 0,95 con otra variable).
     Estos filtros NO usan el precio, por lo que no generan fuga de información.
  3. Ranking supervisado de relevancia con información mutua (mutual information)
     y correlación con log(precio). Es solo informativo: no se usa para eliminar
     variables, para no sesgar la validación cruzada del modelamiento.

Uso (desde la raíz del repositorio):
  python scripts/feature_extraction/main.py
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.feature_selection import mutual_info_regression  # noqa: E402

# ---------------------------------------------------------------------------
# Configuración
# ---------------------------------------------------------------------------
RAIZ_REPO = Path(__file__).resolve().parents[2]
DIR_ENTRADA = RAIZ_REPO / "data" / "processed"
DIR_SALIDA = RAIZ_REPO / "data" / "features"
DIR_REPORTE = RAIZ_REPO / "docs" / "modeling" / "features"

LLAVE = "Id"
OBJETIVO = "SalePrice_log"
SEMILLA = 42

MIN_CASOS_BINARIA = 10     # una variable 0/1 debe tener al menos 10 casos de cada valor en train
UMBRAL_DUPLICADA = 0.95    # |correlación| a partir de la cual dos variables se consideran duplicadas

AZUL, GRIS_TEXTO, GRIS_GRILLA = "#257de0", "#666666", "#e7e7e7"


# ---------------------------------------------------------------------------
# 1. Nuevas características
# ---------------------------------------------------------------------------
def crear_interacciones(df: pd.DataFrame) -> pd.DataFrame:
    """Interacciones de la calidad con otras características.

    Una misma característica vale más en una casa de mejor calidad, y un modelo
    lineal no captura ese efecto combinado por sí solo:
      - Qual_x_Cond: calidad x estado general.
      - ExterQual_x_KitchenQual: calidad exterior x calidad de la cocina.
      - Qual_x_GarageCars: calidad x capacidad del garaje.
      - Qual_x_Age: calidad / (1 + antigüedad) -> casas buenas y nuevas.
    No se crean productos calidad x área ni el cuadrado de la calidad: las áreas ya
    están en log(1 + x) y esos productos quedan casi idénticos a OverallQual
    (r = 0,99), así que el filtro de duplicadas los eliminaría.
    """
    df = df.copy()
    df["Qual_x_Cond"] = df["OverallQual"] * df["OverallCond"]
    df["ExterQual_x_KitchenQual"] = df["ExterQual"] * df["KitchenQual"]
    df["Qual_x_GarageCars"] = df["OverallQual"] * df["GarageCars"]
    df["Qual_x_Age"] = df["OverallQual"] / (1 + df["HouseAge"])
    return df


# ---------------------------------------------------------------------------
# 2. Filtros sin usar el objetivo
# ---------------------------------------------------------------------------
def filtrar(X_train: pd.DataFrame, log: list[str]) -> list[str]:
    eliminar = {}

    constantes = [c for c in X_train.columns if X_train[c].nunique() <= 1]
    for c in constantes:
        eliminar[c] = "constante"

    binarias = [c for c in X_train.columns if c not in eliminar and set(X_train[c].unique()) <= {0, 1}]
    for c in binarias:
        unos = int(X_train[c].sum())
        if min(unos, len(X_train) - unos) < MIN_CASOS_BINARIA:
            eliminar[c] = f"binaria con {min(unos, len(X_train) - unos)} casos"

    restantes = [c for c in X_train.columns if c not in eliminar]
    corr = X_train[restantes].corr().abs()
    superior = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
    for c in superior.columns:
        parecidas = superior.index[superior[c] > UMBRAL_DUPLICADA].tolist()
        parecidas = [p for p in parecidas if p not in eliminar]
        if parecidas and c not in eliminar:
            eliminar[c] = f"duplica a {parecidas[0]} (r = {corr.loc[parecidas[0], c]:.2f})"

    conteo = pd.Series(eliminar).str.split(" ").str[0].value_counts()
    log.append("2. FILTRO DE VARIABLES (sin usar el precio)")
    log.append(f"   - Constantes: {int(conteo.get('constante', 0))}")
    log.append(f"   - Binarias con menos de {MIN_CASOS_BINARIA} casos de algún valor: "
               f"{int(conteo.get('binaria', 0))}")
    log.append(f"   - Casi duplicadas (|r| > {UMBRAL_DUPLICADA}): {int(conteo.get('duplica', 0))}")
    log.append(f"   - Total eliminadas: {len(eliminar)}")
    return eliminar


# ---------------------------------------------------------------------------
# 3. Ranking supervisado (informativo)
# ---------------------------------------------------------------------------
def ranking(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    discretas = [X[c].nunique() <= 15 for c in X.columns]
    mi = mutual_info_regression(X, y, discrete_features=discretas, random_state=SEMILLA)
    tabla = pd.DataFrame({
        "informacion_mutua": mi,
        "correlacion_log_precio": [X[c].corr(y) for c in X.columns],
    }, index=X.columns)
    return tabla.sort_values("informacion_mutua", ascending=False).round(4)


def figura_ranking(tabla: pd.DataFrame, ruta: Path) -> None:
    top = tabla.head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 7))
    barras = ax.barh(top.index, top["informacion_mutua"], color=AZUL, height=0.7)
    ax.bar_label(barras, labels=[f"{v:.2f}" for v in top["informacion_mutua"]], padding=3,
                 color=GRIS_TEXTO, fontsize=8)
    ax.set(title="20 variables con mayor información mutua con log(precio)", xlabel="Información mutua")
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    ax.grid(axis="x", color=GRIS_GRILLA)
    ax.set_axisbelow(True)
    fig.savefig(ruta, dpi=130, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Programa principal
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Extracción y filtrado de características.")
    parser.add_argument("--input-dir", type=Path, default=DIR_ENTRADA)
    parser.add_argument("--output-dir", type=Path, default=DIR_SALIDA)
    parser.add_argument("--report-dir", type=Path, default=DIR_REPORTE)
    args = parser.parse_args()

    train = pd.read_csv(args.input_dir / "train_procesado.csv")
    test = pd.read_csv(args.input_dir / "test_procesado.csv")
    X_train = train.drop(columns=[LLAVE, OBJETIVO])
    y = train[OBJETIVO]
    X_test = test.drop(columns=[LLAVE])
    log = [f"Entrada: {X_train.shape[1]} variables predictoras, {len(X_train)} viviendas en train, "
           f"{len(X_test)} en test.\n"]

    X_train = crear_interacciones(X_train)
    X_test = crear_interacciones(X_test)
    log.append("1. NUEVAS CARACTERÍSTICAS: Qual_x_Cond, ExterQual_x_KitchenQual, Qual_x_GarageCars, "
               "Qual_x_Age (4 interacciones de la calidad).\n")

    eliminar = filtrar(X_train, log)
    X_train = X_train.drop(columns=list(eliminar))
    X_test = X_test.drop(columns=list(eliminar))
    log.append(f"\nResultado: {X_train.shape[1]} características finales.")

    tabla = ranking(X_train, y)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    tabla.to_csv(args.report_dir / "ranking_caracteristicas.csv")
    pd.Series(eliminar, name="motivo").rename_axis("variable").to_csv(
        args.report_dir / "variables_eliminadas.csv")
    figura_ranking(tabla, args.report_dir / "ranking_informacion_mutua.png")
    log.append("\n3. RANKING SUPERVISADO (informativo, no elimina variables). Top 10 por información mutua:")
    for c, fila in tabla.head(10).iterrows():
        log.append(f"   - {c}: IM = {fila['informacion_mutua']:.3f}, r = {fila['correlacion_log_precio']:.3f}")

    assert list(X_train.columns) == list(X_test.columns)
    assert X_train.isna().sum().sum() == 0 and X_test.isna().sum().sum() == 0

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.concat([train[[LLAVE]], X_train, y], axis=1).to_csv(args.output_dir / "train_features.csv", index=False)
    pd.concat([test[[LLAVE]], X_test], axis=1).to_csv(args.output_dir / "test_features.csv", index=False)

    reporte = "\n".join(log)
    (args.report_dir / "reporte_caracteristicas.txt").write_text(reporte, encoding="utf-8")
    print(reporte)
    print(f"\nArchivos guardados en {args.output_dir} y {args.report_dir}")


if __name__ == "__main__":
    main()
