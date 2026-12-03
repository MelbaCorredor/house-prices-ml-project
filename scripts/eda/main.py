"""
Análisis exploratorio de datos (EDA) - Proyecto: Predicción del precio de viviendas (Ames, Iowa)

Entrada : data/raw/train.csv (datos originales, antes del preprocesamiento)
Salida  : docs/data/eda/
            resumen_eda.md                     -> informe con estadísticas, hallazgos y figuras
            estadisticas_numericas.csv         -> estadísticas descriptivas de variables numéricas
            estadisticas_categoricas.csv       -> resumen de variables categóricas
            valores_faltantes.csv              -> faltantes por variable
            correlaciones_saleprice.csv        -> correlación de cada variable numérica con el precio
            figuras/*.png                      -> visualizaciones

El EDA se hace sobre los datos originales porque su objetivo es entender los datos
y justificar las decisiones del preprocesamiento (scripts/preprocessing/main.py).

"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # genera las figuras como archivos, sin abrir ventanas
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

# ---------------------------------------------------------------------------
# Configuración
# ---------------------------------------------------------------------------
RAIZ_REPO = Path(__file__).resolve().parents[2]
DIR_ENTRADA = RAIZ_REPO / "data" / "raw"
DIR_SALIDA = RAIZ_REPO / "docs" / "data" / "eda"

OBJETIVO = "SalePrice"
LLAVE = "Id"

# Paleta y estilo de las figuras
AZUL, NARANJA, GRIS_TEXTO, GRIS_GRILLA, GRIS_EJE = "#257de0", "#f47230", "#666666", "#e7e7e7", "#c2c2c2"
DIVERGENTE = LinearSegmentedColormap.from_list("div", ["#f47230", "#f4f4f4", "#257de0"])
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 130, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.edgecolor": GRIS_EJE, "axes.labelcolor": GRIS_TEXTO,
    "xtick.color": GRIS_TEXTO, "ytick.color": GRIS_TEXTO,
    "axes.grid": True, "grid.color": GRIS_GRILLA, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
})

# Variables numéricas que en realidad son categorías u ordinales codificadas
NUMERICAS_CATEGORICAS = ["MSSubClass", "OverallQual", "OverallCond", "MoSold", "YrSold"]


def miles(x, _=None):
    """Formatea dólares en miles: 250000 -> '250k'."""
    return f"{x / 1000:,.0f}k"


def guardar(fig, carpeta: Path, nombre: str, figuras: list) -> None:
    fig.savefig(carpeta / nombre)
    plt.close(fig)
    figuras.append(nombre)


# ---------------------------------------------------------------------------
# 1. Estadísticas descriptivas
# ---------------------------------------------------------------------------
def estadisticas(df: pd.DataFrame, salida: Path) -> dict:
    numericas = [c for c in df.select_dtypes("number").columns if c != LLAVE]
    categoricas = df.select_dtypes(exclude="number").columns.tolist()

    est_num = df[numericas].describe().T
    est_num["asimetria"] = df[numericas].skew()
    est_num["curtosis"] = df[numericas].kurt()
    est_num["n_unicos"] = df[numericas].nunique()
    est_num["pct_ceros"] = (df[numericas] == 0).mean() * 100
    est_num = est_num.round(2)
    est_num.to_csv(salida / "estadisticas_numericas.csv")

    est_cat = pd.DataFrame({
        "n_categorias": df[categoricas].nunique(),
        "moda": df[categoricas].mode().iloc[0],
        "frecuencia_moda": [df[c].value_counts().iloc[0] if df[c].notna().any() else 0 for c in categoricas],
        "faltantes": df[categoricas].isna().sum(),
    })
    est_cat["pct_moda"] = (est_cat["frecuencia_moda"] / len(df) * 100).round(1)
    est_cat.to_csv(salida / "estadisticas_categoricas.csv")

    faltantes = df.isna().sum()
    faltantes = faltantes[faltantes > 0].sort_values(ascending=False)
    tabla_falt = pd.DataFrame({"faltantes": faltantes, "pct": (faltantes / len(df) * 100).round(1)})
    tabla_falt.to_csv(salida / "valores_faltantes.csv")

    corr = df[numericas].corr(numeric_only=True)[OBJETIVO].drop(OBJETIVO).sort_values(ascending=False)
    corr.round(3).to_csv(salida / "correlaciones_saleprice.csv", header=["correlacion_pearson"])

    return {"numericas": numericas, "categoricas": categoricas, "est_num": est_num,
            "est_cat": est_cat, "faltantes": tabla_falt, "corr": corr}


# ---------------------------------------------------------------------------
# 2. Visualizaciones
# ---------------------------------------------------------------------------
def fig_objetivo(df, carpeta, figuras):
    precio = df[OBJETIVO]
    fig, ejes = plt.subplots(1, 3, figsize=(15, 4))

    ejes[0].hist(precio, bins=50, color=AZUL, edgecolor="white", linewidth=0.5)
    ejes[0].axvline(precio.mean(), color=NARANJA, lw=2, label=f"Media: {miles(precio.mean())}")
    ejes[0].axvline(precio.median(), color="#191919", lw=2, ls="--", label=f"Mediana: {miles(precio.median())}")
    ejes[0].xaxis.set_major_formatter(miles)
    ejes[0].set(title=f"SalePrice (asimetría {precio.skew():.2f})", xlabel="Precio (USD)", ylabel="Viviendas")
    ejes[0].legend(frameon=False)

    log_precio = np.log1p(precio)
    ejes[1].hist(log_precio, bins=50, color=AZUL, edgecolor="white", linewidth=0.5)
    ejes[1].set(title=f"log(1 + SalePrice) (asimetría {log_precio.skew():.2f})",
                xlabel="log(1 + precio)", ylabel="Viviendas")

    ejes[2].boxplot(precio, widths=0.5, patch_artist=True,
                    boxprops=dict(facecolor="#cce3fd", edgecolor=AZUL),
                    medianprops=dict(color=AZUL, lw=2),
                    flierprops=dict(marker="o", markersize=4, markerfacecolor=NARANJA, markeredgecolor="white"))
    ejes[2].yaxis.set_major_formatter(miles)
    ejes[2].set(title="Diagrama de caja de SalePrice", ylabel="Precio (USD)", xticks=[])
    fig.suptitle("1. Distribución de la variable objetivo", fontweight="bold", x=0.01, ha="left")
    fig.tight_layout()
    guardar(fig, carpeta, "01_variable_objetivo.png", figuras)


def fig_faltantes(tabla_falt, carpeta, figuras):
    t = tabla_falt.sort_values("pct")
    fig, ax = plt.subplots(figsize=(9, 6))
    barras = ax.barh(t.index, t["pct"], color=AZUL, height=0.7)
    ax.bar_label(barras, labels=[f"{p:.1f} %" for p in t["pct"]], padding=3, color=GRIS_TEXTO, fontsize=8)
    ax.set(title="2. Porcentaje de valores faltantes por variable (train)", xlabel="% de viviendas", xlim=(0, 110))
    ax.grid(axis="y", visible=False)
    guardar(fig, carpeta, "02_valores_faltantes.png", figuras)


def fig_correlacion_objetivo(corr, carpeta, figuras):
    top = pd.concat([corr.head(15), corr.tail(5)]).sort_values()
    fig, ax = plt.subplots(figsize=(9, 7))
    colores = [AZUL if v >= 0 else NARANJA for v in top]
    barras = ax.barh(top.index, top.values, color=colores, height=0.7)
    ax.bar_label(barras, labels=[f"{v:.2f}" for v in top.values], padding=3, color=GRIS_TEXTO, fontsize=8)
    ax.axvline(0, color=GRIS_EJE, lw=1)
    ax.set(title="3. Correlación de Pearson con SalePrice\n(15 más altas y 5 más bajas)",
           xlabel="Correlación", xlim=(-0.3, 1))
    ax.grid(axis="y", visible=False)
    guardar(fig, carpeta, "03_correlacion_con_precio.png", figuras)


def fig_mapa_calor(df, corr, carpeta, figuras):
    variables = [OBJETIVO] + corr.head(11).index.tolist()
    m = df[variables].corr()
    fig, ax = plt.subplots(figsize=(10, 8.5))
    im = ax.imshow(m, cmap=DIVERGENTE, vmin=-1, vmax=1)
    ax.set_xticks(range(len(variables)), variables, rotation=45, ha="right")
    ax.set_yticks(range(len(variables)), variables)
    ax.grid(False)
    for i in range(len(variables)):
        for j in range(len(variables)):
            ax.text(j, i, f"{m.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7.5,
                    color="white" if abs(m.iloc[i, j]) > 0.7 else "#191919")
    fig.colorbar(im, ax=ax, shrink=0.8, label="Correlación")
    ax.set_title("4. Matriz de correlación: precio y las 11 variables más correlacionadas")
    guardar(fig, carpeta, "04_mapa_calor_correlaciones.png", figuras)


def fig_dispersion(df, carpeta, figuras):
    variables = [("GrLivArea", "Área habitable (pies²)"), ("TotalBsmtSF", "Área del sótano (pies²)"),
                 ("GarageArea", "Área del garaje (pies²)"), ("YearBuilt", "Año de construcción")]
    atipicos = (df["GrLivArea"] > 4000) & (df[OBJETIVO] < 300000)
    fig, ejes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, (var, etiqueta) in zip(ejes.ravel(), variables):
        ax.scatter(df.loc[~atipicos, var], df.loc[~atipicos, OBJETIVO], s=12, alpha=0.5, color=AZUL,
                   edgecolor="none", label="Viviendas")
        ax.scatter(df.loc[atipicos, var], df.loc[atipicos, OBJETIVO], s=60, color=NARANJA,
                   edgecolor="white", linewidth=1.5, label="Atípicos (área > 4000, precio < 300k)")
        r = df[[var, OBJETIVO]].corr().iloc[0, 1]
        ax.set(title=f"{var} vs SalePrice (r = {r:.2f})", xlabel=etiqueta, ylabel="Precio (USD)")
        ax.yaxis.set_major_formatter(miles)
    ejes[0, 0].legend(frameon=False, loc="upper left")
    fig.suptitle("5. Relación entre variables numéricas clave y el precio", fontweight="bold", x=0.01, ha="left")
    fig.tight_layout()
    guardar(fig, carpeta, "05_dispersion_vs_precio.png", figuras)


def boxplot_por_grupo(ax, df, var, orden, titulo, rotar=False):
    grupos = [df.loc[df[var] == g, OBJETIVO] for g in orden]
    ax.boxplot(grupos, widths=0.6, patch_artist=True,
               boxprops=dict(facecolor="#cce3fd", edgecolor=AZUL),
               medianprops=dict(color=AZUL, lw=2), whiskerprops=dict(color=AZUL), capprops=dict(color=AZUL),
               flierprops=dict(marker="o", markersize=3, markerfacecolor=NARANJA, markeredgecolor="none"))
    ax.set_xticks(range(1, len(orden) + 1), [str(g) for g in orden],
                  rotation=60 if rotar else 0, ha="right" if rotar else "center")
    ax.yaxis.set_major_formatter(miles)
    ax.set(title=titulo, ylabel="Precio (USD)")


def fig_calidad(df, carpeta, figuras):
    fig, ejes = plt.subplots(1, 3, figsize=(16, 4.5))
    boxplot_por_grupo(ejes[0], df, "OverallQual", sorted(df["OverallQual"].unique()),
                      "Calidad general (OverallQual, 1-10)")
    orden_calidad = [c for c in ["Po", "Fa", "TA", "Gd", "Ex"] if c in df["ExterQual"].unique()]
    boxplot_por_grupo(ejes[1], df, "ExterQual", orden_calidad, "Calidad exterior (ExterQual)")
    orden_cocina = [c for c in ["Po", "Fa", "TA", "Gd", "Ex"] if c in df["KitchenQual"].unique()]
    boxplot_por_grupo(ejes[2], df, "KitchenQual", orden_cocina, "Calidad de la cocina (KitchenQual)")
    fig.suptitle("6. Precio según variables de calidad (Po = malo ... Ex = excelente)",
                 fontweight="bold", x=0.01, ha="left")
    fig.tight_layout()
    guardar(fig, carpeta, "06_precio_por_calidad.png", figuras)


def fig_barrios(df, carpeta, figuras):
    orden = df.groupby("Neighborhood")[OBJETIVO].median().sort_values().index.tolist()
    fig, ax = plt.subplots(figsize=(15, 5.5))
    boxplot_por_grupo(ax, df, "Neighborhood", orden, "7. Precio por barrio (ordenado por mediana)", rotar=True)
    ax.axhline(df[OBJETIVO].median(), color=NARANJA, lw=1.5, ls="--", label="Mediana general")
    ax.legend(frameon=False, loc="upper left")
    guardar(fig, carpeta, "07_precio_por_barrio.png", figuras)


def fig_distribuciones(df, carpeta, figuras):
    variables = ["LotArea", "GrLivArea", "TotalBsmtSF", "1stFlrSF", "GarageArea", "LotFrontage",
                 "MasVnrArea", "YearBuilt", "OpenPorchSF"]
    fig, ejes = plt.subplots(3, 3, figsize=(14, 10))
    for ax, var in zip(ejes.ravel(), variables):
        datos = df[var].dropna()
        ax.hist(datos, bins=40, color=AZUL, edgecolor="white", linewidth=0.4)
        ax.set(title=f"{var} (asimetría {datos.skew():.2f})", ylabel="Viviendas")
    fig.suptitle("8. Distribución de variables numéricas (varias muy sesgadas a la derecha)",
                 fontweight="bold", x=0.01, ha="left")
    fig.tight_layout()
    guardar(fig, carpeta, "08_distribuciones_numericas.png", figuras)


def fig_categoricas(df, carpeta, figuras):
    variables = ["MSZoning", "BldgType", "HouseStyle", "Foundation", "SaleType", "SaleCondition"]
    fig, ejes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, var in zip(ejes.ravel(), variables):
        conteo = df[var].value_counts().sort_values()
        barras = ax.barh(conteo.index, conteo.values, color=AZUL, height=0.7)
        ax.bar_label(barras, padding=3, color=GRIS_TEXTO, fontsize=8)
        ax.set(title=var, xlabel="Viviendas", xlim=(0, conteo.max() * 1.18))
        ax.grid(axis="y", visible=False)
    fig.suptitle("9. Frecuencia de categorías en variables nominales (alto desbalance)",
                 fontweight="bold", x=0.01, ha="left")
    fig.tight_layout()
    guardar(fig, carpeta, "09_frecuencia_categoricas.png", figuras)


def fig_tiempo(df, carpeta, figuras):
    fig, ejes = plt.subplots(1, 2, figsize=(14, 4.5))
    por_anio = df.groupby("YrSold")[OBJETIVO].agg(["median", "count"])
    ejes[0].plot(por_anio.index, por_anio["median"], color=AZUL, lw=2, marker="o", markersize=8)
    for anio, fila in por_anio.iterrows():
        ejes[0].annotate(f"{miles(fila['median'])}\n(n={int(fila['count'])})", (anio, fila["median"]),
                         textcoords="offset points", xytext=(0, 10), ha="center", fontsize=8, color=GRIS_TEXTO)
    ejes[0].set(title="Precio mediano por año de venta", xlabel="Año", ylabel="Precio mediano (USD)",
                xticks=por_anio.index)
    ejes[0].set_ylim(por_anio["median"].min() * 0.9, por_anio["median"].max() * 1.1)
    ejes[0].yaxis.set_major_formatter(miles)

    por_mes = df["MoSold"].value_counts().sort_index()
    meses = ["Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Sep", "Oct", "Nov", "Dic"]
    ejes[1].bar(por_mes.index, por_mes.values, color=AZUL, width=0.7)
    ejes[1].set_xticks(range(1, 13), meses)
    ejes[1].set(title="Número de ventas por mes", ylabel="Viviendas vendidas")
    ejes[1].grid(axis="x", visible=False)
    fig.suptitle("10. Comportamiento temporal de las ventas (2006-2010)", fontweight="bold", x=0.01, ha="left")
    fig.tight_layout()
    guardar(fig, carpeta, "10_ventas_en_el_tiempo.png", figuras)


# ---------------------------------------------------------------------------
# 3. Informe
# ---------------------------------------------------------------------------
def tabla_md(df: pd.DataFrame) -> str:
    """Convierte un DataFrame pequeño en tabla Markdown (sin depender de 'tabulate')."""
    df = df.reset_index()
    filas = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + " --- |" * len(df.columns)]
    filas += ["| " + " | ".join(map(str, fila)) + " |" for fila in df.itertuples(index=False)]
    return "\n".join(filas)


def colinealidad(df, numericas, umbral=0.8):
    m = df[[c for c in numericas if c != OBJETIVO]].corr().abs()
    pares = [(a, b, round(m.loc[a, b], 2)) for i, a in enumerate(m.columns) for b in m.columns[i + 1:]
             if m.loc[a, b] >= umbral]
    return sorted(pares, key=lambda p: -p[2])


def informe(df, res, figuras, salida):
    precio = df[OBJETIVO]
    corr = res["corr"]
    pares = colinealidad(df, res["numericas"])
    sesgadas = res["est_num"].drop(index=[OBJETIVO] + NUMERICAS_CATEGORICAS, errors="ignore")
    sesgadas = sesgadas[sesgadas["asimetria"].abs() > 0.75].sort_values("asimetria", ascending=False)
    muchos_ceros = res["est_num"][res["est_num"]["pct_ceros"] > 50].sort_values("pct_ceros", ascending=False)
    desbalance = res["est_cat"][res["est_cat"]["pct_moda"] >= 90].sort_values("pct_moda", ascending=False)
    barrios = df.groupby("Neighborhood")[OBJETIVO].median().sort_values()
    calidad = df.groupby("OverallQual")[OBJETIVO].median()
    anios = df.groupby("YrSold")[OBJETIVO].median()

    resumen_precio = precio.describe().to_frame("SalePrice (USD)")
    resumen_precio.loc["asimetría"] = precio.skew()
    resumen_precio.loc["curtosis"] = precio.kurt()
    resumen_precio = resumen_precio.round(2)

    columnas_num = ["count", "mean", "std", "min", "50%", "max", "asimetria", "pct_ceros"]
    top_num = res["est_num"].loc[[OBJETIVO] + corr.head(9).index.tolist(), columnas_num]

    md = [
        "# Análisis exploratorio de datos (EDA)",
        "",
        "Proyecto: **Predicción del precio de venta de viviendas residenciales en Ames, Iowa**. "
        "Datos: `train.csv` de la competencia de Kaggle *House Prices – Advanced Regression Techniques*, "
        "sin preprocesar. Este informe lo genera `scripts/eda/main.py`.",
        "",
        "## 1. Descripción general",
        "",
        f"- **Filas:** {len(df):,} viviendas".replace(",", ".") + f" vendidas entre {df['YrSold'].min()} y {df['YrSold'].max()}.",
        f"- **Columnas:** {df.shape[1]}: `Id`, `SalePrice` (objetivo) y 79 variables explicativas.",
        f"- **Tipos según pandas:** {len(res['numericas'])} numéricas (incluye `SalePrice`) y "
        f"{len(res['categoricas'])} de texto. Además, {', '.join('`' + c + '`' for c in NUMERICAS_CATEGORICAS)} "
        "son numéricas pero representan categorías u ordinales.",
        f"- **Filas duplicadas:** {int(df.drop(columns=[LLAVE]).duplicated().sum())}.",
        f"- **Celdas faltantes:** {int(df.isna().sum().sum()):,}".replace(",", ".") + f" en {len(res['faltantes'])} variables.",
        "",
        "## 2. Variable objetivo: SalePrice",
        "",
        tabla_md(resumen_precio),
        "",
        "![Variable objetivo](figuras/01_variable_objetivo.png)",
        "",
        f"- El precio va de {miles(precio.min())} a {miles(precio.max())} dólares. La media "
        f"({miles(precio.mean())}) es mayor que la mediana ({miles(precio.median())}): la distribución tiene "
        f"una cola larga a la derecha (asimetría {precio.skew():.2f}, curtosis {precio.kurt():.2f}).",
        f"- Con `log(1 + SalePrice)` la asimetría baja a {np.log1p(precio).skew():.2f} y la distribución queda "
        "casi simétrica. Por eso el modelo se entrena sobre el logaritmo del precio, lo que además coincide con la "
        "métrica de Kaggle (RMSE sobre el logaritmo).",
        "",
        "## 3. Estadísticas descriptivas",
        "",
        "Variables numéricas más relacionadas con el precio (la tabla completa está en "
        "`estadisticas_numericas.csv`):",
        "",
        tabla_md(top_num.round(1)),
        "",
        f"Variables categóricas con una categoría dominante (≥ 90 % de las viviendas). Aportan poca información "
        f"y en el modelo pueden generar columnas casi vacías (tabla completa en `estadisticas_categoricas.csv`):",
        "",
        tabla_md(desbalance[["n_categorias", "moda", "pct_moda"]]),
        "",
        "![Frecuencia de categorías](figuras/09_frecuencia_categoricas.png)",
        "",
        "## 4. Valores faltantes",
        "",
        tabla_md(res["faltantes"]),
        "",
        "![Valores faltantes](figuras/02_valores_faltantes.png)",
        "",
        "- `PoolQC`, `MiscFeature`, `Alley`, `Fence`, `MasVnrType` y `FireplaceQu` tienen más del 45 % de "
        "faltantes, pero según la documentación `NA` significa que la vivienda **no tiene** ese elemento. "
        "Por eso no se eliminan: se reemplazan por la categoría \"Ninguno\".",
        "- Las variables de garaje (81 faltantes) y de sótano (37-38) tienen casi los mismos conteos: son las "
        "viviendas sin garaje o sin sótano.",
        "- Los faltantes reales son pocos: `LotFrontage` (17,7 %), `MasVnrArea` (8) y `Electrical` (1). "
        "Se imputan con la mediana del barrio, la mediana o la moda.",
        "",
        "## 5. Relación de las variables con el precio",
        "",
        "![Correlación con el precio](figuras/03_correlacion_con_precio.png)",
        "",
        "Las 10 variables numéricas con mayor correlación con el precio:",
        "",
        tabla_md(corr.head(10).round(3).to_frame("correlación")),
        "",
        "![Mapa de calor](figuras/04_mapa_calor_correlaciones.png)",
        "",
        "![Dispersión](figuras/05_dispersion_vs_precio.png)",
        "",
        f"- **Tamaño:** `GrLivArea` (r = {corr['GrLivArea']:.2f}), `GarageCars`, `GarageArea` y `TotalBsmtSF` "
        "tienen relación lineal positiva con el precio, y la dispersión crece con el tamaño (heterocedasticidad), "
        "lo que también favorece usar el logaritmo.",
        "- **Atípicos:** hay 2 viviendas con más de 4.000 pies² de área habitable vendidas por menos de 300k "
        "(puntos naranjas). Rompen la tendencia y el autor del dataset recomienda excluirlas; se eliminan en el "
        "preprocesamiento.",
        f"- **Antigüedad:** las casas más nuevas tienden a ser más caras (`YearBuilt`, r = {corr['YearBuilt']:.2f}).",
        "",
        "![Precio por calidad](figuras/06_precio_por_calidad.png)",
        "",
        f"- **Calidad:** `OverallQual` es la variable más correlacionada (r = {corr['OverallQual']:.2f}). "
        f"La mediana del precio pasa de {miles(calidad.iloc[0])} en calidad {calidad.index[0]} a "
        f"{miles(calidad.iloc[-1])} en calidad {calidad.index[-1]}, y crece de forma casi exponencial. "
        "Las calidades exterior y de cocina muestran el mismo patrón ordenado, por eso se codifican como "
        "ordinales (0, 1, 2...) y no con one-hot.",
        "",
        "![Precio por barrio](figuras/07_precio_por_barrio.png)",
        "",
        f"- **Ubicación:** la mediana por barrio va de {miles(barrios.iloc[0])} ({barrios.index[0]}) a "
        f"{miles(barrios.iloc[-1])} ({barrios.index[-1]}). El barrio es un predictor fuerte y se incluye con "
        "one-hot encoding; también se usa para imputar `LotFrontage`.",
        "",
        "## 6. Distribución de las variables numéricas",
        "",
        "![Distribuciones](figuras/08_distribuciones_numericas.png)",
        "",
        f"- {len(sesgadas)} variables numéricas tienen |asimetría| > 0,75, por ejemplo "
        f"{', '.join('`' + c + '`' for c in sesgadas.index[:6])}. En el preprocesamiento se les aplica "
        "`log(1 + x)` para reducir el sesgo.",
        f"- {len(muchos_ceros)} variables tienen más del 50 % de ceros (la mayoría de casas no tiene ese "
        f"elemento): {', '.join('`' + c + '`' for c in muchos_ceros.index)}. Por eso se crean indicadores como "
        "`HasPool`, `Has2ndFloor` o `HasGarage`, y áreas agregadas como `TotalPorchSF`.",
        "",
        "## 7. Comportamiento en el tiempo",
        "",
        "![Ventas en el tiempo](figuras/10_ventas_en_el_tiempo.png)",
        "",
        f"- El precio mediano por año se mantiene estable ({miles(anios.min())} a {miles(anios.max())}), "
        "aunque el periodo incluye la crisis hipotecaria de 2008. 2010 tiene menos ventas porque los datos "
        "llegan solo hasta julio.",
        "- Las ventas se concentran entre mayo y julio (estacionalidad). `MoSold` y `YrSold` se tratan como "
        "categóricas.",
        "",
        "## 8. Multicolinealidad",
        "",
        "Pares de variables explicativas con |correlación| ≥ 0,8:",
        "",
        tabla_md(pd.DataFrame(pares, columns=["variable_1", "variable_2", "correlación"]).set_index("variable_1"))
        if pares else "No se encontraron pares con correlación ≥ 0,8.",
        "",
        "Estas variables miden casi lo mismo (por ejemplo, carros que caben en el garaje y área del garaje). "
        "Para modelos lineales se usará regularización (Ridge, Lasso, ElasticNet), que maneja bien la colinealidad; "
        "los modelos de árboles no se ven afectados.",
        "",
        "## 9. Conclusiones para el preprocesamiento y el modelamiento",
        "",
        "1. Modelar `log(1 + SalePrice)` en lugar del precio original.",
        "2. Eliminar los 2 atípicos de área > 4.000 pies² y precio < 300k.",
        "3. Tratar los `NA` que significan \"no tiene\" como una categoría y no como dato perdido; imputar solo "
        "los faltantes reales.",
        "4. Codificar como ordinales las variables de calidad y como one-hot las nominales (barrio, zonificación, "
        "tipo de venta, etc.).",
        "5. Aplicar `log(1 + x)` a las variables numéricas sesgadas y crear variables agregadas (área total, "
        "baños totales, edad de la vivienda) e indicadores de presencia.",
        "6. Usar modelos regularizados o de árboles por la multicolinealidad entre variables de tamaño.",
        "",
        "## Archivos generados",
        "",
        "- `estadisticas_numericas.csv`, `estadisticas_categoricas.csv`, `valores_faltantes.csv`, "
        "`correlaciones_saleprice.csv`",
        "- Figuras: " + ", ".join(f"`figuras/{f}`" for f in figuras),
        "",
    ]
    (salida / "resumen_eda.md").write_text("\n".join(md), encoding="utf-8")


# ---------------------------------------------------------------------------
# Programa principal
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Análisis exploratorio del dataset House Prices.")
    parser.add_argument("--input-dir", type=Path, default=DIR_ENTRADA)
    parser.add_argument("--output-dir", type=Path, default=DIR_SALIDA)
    args = parser.parse_args()

    df = pd.read_csv(args.input_dir / "train.csv")
    carpeta_fig = args.output_dir / "figuras"
    carpeta_fig.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Datos cargados: {df.shape[0]:,} filas x {df.shape[1]} columnas")
    res = estadisticas(df, args.output_dir)
    print("[INFO] Estadísticas descriptivas guardadas.")

    figuras = []
    fig_objetivo(df, carpeta_fig, figuras)
    fig_faltantes(res["faltantes"], carpeta_fig, figuras)
    fig_correlacion_objetivo(res["corr"], carpeta_fig, figuras)
    fig_mapa_calor(df, res["corr"], carpeta_fig, figuras)
    fig_dispersion(df, carpeta_fig, figuras)
    fig_calidad(df, carpeta_fig, figuras)
    fig_barrios(df, carpeta_fig, figuras)
    fig_distribuciones(df, carpeta_fig, figuras)
    fig_categoricas(df, carpeta_fig, figuras)
    fig_tiempo(df, carpeta_fig, figuras)
    print(f"[INFO] {len(figuras)} figuras guardadas en {carpeta_fig}")

    informe(df, res, figuras, args.output_dir)
    print(f"[INFO] Informe guardado en {args.output_dir / 'resumen_eda.md'}")

    print("\nResumen de SalePrice:")
    print(df[OBJETIVO].describe().round(0).to_string())
    print("\nTop 10 correlaciones con SalePrice:")
    print(res["corr"].head(10).round(3).to_string())


if __name__ == "__main__":
    main()