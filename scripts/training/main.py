import argparse
import json
import time
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.dummy import DummyRegressor  # noqa: E402
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor, VotingRegressor  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge  # noqa: E402
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score  # noqa: E402
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score, train_test_split  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import RobustScaler  # noqa: E402
from sklearn.svm import SVR  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)

try:
    from xgboost import XGBRegressor
except ImportError:
    XGBRegressor = None
try:
    from lightgbm import LGBMRegressor
except ImportError:
    LGBMRegressor = None

# ---------------------------------------------------------------------------
# Configuración
# ---------------------------------------------------------------------------
RAIZ_REPO = Path(__file__).resolve().parents[2]
DIR_ENTRADA = RAIZ_REPO / "data" / "features"
DIR_MODELOS = RAIZ_REPO / "models"
DIR_RESULTADOS = RAIZ_REPO / "docs" / "modeling" / "resultados"

LLAVE = "Id"
OBJETIVO = "SalePrice_log"
SEMILLA = 42
PROPORCION_HOLDOUT = 0.20
META_RMSE = 0.14   # criterio de éxito del project charter
META_MAPE = 0.10

AZUL, NARANJA, GRIS, GRIS_TEXTO, GRIS_GRILLA = "#257de0", "#f47230", "#c2c2c2", "#666666", "#e7e7e7"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 130, "savefig.bbox": "tight", "font.size": 10,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.edgecolor": GRIS,
    "axes.labelcolor": GRIS_TEXTO, "xtick.color": GRIS_TEXTO, "ytick.color": GRIS_TEXTO,
    "axes.grid": True, "grid.color": GRIS_GRILLA, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
})


def escalado(modelo):
    """Pipeline con escalamiento robusto (se ajusta solo con los datos de entrenamiento de cada partición)."""
    return make_pipeline(RobustScaler(), modelo)


def lineas_base():
    return {
        "Mediana (Dummy)": DummyRegressor(strategy="median"),
        "Regresión lineal": escalado(LinearRegression()),
    }


def candidatos(rapido: bool):
    """Modelos candidatos y su rejilla de hiperparámetros."""
    m = {
        "Ridge": (escalado(Ridge()), {"ridge__alpha": np.logspace(0, 2.5, 6 if rapido else 15)}),
        "Lasso": (escalado(Lasso(max_iter=50000)),
                  {"lasso__alpha": np.logspace(-4.5, -2.5, 5 if rapido else 12)}),
        "ElasticNet": (escalado(ElasticNet(max_iter=50000)),
                       {"elasticnet__alpha": np.logspace(-4, -2.5, 4 if rapido else 8),
                        "elasticnet__l1_ratio": [0.3, 0.7] if rapido else [0.1, 0.3, 0.5, 0.7, 0.9]}),
        "SVR": (escalado(SVR()),
                {"svr__C": [5, 20] if rapido else [5, 10, 20, 50, 100],
                 "svr__epsilon": [0.01] if rapido else [0.005, 0.01, 0.03],
                 "svr__gamma": [0.0005] if rapido else [0.0001, 0.0003, 0.0005, 0.001]}),
        "Random Forest": (RandomForestRegressor(n_estimators=150 if rapido else 400, random_state=SEMILLA, n_jobs=1),
                          {"max_features": [0.3] if rapido else [0.2, 0.33, 0.5],
                           "min_samples_leaf": [1, 2] if rapido else [1, 2, 4]}),
        "Gradient Boosting": (GradientBoostingRegressor(loss="huber", subsample=0.8, random_state=SEMILLA),
                              {"n_estimators": [600] if rapido else [1000, 2000],
                               "learning_rate": [0.05] if rapido else [0.02, 0.05],
                               "max_depth": [3] if rapido else [3, 4],
                               "max_features": ["sqrt"]}),
    }
    if XGBRegressor is not None:
        m["XGBoost"] = (XGBRegressor(objective="reg:squarederror", subsample=0.7, colsample_bytree=0.5,
                                     random_state=SEMILLA, n_jobs=1, verbosity=0),
                        {"n_estimators": [800] if rapido else [1500, 3000],
                         "learning_rate": [0.03] if rapido else [0.01, 0.03],
                         "max_depth": [3] if rapido else [3, 4]})
    if LGBMRegressor is not None:
        m["LightGBM"] = (LGBMRegressor(objective="regression", subsample=0.8, subsample_freq=1,
                                       colsample_bytree=0.5, random_state=SEMILLA, n_jobs=1, verbose=-1),
                         {"n_estimators": [800] if rapido else [1000, 2500],
                          "learning_rate": [0.03] if rapido else [0.01, 0.03],
                          "num_leaves": [8] if rapido else [6, 12],
                          "min_child_samples": [10]})
    return m


FAMILIA = {"Ridge": "lineal", "Lasso": "lineal", "ElasticNet": "lineal", "SVR": "kernel",
           "Random Forest": "arboles", "Gradient Boosting": "boosting", "XGBoost": "boosting",
           "LightGBM": "boosting"}


# ---------------------------------------------------------------------------
# Métricas
# ---------------------------------------------------------------------------
def metricas(y_log_real, y_log_pred) -> dict:
    real, pred = np.expm1(y_log_real), np.expm1(y_log_pred)
    return {
        "RMSE_log": np.sqrt(mean_squared_error(y_log_real, y_log_pred)),
        "R2_log": r2_score(y_log_real, y_log_pred),
        "MAE_USD": mean_absolute_error(real, pred),
        "RMSE_USD": np.sqrt(mean_squared_error(real, pred)),
        "MAPE": mean_absolute_percentage_error(real, pred),
    }


def rmse_cv(modelo, X, y, cv) -> np.ndarray:
    return -cross_val_score(modelo, X, y, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=-1)


# ---------------------------------------------------------------------------
# Figuras
# ---------------------------------------------------------------------------
def fig_comparacion(tabla: pd.DataFrame, nombre_final: str, ruta: Path) -> None:
    t = tabla.sort_values("RMSE_log_CV_media", ascending=False)
    colores = [NARANJA if n == nombre_final else (GRIS if t.loc[n, "tipo"] == "línea base" else AZUL)
               for n in t.index]
    fig, ax = plt.subplots(figsize=(9, 0.45 * len(t) + 1.5))
    ax.barh(t.index, t["RMSE_log_CV_media"], xerr=t["RMSE_log_CV_desv"], color=colores, height=0.65,
            error_kw=dict(ecolor=GRIS_TEXTO, lw=1, capsize=3))
    for i, v in enumerate(t["RMSE_log_CV_media"]):
        ax.text(v + t["RMSE_log_CV_desv"].iloc[i] + 0.008, i, f"{v:.4f}", va="center", fontsize=8, color=GRIS_TEXTO)
    ax.axvline(META_RMSE, color="#191919", ls="--", lw=1.2)
    ax.text(META_RMSE, len(t) - 0.4, f" Meta ≤ {META_RMSE}", fontsize=8, color="#191919")
    ax.set(title="RMSE en validación cruzada (5 particiones, log del precio)\n"
                 "Gris: línea base · Azul: candidatos · Naranja: modelo final",
           xlabel="RMSE log(precio)  —  menor es mejor", xlim=(0, max(0.45, t["RMSE_log_CV_media"].max() * 1.15)))
    ax.grid(axis="y", visible=False)
    fig.savefig(ruta)
    plt.close(fig)


def fig_prediccion(y_real, y_pred, titulo, ruta: Path) -> None:
    real, pred = np.expm1(y_real), np.expm1(y_pred)
    fig, ejes = plt.subplots(1, 2, figsize=(13, 5))
    ax = ejes[0]
    ax.scatter(real, pred, s=14, alpha=0.6, color=AZUL, edgecolor="none")
    lim = [min(real.min(), pred.min()) * 0.95, max(real.max(), pred.max()) * 1.05]
    ax.plot(lim, lim, color=NARANJA, lw=1.5, label="Predicción perfecta")
    ax.set(xlim=lim, ylim=lim, title="Precio real vs. predicho", xlabel="Precio real (USD)", ylabel="Precio predicho (USD)")
    for eje in (ax.xaxis, ax.yaxis):
        eje.set_major_formatter(lambda x, _: f"{x / 1000:,.0f}k")
    ax.legend(frameon=False)
    ax = ejes[1]
    resid = y_real - y_pred
    ax.scatter(pred, resid, s=14, alpha=0.6, color=AZUL, edgecolor="none")
    ax.axhline(0, color=NARANJA, lw=1.5)
    ax.xaxis.set_major_formatter(lambda x, _: f"{x / 1000:,.0f}k")
    ax.set(title="Residuos (log real − log predicho)", xlabel="Precio predicho (USD)", ylabel="Residuo (log)")
    fig.suptitle(titulo, fontweight="bold", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(ruta)
    plt.close(fig)


def fig_importancia(imp: pd.DataFrame, ruta: Path) -> None:
    top = imp.head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(top.index, top["importancia_media"], xerr=top["importancia_desv"], color=AZUL, height=0.65,
            error_kw=dict(ecolor=GRIS_TEXTO, lw=1, capsize=2))
    ax.set(title="Importancia por permutación (hold-out): 20 variables principales",
           xlabel="Aumento del RMSE log al permutar la variable")
    ax.grid(axis="y", visible=False)
    fig.savefig(ruta)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Programa principal
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Entrena, compara y selecciona modelos de regresión.")
    parser.add_argument("--input-dir", type=Path, default=DIR_ENTRADA)
    parser.add_argument("--models-dir", type=Path, default=DIR_MODELOS)
    parser.add_argument("--results-dir", type=Path, default=DIR_RESULTADOS)
    parser.add_argument("--rapido", action="store_true", help="Rejillas pequeñas para una prueba rápida.")
    args = parser.parse_args()
    inicio = time.time()

    train = pd.read_csv(args.input_dir / "train_features.csv")
    test = pd.read_csv(args.input_dir / "test_features.csv")
    X = train.drop(columns=[LLAVE, OBJETIVO])
    y = train[OBJETIVO]
    X_test = test.drop(columns=[LLAVE])

    X_dev, X_hold, y_dev, y_hold = train_test_split(X, y, test_size=PROPORCION_HOLDOUT, random_state=SEMILLA)
    cv = KFold(n_splits=5, shuffle=True, random_state=SEMILLA)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.models_dir.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] {X.shape[1]} características. Desarrollo: {len(X_dev)} viviendas, hold-out: {len(X_hold)}.")
    if XGBRegressor is None or LGBMRegressor is None:
        print("[INFO] XGBoost y/o LightGBM no están instalados; se omiten "
              "(pip install xgboost lightgbm para incluirlos).")

    filas, ajustados, hiper = [], {}, {}

    # 1. Línea base
    for nombre, modelo in lineas_base().items():
        rmse = rmse_cv(modelo, X_dev, y_dev, cv)
        ajustados[nombre] = clone(modelo).fit(X_dev, y_dev)
        filas.append({"modelo": nombre, "tipo": "línea base", "RMSE_log_CV_media": rmse.mean(),
                      "RMSE_log_CV_desv": rmse.std(), "segundos": 0})
        print(f"[BASE] {nombre:<20} RMSE CV = {rmse.mean():.4f} ± {rmse.std():.4f}")

    # 2. Candidatos con búsqueda de hiperparámetros
    for nombre, (modelo, rejilla) in candidatos(args.rapido).items():
        t0 = time.time()
        busqueda = GridSearchCV(modelo, rejilla, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=-1)
        busqueda.fit(X_dev, y_dev)
        i = busqueda.best_index_
        media = -busqueda.cv_results_["mean_test_score"][i]
        desv = busqueda.cv_results_["std_test_score"][i]
        ajustados[nombre] = busqueda.best_estimator_
        hiper[nombre] = {k.split("__")[-1]: (float(v) if isinstance(v, (np.floating, float)) else v)
                         for k, v in busqueda.best_params_.items()}
        filas.append({"modelo": nombre, "tipo": "candidato", "RMSE_log_CV_media": media,
                      "RMSE_log_CV_desv": desv, "segundos": round(time.time() - t0)})
        print(f"[CAND] {nombre:<20} RMSE CV = {media:.4f} ± {desv:.4f}  {hiper[nombre]}  ({time.time() - t0:.0f} s)")

    # 3. Ensamble: promedio de los mejores candidatos de familias distintas
    cand = sorted((f for f in filas if f["tipo"] == "candidato"), key=lambda f: f["RMSE_log_CV_media"])
    elegidos, familias = [], set()
    for f in cand:
        if FAMILIA[f["modelo"]] not in familias:
            elegidos.append(f["modelo"])
            familias.add(FAMILIA[f["modelo"]])
        if len(elegidos) == 3:
            break
    ensamble = VotingRegressor([(n, clone(ajustados[n])) for n in elegidos])
    rmse = rmse_cv(ensamble, X_dev, y_dev, cv)
    nombre_ens = "Ensamble (" + " + ".join(elegidos) + ")"
    ajustados[nombre_ens] = ensamble.fit(X_dev, y_dev)
    hiper[nombre_ens] = {"modelos": elegidos, "ponderacion": "promedio simple"}
    filas.append({"modelo": nombre_ens, "tipo": "ensamble", "RMSE_log_CV_media": rmse.mean(),
                  "RMSE_log_CV_desv": rmse.std(), "segundos": 0})
    print(f"[ENS ] {nombre_ens} RMSE CV = {rmse.mean():.4f} ± {rmse.std():.4f}")

    # 4. Evaluación en hold-out de todos los modelos (solo informativa: la elección se hace con la CV)
    tabla = pd.DataFrame(filas).set_index("modelo")
    for nombre, modelo in ajustados.items():
        for k, v in metricas(y_hold, modelo.predict(X_hold)).items():
            tabla.loc[nombre, f"{k}_holdout"] = v
    tabla = tabla.sort_values("RMSE_log_CV_media")
    nombre_final = tabla[tabla["tipo"] != "línea base"].index[0]
    tabla["final"] = tabla.index == nombre_final
    tabla.round(4).to_csv(args.results_dir / "comparacion_modelos.csv")
    (args.results_dir / "mejores_hiperparametros.json").write_text(
        json.dumps(hiper, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    final = ajustados[nombre_final]
    pred_hold = final.predict(X_hold)
    m_final = metricas(y_hold, pred_hold)
    print(f"\n[FINAL] {nombre_final}")
    print(f"        RMSE log CV = {tabla.loc[nombre_final, 'RMSE_log_CV_media']:.4f} | hold-out: "
          f"RMSE log = {m_final['RMSE_log']:.4f}, MAE = {m_final['MAE_USD']:,.0f} USD, "
          f"MAPE = {m_final['MAPE']:.2%}, R² = {m_final['R2_log']:.3f}")
    cumple = m_final["RMSE_log"] <= META_RMSE and m_final["MAPE"] < META_MAPE
    print(f"        Criterios del charter (RMSE ≤ {META_RMSE} y MAPE < {META_MAPE:.0%}): "
          f"{'CUMPLE' if cumple else 'NO CUMPLE'}")

    # 5. Figuras y análisis del modelo final
    fig_comparacion(tabla, nombre_final, args.results_dir / "comparacion_modelos.png")
    fig_prediccion(y_hold.values, pred_hold, f"Modelo final en hold-out: {nombre_final}",
                   args.results_dir / "modelo_final_holdout.png")
    base_lineal = ajustados["Regresión lineal"]
    fig_prediccion(y_hold.values, base_lineal.predict(X_hold), "Línea base (regresión lineal) en hold-out",
                   args.results_dir / "linea_base_holdout.png")

    perm = permutation_importance(final, X_hold, y_hold, scoring="neg_root_mean_squared_error",
                                  n_repeats=5, random_state=SEMILLA, n_jobs=-1)
    imp = pd.DataFrame({"importancia_media": perm.importances_mean, "importancia_desv": perm.importances_std},
                       index=X.columns).sort_values("importancia_media", ascending=False)
    imp.round(5).to_csv(args.results_dir / "importancia_variables.csv")
    fig_importancia(imp, args.results_dir / "importancia_variables.png")

    errores = pd.DataFrame({"Id": train.loc[X_hold.index, LLAVE], "precio_real": np.expm1(y_hold),
                            "precio_predicho": np.expm1(pred_hold)})
    errores["error_pct"] = (errores["precio_predicho"] / errores["precio_real"] - 1) * 100
    errores.round(1).sort_values("error_pct", key=abs, ascending=False).to_csv(
        args.results_dir / "errores_holdout.csv", index=False)

    # 6. Reentrenar el modelo final con todo train y predecir test
    modelo_produccion = clone(final).fit(X, y)
    joblib.dump({"modelo": modelo_produccion, "nombre": nombre_final, "columnas": list(X.columns),
                 "objetivo": "log1p(SalePrice)"}, args.models_dir / "modelo_final.joblib")
    pd.DataFrame({"Id": test[LLAVE], "SalePrice": np.expm1(modelo_produccion.predict(X_test))}).to_csv(
        args.models_dir / "submission.csv", index=False)

    resumen = {"modelo_final": nombre_final, "metricas_holdout": m_final,
               "rmse_log_cv": float(tabla.loc[nombre_final, "RMSE_log_CV_media"]),
               "cumple_criterios": bool(cumple), "n_caracteristicas": X.shape[1],
               "n_desarrollo": len(X_dev), "n_holdout": len(X_hold),
               "minutos": round((time.time() - inicio) / 60, 1)}
    (args.results_dir / "resumen_modelo_final.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False),
                                                                 encoding="utf-8")
    print("\n" + tabla[["tipo", "RMSE_log_CV_media", "RMSE_log_CV_desv", "RMSE_log_holdout", "MAE_USD_holdout",
                        "MAPE_holdout"]].round(4).to_string())
    print(f"\n[INFO] Modelo guardado en {args.models_dir / 'modelo_final.joblib'}")
    print(f"[INFO] Resultados en {args.results_dir}  ({resumen['minutos']} min)")


if __name__ == "__main__":
    main()
