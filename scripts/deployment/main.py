"""
Construcción del artefacto de producción - Proyecto: Predicción del precio de viviendas

Empaqueta en un solo archivo todo lo necesario para predecir en producción:
  - los parámetros del preprocesamiento y la extracción de características (aprendidos con train.csv),
  - el modelo final entrenado (models/modelo_final.joblib),
  - metadatos: nombre, métricas, fecha y versiones de las librerías.

Antes de guardar, VERIFICA que el preprocesador de producción produzca exactamente las mismas
características que el flujo por lotes (data/features/*.csv). Si hay diferencias, se detiene.

Entrada : data/raw/train.csv, data/raw/test.csv, data/features/*.csv, models/modelo_final.joblib,
          docs/modeling/resultados/resumen_modelo_final.json
Salida  : models/pipeline_produccion.joblib

Uso (desde la raíz del repositorio, después de scripts/training/main.py):
  python scripts/deployment/main.py
"""

import json
import platform
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocesador import Preprocesador  # noqa: E402

RAIZ_REPO = Path(__file__).resolve().parents[2]
DIR_RAW = RAIZ_REPO / "data" / "raw"
DIR_FEATURES = RAIZ_REPO / "data" / "features"
DIR_MODELOS = RAIZ_REPO / "models"
RESUMEN = RAIZ_REPO / "docs" / "modeling" / "resultados" / "resumen_modelo_final.json"
VERSION_MODELO = "1.0.0"


def verificar(prep: Preprocesador, crudo: pd.DataFrame, esperado: pd.DataFrame, nombre: str) -> None:
    """Compara las características de producción con las del flujo por lotes."""
    esperado = esperado.set_index("Id")
    crudo = crudo.set_index("Id").loc[esperado.index].reset_index()
    obtenido = prep.transform(crudo)
    obtenido.index = esperado.index
    esperado = esperado[obtenido.columns]
    diferencia = np.abs(obtenido.values - esperado.values.astype(float))
    if diferencia.max() > 1e-6:
        fila, col = np.unravel_index(diferencia.argmax(), diferencia.shape)
        raise SystemExit(f"[ERROR] {nombre}: diferencia {diferencia.max():.6f} en la columna "
                         f"{obtenido.columns[col]} (Id {esperado.index[fila]}).")
    print(f"[OK] {nombre}: {len(obtenido)} viviendas x {obtenido.shape[1]} características idénticas "
          "al flujo por lotes.")


def escribir_requisitos(ruta: Path) -> None:
    """Fija en producción las MISMAS versiones de las librerías con que se entrenó el modelo.

    Un modelo guardado con joblib solo se garantiza compatible con la misma versión de
    scikit-learn (y de numpy/scipy). Este archivo lo usa el Dockerfile.
    """
    from importlib.metadata import PackageNotFoundError, version

    def v(paquete):
        try:
            return version(paquete)
        except PackageNotFoundError:
            return None

    exactos = ["scikit-learn", "numpy", "scipy", "pandas", "joblib"]
    servicio = ["fastapi", "uvicorn", "pydantic", "python-multipart"]
    lineas = [f"# Generado por scripts/deployment/main.py el {datetime.now():%Y-%m-%d}",
              f"# Python usado en el entrenamiento: {platform.python_version()}",
              "# Librerías del modelo: versión exacta del entrenamiento"]
    lineas += [f"{p}=={v(p)}" for p in exactos if v(p)]
    lineas.append("# Librerías del servicio web")
    lineas += [f"{p}>={v(p)}" if v(p) else p for p in servicio]
    ruta.write_text("\n".join(lineas) + "\n", encoding="utf-8")
    print(f"[INFO] Requisitos de producción escritos en {ruta}")


def main() -> None:
    train = pd.read_csv(DIR_RAW / "train.csv")
    test = pd.read_csv(DIR_RAW / "test.csv")
    artefacto_modelo = joblib.load(DIR_MODELOS / "modelo_final.joblib")
    columnas = artefacto_modelo["columnas"]

    prep = Preprocesador().fit(train, columnas)
    print(f"[INFO] Preprocesador ajustado con {len(train)} viviendas de train.csv.")

    verificar(prep, train.drop(columns=["SalePrice"]), pd.read_csv(DIR_FEATURES / "train_features.csv")
              .drop(columns=["SalePrice_log"]), "train")
    verificar(prep, test, pd.read_csv(DIR_FEATURES / "test_features.csv"), "test")

    # Verificación de punta a punta: mismas predicciones que models/submission.csv
    modelo = artefacto_modelo["modelo"]
    pred = np.expm1(modelo.predict(prep.transform(test)))
    sub = pd.read_csv(DIR_MODELOS / "submission.csv")
    if not np.allclose(pred, sub["SalePrice"].values, rtol=1e-6):
        raise SystemExit("[ERROR] Las predicciones no coinciden con models/submission.csv.")
    print("[OK] Las predicciones coinciden con models/submission.csv.")

    metricas = json.loads(RESUMEN.read_text(encoding="utf-8")) if RESUMEN.exists() else {}
    artefacto = {
        "modelo": modelo,
        "preprocesador": prep.to_dict(),
        "metadatos": {
            "nombre": artefacto_modelo["nombre"],
            "version": VERSION_MODELO,
            "fecha_construccion": datetime.now().isoformat(timespec="seconds"),
            "objetivo": "log1p(SalePrice); la API devuelve el precio en USD",
            "n_caracteristicas": len(columnas),
            "metricas_holdout": metricas.get("metricas_holdout", {}),
            "rmse_log_cv": metricas.get("rmse_log_cv"),
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
    }
    escribir_requisitos(DIR_MODELOS / "requirements_produccion.txt")
    destino = DIR_MODELOS / "pipeline_produccion.joblib"
    joblib.dump(artefacto, destino, compress=3)
    print(f"[INFO] Artefacto de producción guardado en {destino} "
          f"({destino.stat().st_size / 1e6:.1f} MB), versión {VERSION_MODELO}.")


if __name__ == "__main__":
    main()
