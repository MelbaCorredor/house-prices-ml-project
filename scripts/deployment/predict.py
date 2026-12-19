"""
Predicción por lotes - Proyecto: Predicción del precio de viviendas (Ames, Iowa)

Alternativa a la API para procesos programados (por ejemplo, valorar cada noche un archivo con
viviendas nuevas). Lee un CSV con las 79 variables de Kaggle (formato de test.csv) y escribe un
CSV con el precio estimado de cada vivienda.

Uso (desde la raíz del repositorio):
  python scripts/deployment/predict.py data/raw/test.csv predicciones.csv
  python scripts/deployment/predict.py nuevas_viviendas.csv salida.csv --modelo models/pipeline_produccion.joblib
"""

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocesador import Preprocesador  # noqa: E402

RAIZ_REPO = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser(description="Predice el precio de viviendas desde un CSV.")
    parser.add_argument("entrada", type=Path, help="CSV con las variables de las viviendas")
    parser.add_argument("salida", type=Path, help="CSV de salida con Id y SalePrice")
    parser.add_argument("--modelo", type=Path, default=RAIZ_REPO / "models" / "pipeline_produccion.joblib")
    args = parser.parse_args()

    artefacto = joblib.load(args.modelo)
    prep = Preprocesador.from_dict(artefacto["preprocesador"])
    df = pd.read_csv(args.entrada)
    precios = np.expm1(artefacto["modelo"].predict(prep.transform(df)))

    ids = df["Id"] if "Id" in df else pd.RangeIndex(1, len(df) + 1)
    pd.DataFrame({"Id": ids, "SalePrice": precios.round(2)}).to_csv(args.salida, index=False)
    con_avisos = sum(1 for a in prep.advertencias(df) if a)
    print(f"[OK] {len(df)} viviendas valoradas con {artefacto['metadatos']['nombre']} "
          f"v{artefacto['metadatos']['version']}. Resultado en {args.salida}")
    print(f"     Precio medio estimado: {precios.mean():,.0f} USD. "
          f"Viviendas con datos imputados o categorías nuevas: {con_avisos}.")


if __name__ == "__main__":
    main()
