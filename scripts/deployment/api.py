"""
API REST de predicción - Proyecto: Predicción del precio de viviendas (Ames, Iowa)

Expone el modelo final mediante FastAPI. Recibe las características crudas de una o varias
viviendas (las mismas 79 variables de Kaggle) y devuelve el precio estimado en USD.

Endpoints
  GET  /            -> mensaje de bienvenida y enlaces
  GET  /health      -> estado del servicio (para monitoreo)
  GET  /modelo      -> metadatos del modelo (nombre, versión, métricas, versiones de librerías)
  GET  /variables   -> variables de entrada esperadas, tipo y categorías válidas
  POST /predict     -> predicción para una lista de viviendas en JSON
  POST /predict/csv -> predicción por lotes subiendo un CSV con el formato de test.csv
  GET  /docs        -> documentación interactiva (Swagger UI), generada por FastAPI

Variables de entorno
  MODELO_PATH  ruta del artefacto (por defecto models/pipeline_produccion.joblib)
  API_KEY      si se define, todas las predicciones exigen el encabezado X-API-Key
  LOG_DIR      carpeta del registro de predicciones (por defecto logs/)
  MAX_VIVIENDAS número máximo de viviendas por solicitud (por defecto 5000)

Ejecución local (desde la raíz del repositorio):
  uvicorn api:app --app-dir scripts/deployment --host 0.0.0.0 --port 8000
"""

import io
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, create_model

sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocesador import Preprocesador  # noqa: E402

RAIZ_REPO = Path(__file__).resolve().parents[2]
MODELO_PATH = Path(os.getenv("MODELO_PATH", RAIZ_REPO / "models" / "pipeline_produccion.joblib"))
API_KEY = os.getenv("API_KEY")
LOG_DIR = Path(os.getenv("LOG_DIR", RAIZ_REPO / "logs"))
MAX_VIVIENDAS = int(os.getenv("MAX_VIVIENDAS", "5000"))
EJEMPLO = Path(__file__).resolve().parent / "ejemplo_vivienda.json"

# ---------------------------------------------------------------------------
# Carga del modelo (una sola vez, al iniciar el servicio)
# ---------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("api")

if not MODELO_PATH.exists():
    raise RuntimeError(f"No se encontró el artefacto del modelo en {MODELO_PATH}. "
                       "Ejecute primero: python scripts/deployment/main.py")
ARTEFACTO = joblib.load(MODELO_PATH)
MODELO = ARTEFACTO["modelo"]
PREP = Preprocesador.from_dict(ARTEFACTO["preprocesador"])
META = ARTEFACTO["metadatos"]
RMSE_LOG = META.get("metricas_holdout", {}).get("RMSE_log", 0.106)
INICIO = datetime.now(timezone.utc)
log.info("Modelo cargado: %s v%s", META["nombre"], META["version"])
import sklearn  # noqa: E402

if sklearn.__version__ != META.get("scikit_learn"):
    log.warning("scikit-learn %s es distinto al del entrenamiento (%s): las predicciones podrían cambiar. "
                "Instale las versiones de models/requirements_produccion.txt.",
                sklearn.__version__, META.get("scikit_learn"))

LOG_DIR.mkdir(parents=True, exist_ok=True)
registro = logging.getLogger("predicciones")
_manejador = logging.FileHandler(LOG_DIR / "predicciones.jsonl", encoding="utf-8")
_manejador.setFormatter(logging.Formatter("%(message)s"))
registro.addHandler(_manejador)
registro.setLevel(logging.INFO)
registro.propagate = False

# ---------------------------------------------------------------------------
# Esquemas de entrada y salida (generados a partir de las variables del modelo)
# ---------------------------------------------------------------------------
def _nombre_python(variable: str) -> str:
    return f"v_{variable}" if variable[0].isdigit() else variable


_campos = {}
for variable, tipo in PREP.p["tipos_entrada"].items():
    if variable == "MSSubClass":  # código de categoría: se acepta como número o texto
        tipo_py = Optional[int | str]
    else:
        tipo_py = Optional[str] if tipo == "texto" else Optional[float]
    descripcion = "Variable categórica" if tipo == "texto" else "Variable numérica"
    if variable in PREP.p["categorias_validas"]:
        descripcion += ". Valores: " + ", ".join(PREP.p["categorias_validas"][variable])
    _campos[_nombre_python(variable)] = (tipo_py, Field(default=None, alias=variable, description=descripcion))

Vivienda = create_model("Vivienda", __config__=ConfigDict(populate_by_name=True, extra="ignore"), **_campos)
_ejemplo = json.loads(EJEMPLO.read_text(encoding="utf-8")) if EJEMPLO.exists() else {}


class SolicitudPrediccion(BaseModel):
    viviendas: list[Vivienda] = Field(..., min_length=1, description="Lista de viviendas a valorar")
    model_config = ConfigDict(json_schema_extra={"example": {"viviendas": [_ejemplo]}})


class Prediccion(BaseModel):
    precio_estimado: float = Field(..., description="Precio de venta estimado (USD)")
    rango_inferior: float = Field(..., description="Precio estimado × exp(−RMSE log): rango típico del error")
    rango_superior: float = Field(..., description="Precio estimado × exp(+RMSE log)")
    advertencias: list[str] = Field(default_factory=list,
                                    description="Variables vacías imputadas o categorías no vistas")


class RespuestaPrediccion(BaseModel):
    modelo: str
    version: str
    predicciones: list[Prediccion]


# ---------------------------------------------------------------------------
# Lógica de predicción
# ---------------------------------------------------------------------------
def predecir(df: pd.DataFrame) -> tuple[np.ndarray, list[list[str]]]:
    if len(df) > MAX_VIVIENDAS:
        raise HTTPException(413, f"Máximo {MAX_VIVIENDAS} viviendas por solicitud.")
    t0 = time.perf_counter()
    try:
        X = PREP.transform(df)
        precios = np.expm1(MODELO.predict(X))
    except (ValueError, KeyError, TypeError) as error:
        raise HTTPException(422, f"No se pudo procesar la entrada: {error}") from error
    avisos = PREP.advertencias(df)
    registro.info(json.dumps({
        "fecha": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_viviendas": len(df),
        "precio_medio": round(float(precios.mean()), 2),
        "precio_min": round(float(precios.min()), 2),
        "precio_max": round(float(precios.max()), 2),
        "con_advertencias": sum(1 for a in avisos if a),
        "latencia_ms": round((time.perf_counter() - t0) * 1000, 1),
        "version_modelo": META["version"],
    }, ensure_ascii=False))
    return precios, avisos


def verificar_clave(x_api_key: Optional[str] = Header(default=None)) -> None:
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(401, "API key inválida o ausente (encabezado X-API-Key).")


# ---------------------------------------------------------------------------
# Aplicación
# ---------------------------------------------------------------------------
app = FastAPI(
    title="API de predicción del precio de viviendas - Ames, Iowa",
    description="Estima el precio de venta (USD) de viviendas residenciales a partir de sus características. "
                f"Modelo: {META['nombre']} (v{META['version']}).",
    version=META["version"],
)


@app.get("/")
def raiz():
    return {"mensaje": "API de predicción del precio de viviendas (Ames, Iowa)",
            "documentacion": "/docs", "salud": "/health", "modelo": "/modelo"}


@app.get("/health")
def salud():
    return {"estado": "ok", "modelo_cargado": MODELO is not None, "version_modelo": META["version"],
            "en_linea_desde": INICIO.isoformat(timespec="seconds")}


@app.get("/modelo")
def info_modelo():
    return META


@app.get("/variables")
def variables():
    p = PREP.p
    return {c: {"tipo": t, "valores": p["categorias_validas"].get(c)} for c, t in p["tipos_entrada"].items()}


@app.post("/predict", response_model=RespuestaPrediccion, dependencies=[Depends(verificar_clave)])
def predict(solicitud: SolicitudPrediccion):
    df = pd.DataFrame([v.model_dump(by_alias=True) for v in solicitud.viviendas])
    precios, avisos = predecir(df)
    factor = float(np.exp(RMSE_LOG))
    return {
        "modelo": META["nombre"], "version": META["version"],
        "predicciones": [{"precio_estimado": round(float(p), 2), "rango_inferior": round(float(p / factor), 2),
                          "rango_superior": round(float(p * factor), 2), "advertencias": a}
                         for p, a in zip(precios, avisos)],
    }


@app.post("/predict/csv", dependencies=[Depends(verificar_clave)])
async def predict_csv(archivo: UploadFile = File(..., description="CSV con el formato de test.csv")):
    try:
        df = pd.read_csv(io.BytesIO(await archivo.read()))
    except Exception as error:  # noqa: BLE001
        raise HTTPException(400, f"No se pudo leer el CSV: {error}") from error
    precios, _ = predecir(df)
    salida = pd.DataFrame({"Id": df["Id"] if "Id" in df else range(1, len(df) + 1),
                           "SalePrice": precios.round(2)})
    buffer = io.StringIO()
    salida.to_csv(buffer, index=False)
    buffer.seek(0)
    return StreamingResponse(iter([buffer.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": "attachment; filename=predicciones.csv"})
