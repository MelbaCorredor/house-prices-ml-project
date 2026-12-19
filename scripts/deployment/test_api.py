"""
Pruebas automáticas de la API de despliegue.

Uso (desde la raíz del repositorio, con el artefacto ya construido):
  pytest scripts/deployment/test_api.py -v
"""

import json
import sys
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent))
from api import app  # noqa: E402

RAIZ_REPO = Path(__file__).resolve().parents[2]
cliente = TestClient(app)
EJEMPLO = json.loads((Path(__file__).resolve().parent / "ejemplo_vivienda.json").read_text(encoding="utf-8"))


def test_health():
    r = cliente.get("/health")
    assert r.status_code == 200
    assert r.json()["estado"] == "ok"


def test_modelo():
    r = cliente.get("/modelo")
    assert r.status_code == 200
    assert "nombre" in r.json() and "version" in r.json()


def test_prediccion_una_vivienda():
    r = cliente.post("/predict", json={"viviendas": [EJEMPLO]})
    assert r.status_code == 200
    p = r.json()["predicciones"][0]
    assert 30_000 < p["precio_estimado"] < 800_000
    assert p["rango_inferior"] < p["precio_estimado"] < p["rango_superior"]


def test_coincide_con_flujo_por_lotes():
    """La API debe dar el mismo precio que models/submission.csv para la vivienda 1461."""
    sub = pd.read_csv(RAIZ_REPO / "models" / "submission.csv").set_index("Id")
    r = cliente.post("/predict", json={"viviendas": [EJEMPLO]})
    assert abs(r.json()["predicciones"][0]["precio_estimado"] - sub.loc[1461, "SalePrice"]) < 1


def test_vivienda_incompleta_se_imputa_y_avisa():
    parcial = {"OverallQual": 7, "GrLivArea": 1800, "YearBuilt": 2005, "Neighborhood": "CollgCr", "YrSold": 2008}
    r = cliente.post("/predict", json={"viviendas": [parcial]})
    assert r.status_code == 200
    p = r.json()["predicciones"][0]
    assert p["precio_estimado"] > 0
    assert any("se imputó" in a for a in p["advertencias"])


def test_categoria_desconocida_avisa():
    raro = dict(EJEMPLO, Neighborhood="BarrioInventado")
    r = cliente.post("/predict", json={"viviendas": [raro]})
    assert r.status_code == 200
    assert any("no vista" in a for a in r.json()["predicciones"][0]["advertencias"])


def test_tipo_invalido_rechazado():
    malo = dict(EJEMPLO, GrLivArea="muy grande")
    assert cliente.post("/predict", json={"viviendas": [malo]}).status_code == 422


def test_lista_vacia_rechazada():
    assert cliente.post("/predict", json={"viviendas": []}).status_code == 422


def test_prediccion_csv():
    csv = (RAIZ_REPO / "data" / "raw" / "test.csv").read_bytes()
    r = cliente.post("/predict/csv", files={"archivo": ("test.csv", csv, "text/csv")})
    assert r.status_code == 200
    lineas = r.text.strip().splitlines()
    assert lineas[0] == "Id,SalePrice" and len(lineas) == 1460
