# Imagen de producción de la API de predicción del precio de viviendas.
# Construir desde la RAÍZ del repositorio (después de scripts/deployment/main.py):
#   docker build -f scripts/deployment/Dockerfile -t house-prices-api:1.0.0 .
# Ejecutar:
#   docker run -d -p 8000:8000 --name house-prices-api -e API_KEY=una_clave_segura house-prices-api:1.0.0

# Use la misma versión menor de Python con la que se entrenó el modelo
# (ver la segunda línea de models/requirements_produccion.txt).
ARG PYTHON_VERSION=3.11
FROM python:${PYTHON_VERSION}-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODELO_PATH=/app/models/pipeline_produccion.joblib \
    LOG_DIR=/app/logs \
    PORT=8000

WORKDIR /app

# 1. Dependencias (capa en caché mientras no cambien las versiones)
COPY models/requirements_produccion.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# 2. Código de la API y artefacto del modelo
COPY scripts/deployment/api.py scripts/deployment/preprocesador.py scripts/deployment/ejemplo_vivienda.json scripts/deployment/
COPY models/pipeline_produccion.joblib models/

# 3. Usuario sin privilegios
RUN useradd --create-home appuser && mkdir -p /app/logs && chown -R appuser /app
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request,os; urllib.request.urlopen(f'http://localhost:{os.environ[\"PORT\"]}/health')"

CMD ["sh", "-c", "uvicorn api:app --app-dir scripts/deployment --host 0.0.0.0 --port ${PORT} --workers 2"]
