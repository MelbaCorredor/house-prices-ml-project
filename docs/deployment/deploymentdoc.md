# Despliegue de modelos

Proyecto: **Predicción del precio de venta de viviendas residenciales en Ames, Iowa**.

Este documento describe cómo se pone en producción el modelo final y qué infraestructura necesita.
El modelo se ofrece de dos formas:

1. **Servicio web (API REST):** recibe las características de una o varias viviendas y responde con
   el precio estimado en tiempo real. Es la forma principal de despliegue y se empaqueta en un
   contenedor Docker.
2. **Predicción por lotes:** un script de línea de comandos que valora un archivo CSV completo,
   pensado para procesos programados.

## Infraestructura

- **Nombre del modelo:** `house-prices-ames`, versión **1.0.0**. Es un ensamble por promedio de SVR,
  Gradient Boosting y Lasso (scikit-learn), entrenado sobre `log(1 + SalePrice)`.
  - Error en datos no vistos (hold-out): RMSE log 0,106; MAPE 7,5 %; MAE ≈ 12.250 USD.
  - Archivo desplegado: `models/pipeline_produccion.joblib`, de unos 0,9 MB. Contiene el
    preprocesamiento, el modelo y sus metadatos.

- **Plataforma de despliegue:** contenedor **Docker** con una API **FastAPI** servida por
  **Uvicorn**. Como es una imagen estándar, se puede ejecutar en cualquier entorno que corra
  contenedores, sin cambiar el código:

  | Entorno | Uso recomendado | Cómo se despliega |
  | --- | --- | --- |
  | Equipo local o servidor propio | Desarrollo, pruebas y demostraciones | `docker run` o `uvicorn` directamente |
  | Máquina virtual en la nube (Azure VM, AWS EC2, Google Compute Engine) | Producción con control total del servidor | `docker run` detrás de un proxy inverso con HTTPS (Nginx, Caddy) |
  | Servicio administrado de contenedores (Google Cloud Run, Azure Container Apps, AWS App Runner, Render) | **Producción recomendada**: el proveedor gestiona HTTPS, escalado y reinicios | Subir la imagen a un registro de contenedores y crear el servicio apuntando al puerto 8000 |

  Para este proyecto se recomienda un **servicio administrado de contenedores**. El modelo es
  liviano, no guarda estado entre solicitudes y no necesita GPU, así que encaja bien en un servicio
  que escala según la demanda, incluso hasta cero instancias cuando no hay uso.

- **Requisitos técnicos:**

  | Recurso | Requisito | Base de la estimación |
  | --- | --- | --- |
  | CPU | 1 vCPU (mínimo); 2 vCPU para atender solicitudes en paralelo | El modelo usa un solo núcleo por predicción |
  | Memoria RAM | 512 MB mínimo; **1 GB recomendado** | Cada proceso de la API usa ≈ 185 MB y el contenedor arranca 2 procesos (*workers*) |
  | Disco | ≈ 1 GB | Imagen de unos 500-600 MB (estimado: Python *slim* + scikit-learn, SciPy, pandas y NumPy) más los registros |
  | GPU | No requiere | — |
  | Red | Puerto 8000 (HTTP) dentro del contenedor; 443 (HTTPS) hacia los usuarios | — |
  | Sistema operativo | Cualquiera con Docker (Linux, Windows o macOS). La imagen es Debian *slim* | — |
  | Software (sin Docker) | Python con la **misma versión menor** del entrenamiento y las librerías de `models/requirements_produccion.txt` | Un modelo guardado con joblib solo se garantiza compatible con la misma versión de scikit-learn |

  **Desempeño medido** (equipo de 2 núcleos):
  - Arranque del servicio: ≈ 1 s.
  - Una vivienda: ≈ 50 ms (mediana y percentil 95 por debajo de 55 ms).
  - Un lote de 1.459 viviendas: ≈ 0,3 s.

  **Librerías principales:**

  | Librería | Función | Versión |
  | --- | --- | --- |
  | scikit-learn | Modelo (SVR, Gradient Boosting, Lasso, RobustScaler) | Exacta del entrenamiento |
  | numpy, scipy, pandas, joblib | Cálculo, datos y carga del modelo | Exacta del entrenamiento |
  | fastapi, pydantic | API REST y validación de la entrada | Mínima indicada |
  | uvicorn | Servidor ASGI | Mínima indicada |
  | python-multipart | Carga de archivos CSV | Mínima indicada |

  Las versiones exactas se generan automáticamente en `models/requirements_produccion.txt` al
  construir el artefacto. No hace falta instalar XGBoost ni LightGBM, porque el modelo final no
  los usa.

- **Requisitos de seguridad:**
  - **Autenticación:** si se define la variable de entorno `API_KEY`, todas las predicciones exigen
    el encabezado `X-API-Key` y la API responde 401 si falta o es incorrecto. La clave se configura
    como secreto del servicio, nunca en el código ni en el repositorio.
  - **Cifrado en tránsito:** en producción, la API debe exponerse solo por HTTPS. Los servicios
    administrados lo incluyen; en una máquina virtual se usa un proxy inverso con certificado TLS.
  - **Validación de la entrada:** Pydantic valida el tipo de cada variable y rechaza con error 422
    los valores inválidos (por ejemplo, texto en un campo numérico) y las listas vacías.
  - **Límite de tamaño:** como máximo 5.000 viviendas por solicitud (`MAX_VIVIENDAS`), para evitar
    abusos.
  - **Mínimo privilegio:** el contenedor se ejecuta con un usuario sin permisos de administrador
    (`appuser`) y solo incluye el código de la API y el artefacto del modelo. No incluye datos de
    entrenamiento ni credenciales.
  - **Datos personales:** el modelo no usa ni guarda datos personales. El registro de predicciones
    solo almacena estadísticas agregadas (número de viviendas, precio medio, latencia), no las
    viviendas consultadas.
  - **Integridad del modelo:** el artefacto se carga con joblib (pickle), que puede ejecutar código.
    Por eso solo se deben cargar artefactos generados por el propio proyecto y guardados en una
    ubicación de confianza.

- **Diagrama de arquitectura:**

  ```
                       ┌──────────────────────── Entorno de producción (contenedor Docker) ─────────────────────┐
  Usuario / aplicación │                                                                                         │
  (web, Excel, script) │   ┌──────────────┐   ┌───────────────────────────────┐   ┌──────────────────────────┐  │
        │   HTTPS      │   │   Uvicorn    │   │        FastAPI (api.py)        │   │ pipeline_produccion.joblib│  │
        └──────────────┼──►│  (2 workers) ├──►│ 1. Valida la entrada (Pydantic)│◄──┤ - Preprocesador          │  │
          JSON / CSV   │   │  puerto 8000 │   │ 2. Preprocesador.transform     │   │ - Ensamble SVR+GB+Lasso  │  │
        ◄──────────────┼───┤              │◄──┤ 3. modelo.predict → exp(x)−1  │   │ - Metadatos y métricas   │  │
          precio (USD) │   └──────────────┘   │ 4. Registra la predicción      │   └──────────────────────────┘  │
                       │                      └───────────────┬───────────────┘                                  │
                       │                                      ▼                                                  │
                       │                           logs/predicciones.jsonl  ──► monitoreo                        │
                       └─────────────────────────────────────────────────────────────────────────────────────────┘

  Flujo de construcción (una vez por versión del modelo, en el entorno de desarrollo):
  data/raw ─► preprocessing ─► feature_extraction ─► training ─► deployment/main.py ─► pipeline_produccion.joblib
                                                                    (verifica y empaqueta)   + requirements_produccion.txt
                                                                                                  │
                                                                    docker build ─► imagen ─► registro ─► servicio
  ```

## Código de despliegue

- **Archivo principal:** `scripts/deployment/api.py`, la API REST que se pone en producción.
  Los demás archivos del despliegue son:

  | Archivo | Función |
  | --- | --- |
  | `scripts/deployment/main.py` | Construye el artefacto de producción. Ajusta el preprocesador con `train.csv`, **verifica** que produzca exactamente las mismas 202 características y las mismas predicciones que el flujo de entrenamiento (`data/features/` y `models/submission.csv`), y guarda `models/pipeline_produccion.joblib` y `models/requirements_produccion.txt` |
  | `scripts/deployment/preprocesador.py` | Clase `Preprocesador`: reproduce la limpieza, la imputación, las transformaciones y la extracción de características para viviendas nuevas, sin necesitar `train.csv` en producción |
  | `scripts/deployment/api.py` | Servicio FastAPI: carga el artefacto al iniciar y expone los *endpoints* |
  | `scripts/deployment/predict.py` | Predicción por lotes desde la línea de comandos (CSV de entrada → CSV de salida) |
  | `scripts/deployment/test_api.py` | 9 pruebas automáticas (pytest) de la API |
  | `scripts/deployment/ejemplo_vivienda.json` | Ejemplo de vivienda (Id 1461 de `test.csv`) para probar la API |
  | `scripts/deployment/Dockerfile` | Imagen de producción |
  | `.dockerignore` (raíz del repositorio) | Excluye datos, documentos y archivos innecesarios de la imagen |

  **Endpoints de la API:**

  | Método | Ruta | Descripción |
  | --- | --- | --- |
  | GET | `/` | Bienvenida y enlaces |
  | GET | `/health` | Estado del servicio, para verificaciones de salud y monitoreo |
  | GET | `/modelo` | Nombre, versión, métricas y versiones de librerías del modelo |
  | GET | `/variables` | Variables de entrada esperadas, su tipo y las categorías válidas |
  | POST | `/predict` | Predicción para una lista de viviendas en JSON |
  | POST | `/predict/csv` | Predicción por lotes subiendo un CSV con el formato de `test.csv` |
  | GET | `/docs` | Documentación interactiva (Swagger UI) para probar la API desde el navegador |

- **Rutas de acceso a los archivos:**

  ```
  house-prices-ml-project/
  ├── .dockerignore
  ├── data/raw/train.csv, test.csv           # solo para construir el artefacto (no van a producción)
  ├── data/features/*.csv                    # usados en la verificación del artefacto
  ├── models/
  │   ├── modelo_final.joblib                # salida del entrenamiento
  │   ├── submission.csv                     # usado en la verificación del artefacto
  │   ├── pipeline_produccion.joblib         # ARTEFACTO QUE SE DESPLIEGA
  │   └── requirements_produccion.txt        # versiones exactas para producción
  ├── scripts/deployment/                    # código de despliegue
  └── logs/predicciones.jsonl                # registro de predicciones (se crea al usar la API)
  ```

  Dentro del contenedor, la aplicación vive en `/app`, el modelo en
  `/app/models/pipeline_produccion.joblib` y los registros en `/app/logs/`.

- **Variables de entorno:**

  | Variable | Valor por defecto | Descripción |
  | --- | --- | --- |
  | `MODELO_PATH` | `models/pipeline_produccion.joblib` (en Docker: `/app/models/pipeline_produccion.joblib`) | Ruta del artefacto del modelo |
  | `API_KEY` | Sin definir (API abierta) | Clave exigida en el encabezado `X-API-Key`. **Obligatoria en producción** |
  | `LOG_DIR` | `logs/` (en Docker: `/app/logs`) | Carpeta del registro de predicciones |
  | `MAX_VIVIENDAS` | `5000` | Máximo de viviendas por solicitud |
  | `PORT` | `8000` | Puerto del servicio dentro del contenedor (lo fijan algunos servicios en la nube) |

## Documentación del despliegue

- **Instrucciones de instalación:**

  *Paso 1. Generar el artefacto de producción* (en el entorno de desarrollo, desde la raíz del repo):
  ```
  python scripts/data_acquisition/main.py
  python scripts/preprocessing/main.py
  python scripts/feature_extraction/main.py
  python scripts/training/main.py
  python scripts/deployment/main.py
  ```
  El último comando debe terminar con tres mensajes `[OK]`, que confirman que el preprocesador de
  producción y el de entrenamiento dan resultados idénticos. Si aparece `[ERROR]`, el artefacto no
  se genera.

  *Paso 2a. Ejecutar con Docker (recomendado):*
  ```
  docker build -f scripts/deployment/Dockerfile --build-arg PYTHON_VERSION=3.11 -t house-prices-api:1.0.0 .
  docker run -d -p 8000:8000 --name house-prices-api -e API_KEY=una_clave_segura house-prices-api:1.0.0
  ```
  En `PYTHON_VERSION` va la versión menor de Python del entrenamiento, que aparece en la segunda
  línea de `models/requirements_produccion.txt` (por ejemplo `3.11` o `3.12`).

  *Paso 2b. Ejecutar sin Docker* (por ejemplo, en Anaconda):
  ```
  pip install -r models/requirements_produccion.txt
  uvicorn api:app --app-dir scripts/deployment --host 0.0.0.0 --port 8000
  ```

  *Paso 3. Verificar:* abrir `http://localhost:8000/health` (debe responder `"estado": "ok"`) y
  `http://localhost:8000/docs`. Opcionalmente, correr las pruebas:
  ```
  pip install pytest httpx
  pytest scripts/deployment/test_api.py -v
  ```

  *Paso 4 (nube, servicio administrado de contenedores):*
  1. Subir la imagen a un registro de contenedores (Docker Hub, Azure Container Registry, Google
     Artifact Registry o Amazon ECR) con `docker tag` y `docker push`.
  2. Crear el servicio a partir de esa imagen, con puerto 8000, 1 vCPU y 1 GB de RAM.
  3. Definir `API_KEY` como secreto del servicio.
  4. Configurar `/health` como ruta de verificación de salud.

- **Instrucciones de configuración:**
  - Definir `API_KEY` con una clave larga y aleatoria. Una forma de generarla:
    `python -c "import secrets; print(secrets.token_urlsafe(32))"`.
  - Ajustar `MAX_VIVIENDAS` según el uso esperado.
  - Montar `LOG_DIR` en un volumen persistente para no perder el registro al reiniciar el
    contenedor (`docker run -v $(pwd)/logs:/app/logs ...`).
  - El número de procesos (`--workers 2` en el Dockerfile) puede subirse si la máquina tiene más
    núcleos, a razón de unos 185 MB de RAM por proceso.
  - No se necesitan bases de datos ni otros servicios externos.

- **Instrucciones de uso:**

  *Predicción de una o varias viviendas (JSON):*
  ```
  curl -X POST http://localhost:8000/predict \
       -H "Content-Type: application/json" -H "X-API-Key: una_clave_segura" \
       -d @solicitud.json
  ```
  donde `solicitud.json` tiene la forma
  `{"viviendas": [ { "MSSubClass": 20, "MSZoning": "RH", "LotArea": 11622, ... } ]}`, con las mismas
  variables y códigos de `test.csv` (ver `docs/data/data_dictionary.md` o `GET /variables`). Respuesta:
  ```json
  {"modelo": "Ensamble (SVR + Gradient Boosting + Lasso)", "version": "1.0.0",
   "predicciones": [{"precio_estimado": 120739.6, "rango_inferior": 108594.81,
                     "rango_superior": 134242.61, "advertencias": []}]}
  ```
  - `rango_inferior` y `rango_superior` corresponden al precio estimado dividido y multiplicado por
    exp(RMSE log) ≈ 1,11. Es decir, un margen de ±11 %, que indica el tamaño típico del error del
    modelo.
  - No es obligatorio enviar las 79 variables. Las que falten se imputan con los valores del
    entrenamiento y se informan en `advertencias`, al igual que las categorías que el modelo no
    conoce. Cuantas más variables vacías, menos confiable es la estimación.
  - En las variables de sótano, garaje, chimenea, piscina, cerca, callejón y enchape, dejar el valor
    vacío significa que la vivienda **no tiene** ese elemento, igual que `NA` en los datos originales.

  *Predicción por lotes (CSV):*
  - Por la API: `curl -X POST http://localhost:8000/predict/csv -H "X-API-Key: ..." -F "archivo=@viviendas.csv" -o predicciones.csv`.
  - Sin servidor: `python scripts/deployment/predict.py viviendas.csv predicciones.csv`.

  *Desde Python:*
  ```python
  import requests
  r = requests.post("http://localhost:8000/predict", headers={"X-API-Key": "una_clave_segura"},
                    json={"viviendas": [{"OverallQual": 7, "GrLivArea": 1800, "YearBuilt": 2005,
                                         "Neighborhood": "CollgCr", "YrSold": 2008}]})
  print(r.json()["predicciones"][0]["precio_estimado"])
  ```

  *Códigos de respuesta:* 200 (correcto), 401 (API key inválida), 413 (demasiadas viviendas),
  422 (entrada inválida) y 400 (CSV ilegible).

- **Instrucciones de mantenimiento:**
  - **Monitoreo del servicio:** revisar `/health` (los servicios en la nube lo hacen
    automáticamente y reinician el contenedor si falla) y los registros de Uvicorn.
  - **Monitoreo del modelo:** `logs/predicciones.jsonl` guarda, por solicitud, la fecha, el número
    de viviendas, los precios medio, mínimo y máximo, cuántas tuvieron advertencias, la latencia y la
    versión del modelo. Conviene revisar periódicamente:
    - si el precio medio estimado cambia mucho;
    - si aumentan las advertencias (datos incompletos o categorías nuevas);
    - si sube la latencia.
  - **Reentrenamiento:** cuando haya ventas nuevas con precio real, medir el error del modelo sobre
    ellas. Si el RMSE log supera 0,14 (la meta del charter) o el MAPE supera el 10 %, reentrenar.
    El modelo solo conoce el mercado de Ames entre 2006 y 2010, así que para otros mercados o
    periodos el reentrenamiento es obligatorio.
  - **Publicar una nueva versión:**
    1. Agregar los datos nuevos y repetir el Paso 1.
    2. Subir `VERSION_MODELO` en `scripts/deployment/main.py` (por ejemplo, a `1.1.0`).
    3. Construir una imagen con la nueva etiqueta (`house-prices-api:1.1.0`).
    4. Desplegarla y conservar la anterior para poder volver atrás (*rollback*) si algo falla.
  - **Actualización de librerías:** no actualizar scikit-learn, NumPy o SciPy en producción sin
    reentrenar y regenerar el artefacto. Si las versiones no coinciden con las del entrenamiento, la
    API escribe una advertencia al iniciar.
  - **Respaldo:** guardar cada `pipeline_produccion.joblib` publicado, con su
    `requirements_produccion.txt`, en un almacenamiento versionado. El archivo pesa menos de 1 MB.
  - **Limitaciones conocidas:**
    - es una herramienta de apoyo y no reemplaza un avalúo oficial;
    - es menos preciso en viviendas muy baratas, antiguas o vendidas en condiciones anormales;
    - en viviendas mucho más grandes que las del entrenamiento (más de 4.000 pies²) la predicción es
      poco confiable.
