# Definición de los datos

## Origen de los datos

- [https://www.kaggle.com/c/house-prices-advanced-regression-techniques/rules] 

## Especificación de los scripts para la carga de datos

- [scripts\data_acquisition\main.py ] 

## Referencias a rutas o bases de datos origen y destino

- [data\raw\test.csv] 
- [data\raw\train.csv] 

### Rutas de origen de datos

- [[data\raw\test.csv] data\raw\train.csv] Especificar la ubicación de los archivos de origen de los datos.
- [ ] Especificar la estructura de los archivos de origen de los datos.

data/
└── raw/
    ├── train.csv               # datos de entrenamiento (con precio)
    ├── test.csv                # datos de prueba (sin precio)
    ├── data_description.txt    # descripción oficial de las variables
    └── sample_submission.csv   # formato de envío de predicciones a Kaggle

    | Archivo | Tamaño | Filas | Columnas | Contenido |
| --- | --- | --- | --- | --- |
| `train.csv` | ≈ 450 KB | 1.460 | 81 | `Id`, 79 variables explicativas y la variable objetivo `SalePrice` (precio de venta en dólares). Ids del 1 al 1.460 |
| `test.csv` | ≈ 441 KB | 1.459 | 80 | `Id` y las mismas 79 variables explicativas, sin `SalePrice`. Ids del 1.461 al 2.919 |
| `data_description.txt` | ≈ 13 KB | — | — | Texto plano (no tabular). Por cada variable trae una línea `Nombre: descripción` y, si es categórica, la lista de códigos con su significado, uno por línea |
| `sample_submission.csv` | ≈ 31 KB | 1.459 | 2 | `Id` y `SalePrice`. Muestra el formato en que se envían las predicciones de `test.csv` a Kaggle |


- [ ] Describir los procedimientos de transformación y limpieza de los datos.
El preprocesamiento se implementa en `scripts/preprocessing/main.py`. Lee `data/raw/train.csv` y
`data/raw/test.csv`, y genera en `data/processed/` los archivos `train_procesado.csv`,
`test_procesado.csv` y `reporte_preprocesamiento.txt`, con el detalle de cada paso.

### 1. Limpieza de datos

| Paso | Procedimiento | Justificación | Resultado |
| --- | --- | --- | --- |
| Duplicados | Se buscan filas repetidas sin tener en cuenta `Id` | Una venta repetida sesgaría el modelo | 0 duplicados |
| Corrección de tipos | `MSSubClass` se convierte a texto | Es un código de tipo de vivienda: el número 60 no es "el triple" de 20 | Se trata como categórica |
| Valores imposibles | Si `GarageYrBlt` es posterior al año de venta, se reemplaza por `YearRemodAdd` | Error de digitación | 1 caso en test (Id 2593, año 2207) |
| Atípicos | Se eliminan de train las viviendas con `GrLivArea` > 4.000 pies² y `SalePrice` < 300.000 USD | Rompen la relación área-precio. El autor del dataset (De Cock, 2011) recomienda excluirlas | 2 filas eliminadas (Id 524 y 1299) |
| Variables casi constantes | Se eliminan las variables donde un mismo valor ocupa ≥ 99,9 % de las filas | No aportan información | Se elimina `Utilities` |

Los atípicos solo se eliminan de train. En test no se borra ninguna fila, porque hay que predecir el
precio de todas las viviendas.

### 2. Manejo de valores faltantes

| Tipo de faltante | Variables | Procedimiento |
| --- | --- | --- |
| `NA` = "no tiene" (categóricas) | `Alley`, `BsmtQual`, `BsmtCond`, `BsmtExposure`, `BsmtFinType1`, `BsmtFinType2`, `FireplaceQu`, `GarageType`, `GarageFinish`, `GarageQual`, `GarageCond`, `PoolQC`, `Fence`, `MiscFeature`, `MasVnrType` | Se reemplaza por la categoría `"Ninguno"` |
| `NA` = "no tiene" (numéricas) | `BsmtFinSF1`, `BsmtFinSF2`, `BsmtUnfSF`, `TotalBsmtSF`, `BsmtFullBath`, `BsmtHalfBath`, `GarageCars`, `GarageArea`, `MasVnrArea` | Se reemplaza por 0: sin sótano, garaje o enchape, el área y los conteos valen 0 |
| Año del garaje sin garaje | `GarageYrBlt` | Se reemplaza por `YearBuilt`, el año de construcción de la casa |
| Faltante real | `LotFrontage` (17,7 % en train) | Mediana de `LotFrontage` del mismo barrio (`Neighborhood`) calculada en train. Si el barrio no tiene datos, se usa la mediana general |
| Faltante real (resto) | `MSZoning`, `Exterior1st`, `Exterior2nd`, `Electrical`, `KitchenQual`, `Functional`, `SaleType` | Moda de train. La mayoría de estas variables solo tienen faltantes en test |

`MasVnrType` merece una aclaración: en los datos, el texto `None` significa "sin enchape", pero pandas
lo lee como valor nulo. Por eso se trata como "no tiene".

**Resultado:** se pasa de 7.822 celdas faltantes en train y 7.876 en test a 0 en ambos.

### 3. Transformación de datos

| Paso | Procedimiento | Justificación |
| --- | --- | --- |
| Variable objetivo | `SalePrice` → `SalePrice_log = log(1 + SalePrice)` | La asimetría baja de 1,88 a 0,12. Además, la métrica de Kaggle es el RMSE sobre el logaritmo del precio. Las predicciones se devuelven a dólares con `exp(x) − 1` |
| Codificación ordinal | 19 variables con orden natural se convierten a números, de 0 (no tiene / peor) en adelante. Ejemplos: calidades `Po=1, Fa=2, TA=3, Gd=4, Ex=5`; `BsmtFinType1` `Unf=1 … GLQ=6`; `Functional` `Sal=0 … Typ=7`; `CentralAir` `N=0, Y=1` | El EDA mostró que el precio crece de forma ordenada con la calidad. Así se conserva el orden sin crear columnas extra |
| Ingeniería de características | Se crean 12 variables. `TotalSF`: sótano + 1.er piso + 2.º piso. `TotalBaths`: baños completos + 0,5 × medios baños, incluyendo sótano. `TotalPorchSF`: suma de porches y terraza. `HouseAge`: años desde la construcción hasta la venta. `YearsSinceRemod`: años desde la remodelación hasta la venta. Indicadores 0/1: `IsRemodeled`, `IsNew`, `HasGarage`, `HasBsmt`, `Has2ndFloor`, `HasPool`, `HasFireplace` | Resumen información repartida en varias columnas. Los indicadores capturan la presencia de elementos que la mayoría de casas no tiene (variables con más del 50 % de ceros) |
| Variables temporales | `MoSold` y `YrSold` pasan a categóricas | El efecto del mes (estacionalidad) y del año (crisis de 2008) no es lineal |
| Reducción de sesgo | Se aplica `log(1 + x)` a las variables numéricas continuas con \|asimetría\| > 0,75 en train | 21 variables sesgadas a la derecha, por ejemplo `LotArea`, `GrLivArea`, `MasVnrArea`, `TotalSF` y las áreas de porches |
| One-hot encoding | Las 26 variables categóricas nominales se convierten en columnas binarias 0/1. Las columnas se definen con train; en test, las que faltan se llenan con 0 y las categorías que no existen en train se descartan | Los modelos solo reciben números, y estas variables (barrio, zonificación, tipo de venta, etc.) no tienen orden |

El escalamiento de las variables (por ejemplo `StandardScaler` o `RobustScaler`) **no** se hace en
esta etapa. Se aplica dentro del pipeline de cada modelo en la etapa de modelamiento, para que en la
validación cruzada se ajuste solo con los datos de entrenamiento de cada partición.

### 4. Resultado del preprocesamiento

| Conjunto | Antes | Después |
| --- | --- | --- |
| Train | 1.460 filas × 81 columnas, 7.822 faltantes | 1.458 filas × 269 columnas (`Id`, 267 predictoras y `SalePrice_log`), 0 faltantes |
| Test | 1.459 filas × 80 columnas, 7.876 faltantes | 1.459 filas × 268 columnas (`Id` y 267 predictoras), 0 faltantes |

Al final, el script verifica que no queden faltantes y que train y test tengan exactamente las mismas
columnas predictoras. Si alguna verificación falla, se detiene con un error.

### Base de datos de destino

- [data\processed\test_procesado.csv / data\processed\train_procesado.csv] Especificar la base de datos de destino para los datos.
- [ ] Especificar la estructura de la base de datos de destino.
- [ ] Describir los procedimientos de carga y transformación de los datos en la base de datos de destino.
