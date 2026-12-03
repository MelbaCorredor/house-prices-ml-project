# Reporte de Datos

Este documento contiene los resultados del análisis exploratorio de datos.

## Resumen general de los datos

[El análisis exploratorio se hizo sobre los datos originales de entrenamiento (`data/raw/train.csv`),
antes de cualquier limpieza. Lo genera `scripts/eda/main.py`]

### Número de observaciones y variables

| Elemento | Valor |
| --- | --- |
| Observaciones | 1.460 viviendas vendidas en Ames, Iowa, entre 2006 y 2010 (una fila por venta) |
| Columnas | 81 en total |
| Identificador | 1 (`Id`) |
| Variable objetivo | 1 (`SalePrice`, precio de venta en dólares) |
| Variables explicativas | 79 |
| Filas duplicadas | 0 |

El conjunto de prueba (`test.csv`) tiene 1.459 viviendas adicionales con las mismas 79 variables, pero
sin precio.

### Tipo de variables

| Tipo en pandas | Número | Ejemplos |
| --- | --- | --- |
| Texto | 43 | `MSZoning`, `Neighborhood`, `ExterQual`, `SaleCondition` |
| Entero (`int64`) | 35 | `Id`, `LotArea`, `OverallQual`, `YearBuilt`, `SalePrice` |
| Decimal (`float64`) | 3 | `LotFrontage`, `MasVnrArea`, `GarageYrBlt` 

## Resumen de calidad de los datos

En general, los datos son de **buena calidad**. Vienen de registros oficiales de avalúo de la ciudad
de Ames y tienen estructura consistente, pocos errores y faltantes que en su mayoría tienen una
explicación.

| Dimensión | Hallazgo | Acción |
| --- | --- | --- |
| **Completitud** | 7.829 celdas vacías (6,6 % de la tabla) en 19 variables. La mayoría son `NA` que significan "no tiene" (piscina, callejón, cerca, garaje, sótano, chimenea). Los faltantes reales son pocos: `LotFrontage` (17,7 %), `MasVnrArea` (8) y `Electrical` (1). En `test.csv`, 15 variables más tienen entre 1 y 4 faltantes | `NA` = "no tiene" pasa a la categoría "Ninguno" o a 0. Los faltantes reales se imputan con la mediana del barrio, la mediana o la moda de train |
| **Unicidad** | 0 filas duplicadas. `Id` es único y no se repite entre train y test | Ninguna |
| **Validez** | Los valores están dentro de rangos lógicos (áreas ≥ 0, años entre 1872 y 2010, escalas de 1 a 10). Hay un error en test: un garaje construido en el año 2207 (Id 2593) | Se corrige con el año de remodelación |
| **Consistencia** | Algunos códigos no coinciden con la documentación (`C (all)`, `NAmes`, `Twnhs`, `Wd Shng`, `CmentBd`, `Brk Cmn`), y dos columnas cambian de nombre (`BedroomAbvGr` y `KitchenAbvGr`). En `MasVnrType`, el texto `None` se lee como nulo | Se documenta en el diccionario de datos y se tiene en cuenta en el preprocesamiento |
| **Atípicos** | 2 viviendas con más de 4.000 pies² vendidas por menos de 300.000 USD se salen de la tendencia. El autor del dataset recomienda excluirlas | Se eliminan de train |
| **Distribución** | `SalePrice` y 20 variables numéricas están muy sesgadas a la derecha. 13 variables tienen más del 50 % de ceros | Se aplica `log(1 + x)` y se crean indicadores de presencia |
| **Variabilidad** | 11 variables categóricas tienen una categoría con ≥ 90 % de las filas. `Utilities` es prácticamente constante (99,9 %) | Se elimina `Utilities`. Las demás se conservan |
| **Redundancia** | Hay pares de variables muy correlacionados, por ejemplo `GarageCars` y `GarageArea` (0,88), `GrLivArea` y `TotRmsAbvGrd` (0,83) o `YearBuilt` y `GarageYrBlt` (0,83) | Se usan modelos regularizados o de árboles |

**Conclusión:** ningún problema de calidad impide el uso de los datos. Tras el preprocesamiento
quedan 0 valores faltantes, sin errores conocidos y con train y test alineados en las mismas
267 variables predictoras.

## Variable objetivo: SalePrice

**Definición:** precio final de venta de la vivienda, en dólares estadounidenses (USD). Es la variable
que el modelo debe predecir, y por eso el problema es de **regresión**. Solo está disponible en
`train.csv`; en `test.csv` se debe estimar.

| Característica | Valor |
| --- | --- |
| Tipo de dato | Numérica continua (entero) |
| Unidad | Dólares estadounidenses (USD) |
| Observaciones | 1.460 (sin valores faltantes ni precios ≤ 0) |
| Fuente | Registros de ventas del Ames City Assessor's Office, 2006-2010 (vía Kaggle) |

## Variables individuales

Se analizaron por separado las 79 variables explicativas. Por su número, los resultados se resumen por
grupos temáticos. Para cada grupo se describe la distribución de las variables y su relación con el
precio (`SalePrice`, mediana general de 163.000 USD).

### Conclusiones del análisis individual

| Hallazgo | Variables | Implicación |
| --- | --- | --- |
| Fuerte relación con el precio | `OverallQual`, `GrLivArea`, `GarageCars`, `TotalBsmtSF`, `Neighborhood`, calidades de componentes | Predictores principales del modelo |
| Escalas con precio ordenado | `ExterQual`, `KitchenQual`, `BsmtQual`, `HeatingQC`, `GarageFinish` | Codificación ordinal |
| Distribuciones sesgadas | `LotArea`, `GrLivArea`, áreas de porches, `MasVnrArea` | Transformación `log(1 + x)` |
| Mayoría de ceros | Piscina, porches, segundo piso, `MiscVal` | Indicadores de presencia (`HasPool`, `Has2ndFloor`...) |
| Casi constantes | `Utilities`, `Street`, `Condition2`, `RoofMatl`, `Heating` | Poco aporte. `Utilities` se elimina |
| Redundantes | `GarageCars`/`GarageArea`, `TotalBsmtSF`/`1stFlrSF`, `YearBuilt`/`GarageYrBlt` | Modelos regularizados o de árboles |
| Poca relación con el precio | `OverallCond`, `MoSold`, `YrSold`, `BedroomAbvGr` | Se conservan, pero con bajo peso esperado |

## Ranking de variables

En esta sección se presenta un ranking de las variables más importantes para predecir la variable objetivo. Se utilizan técnicas como la correlación, el análisis de componentes principales (PCA) o la importancia de las variables en un modelo de aprendizaje automático.

## Relación entre variables explicativas y variable objetivo

Para medir la relación con el precio se usó la correlación de Pearson en las variables numéricas y la
comparación del precio mediano entre categorías en las categóricas. El análisis se hizo sobre
`train.csv` (1.460 viviendas).

### Variables numéricas

| Variable | Descripción | Correlación con `SalePrice` |
| --- | --- | --- |
| `OverallQual` | Calidad general (1-10) | 0,79 |
| `GrLivArea` | Área habitable | 0,71 |
| `GarageCars` | Capacidad del garaje (carros) | 0,64 |
| `GarageArea` | Área del garaje | 0,62 |
| `TotalBsmtSF` | Área del sótano | 0,61 |
| `1stFlrSF` | Área del primer piso | 0,61 |
| `FullBath` | Baños completos | 0,56 |
| `TotRmsAbvGrd` | Total de cuartos | 0,53 |
| `YearBuilt` | Año de construcción | 0,52 |
| `YearRemodAdd` | Año de remodelación | 0,51 |

- **Calidad, tamaño y antigüedad** son los factores con relación más fuerte. Todas las correlaciones
  altas son positivas: casas de mejor calidad, más grandes y más nuevas cuestan más.
- La relación con la calidad no es lineal sino creciente y acelerada. El precio mediano pasa de 133k en
  calidad 5 a 270k en calidad 8 y a 432k en calidad 10.
- En las variables de tamaño, la dispersión del precio aumenta con el área (heterocedasticidad). Esto
  se corrige en buena parte al modelar el logaritmo del precio.
- Varias variables tienen relación **débil o nula**: `OverallCond` (−0,08), `MoSold` (0,05),
  `PoolArea` (0,09), `BedroomAbvGr` (0,17) y `LotArea` (0,26; sube a 0,40 en escala logarítmica).
  Solo `KitchenAbvGr` (−0,14) y `EnclosedPorch` (−0,13) muestran una relación negativa, y es débil.

### Variables categóricas

| Variable | Categoría de menor precio (mediana) | Categoría de mayor precio (mediana) |
| --- | --- | --- |
| `Neighborhood` | MeadowV (88k) | NridgHt (315k) |
| `ExterQual` | Regular (82k) | Excelente (365k) |
| `KitchenQual` | Regular (115k) | Excelente (317k) |
| `BsmtQual` | Sin sótano (102k) | Excelente (318k) |
| `MSZoning` | Comercial (75k) | Floating Village (206k) |
| `GarageType` | Car port (108k) | Integrado (228k) |
| `SaleCondition` | Anormal (130k) | Parcial / casa nueva (245k) |
| `CentralAir` | No (98k) | Sí (168k) |

- La **ubicación** tiene un efecto fuerte: el precio mediano del barrio más caro es más de 3,5 veces
  el del más barato.
- Las **escalas de calidad** (exterior, cocina, sótano, calefacción) muestran precios ordenados de
  menor a mayor calidad. Esto justifica codificarlas como variables ordinales.
- Las variables con una categoría dominante (`Street`, `Utilities`, `Condition2`, `RoofMatl`,
  `Heating`) diferencian poco los precios.

### Consideraciones

- **Multicolinealidad:** varias variables explicativas relacionadas con el precio también lo están entre
  sí, por ejemplo `GarageCars` y `GarageArea` (0,88), `GrLivArea` y `TotRmsAbvGrd` (0,83) o
  `TotalBsmtSF` y `1stFlrSF` (0,82). Aportan información parecida, por eso conviene usar modelos
  regularizados (Ridge, Lasso) o basados en árboles.
- **Atípicos:** 2 viviendas con más de 4.000 pies² y precio bajo contradicen la relación área-precio y se
  eliminan del entrenamiento.
- **Correlación no es causalidad:** estas relaciones describen asociaciones en los datos. El aporte real
  de cada variable se evaluará en la etapa de modelamiento, con la importancia de variables del modelo.

**En síntesis**, el precio de una vivienda en Ames depende sobre todo de su **calidad**, su **tamaño**
y su **ubicación**, y en menor medida de su antigüedad y de la presencia de garaje, sótano y
chimenea.