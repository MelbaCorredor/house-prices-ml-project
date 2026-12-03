
Proyecto: **Predicción del precio de venta de viviendas residenciales en Ames, Iowa**. Datos: `train.csv` de la competencia de Kaggle *House Prices – Advanced Regression Techniques*, sin preprocesar. Este informe lo genera `scripts/eda/main.py`.

## 1. Descripción general

- **Filas:** 1.460 viviendas vendidas entre 2006 y 2010.
- **Columnas:** 81: `Id`, `SalePrice` (objetivo) y 79 variables explicativas.
- **Tipos según pandas:** 37 numéricas (incluye `SalePrice`) y 43 de texto. Además, `MSSubClass`, `OverallQual`, `OverallCond`, `MoSold`, `YrSold` son numéricas pero representan categorías u ordinales.
- **Filas duplicadas:** 0.
- **Celdas faltantes:** 7.829 en 19 variables.

## 2. Variable objetivo: SalePrice

| index | SalePrice (USD) |
| --- | --- |
| count | 1460.0 |
| mean | 180921.2 |
| std | 79442.5 |
| min | 34900.0 |
| 25% | 129975.0 |
| 50% | 163000.0 |
| 75% | 214000.0 |
| max | 755000.0 |
| asimetría | 1.88 |
| curtosis | 6.54 |

![Variable objetivo](figuras/01_variable_objetivo.png)

- El precio va de 35k a 755k dólares. La media (181k) es mayor que la mediana (163k): la distribución tiene una cola larga a la derecha (asimetría 1.88, curtosis 6.54).
- Con `log(1 + SalePrice)` la asimetría baja a 0.12 y la distribución queda casi simétrica. Por eso el modelo se entrena sobre el logaritmo del precio, lo que además coincide con la métrica de Kaggle (RMSE sobre el logaritmo).

## 3. Estadísticas descriptivas

Variables numéricas más relacionadas con el precio (la tabla completa está en `estadisticas_numericas.csv`):

| index | count | mean | std | min | 50% | max | asimetria | pct_ceros |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SalePrice | 1460.0 | 180921.2 | 79442.5 | 34900.0 | 163000.0 | 755000.0 | 1.9 | 0.0 |
| OverallQual | 1460.0 | 6.1 | 1.4 | 1.0 | 6.0 | 10.0 | 0.2 | 0.0 |
| GrLivArea | 1460.0 | 1515.5 | 525.5 | 334.0 | 1464.0 | 5642.0 | 1.4 | 0.0 |
| GarageCars | 1460.0 | 1.8 | 0.8 | 0.0 | 2.0 | 4.0 | -0.3 | 5.6 |
| GarageArea | 1460.0 | 473.0 | 213.8 | 0.0 | 480.0 | 1418.0 | 0.2 | 5.6 |
| TotalBsmtSF | 1460.0 | 1057.4 | 438.7 | 0.0 | 991.5 | 6110.0 | 1.5 | 2.5 |
| 1stFlrSF | 1460.0 | 1162.6 | 386.6 | 334.0 | 1087.0 | 4692.0 | 1.4 | 0.0 |
| FullBath | 1460.0 | 1.6 | 0.6 | 0.0 | 2.0 | 3.0 | 0.0 | 0.6 |
| TotRmsAbvGrd | 1460.0 | 6.5 | 1.6 | 2.0 | 6.0 | 14.0 | 0.7 | 0.0 |
| YearBuilt | 1460.0 | 1971.3 | 30.2 | 1872.0 | 1973.0 | 2010.0 | -0.6 | 0.0 |

Variables categóricas con una categoría dominante (≥ 90 % de las viviendas). Aportan poca información y en el modelo pueden generar columnas casi vacías (tabla completa en `estadisticas_categoricas.csv`):

| index | n_categorias | moda | pct_moda |
| --- | --- | --- | --- |
| Utilities | 2 | AllPub | 99.9 |
| Street | 2 | Pave | 99.6 |
| Condition2 | 8 | Norm | 99.0 |
| RoofMatl | 8 | CompShg | 98.2 |
| Heating | 6 | GasA | 97.8 |
| LandSlope | 3 | Gtl | 94.7 |
| CentralAir | 2 | Y | 93.5 |
| Functional | 7 | Typ | 93.2 |
| PavedDrive | 3 | Y | 91.8 |
| Electrical | 5 | SBrkr | 91.4 |
| GarageCond | 5 | TA | 90.8 |

![Frecuencia de categorías](figuras/09_frecuencia_categoricas.png)

## 4. Valores faltantes

| index | faltantes | pct |
| --- | --- | --- |
| PoolQC | 1453 | 99.5 |
| MiscFeature | 1406 | 96.3 |
| Alley | 1369 | 93.8 |
| Fence | 1179 | 80.8 |
| MasVnrType | 872 | 59.7 |
| FireplaceQu | 690 | 47.3 |
| LotFrontage | 259 | 17.7 |
| GarageType | 81 | 5.5 |
| GarageYrBlt | 81 | 5.5 |
| GarageFinish | 81 | 5.5 |
| GarageQual | 81 | 5.5 |
| GarageCond | 81 | 5.5 |
| BsmtFinType2 | 38 | 2.6 |
| BsmtExposure | 38 | 2.6 |
| BsmtFinType1 | 37 | 2.5 |
| BsmtCond | 37 | 2.5 |
| BsmtQual | 37 | 2.5 |
| MasVnrArea | 8 | 0.5 |
| Electrical | 1 | 0.1 |

![Valores faltantes](figuras/02_valores_faltantes.png)

- `PoolQC`, `MiscFeature`, `Alley`, `Fence`, `MasVnrType` y `FireplaceQu` tienen más del 45 % de faltantes, pero según la documentación `NA` significa que la vivienda **no tiene** ese elemento. Por eso no se eliminan: se reemplazan por la categoría "Ninguno".
- Las variables de garaje (81 faltantes) y de sótano (37-38) tienen casi los mismos conteos: son las viviendas sin garaje o sin sótano.
- Los faltantes reales son pocos: `LotFrontage` (17,7 %), `MasVnrArea` (8) y `Electrical` (1). Se imputan con la mediana del barrio, la mediana o la moda.

## 5. Relación de las variables con el precio

![Correlación con el precio](figuras/03_correlacion_con_precio.png)

Las 10 variables numéricas con mayor correlación con el precio:

| index | correlación |
| --- | --- |
| OverallQual | 0.791 |
| GrLivArea | 0.709 |
| GarageCars | 0.64 |
| GarageArea | 0.623 |
| TotalBsmtSF | 0.614 |
| 1stFlrSF | 0.606 |
| FullBath | 0.561 |
| TotRmsAbvGrd | 0.534 |
| YearBuilt | 0.523 |
| YearRemodAdd | 0.507 |

![Mapa de calor](figuras/04_mapa_calor_correlaciones.png)

![Dispersión](figuras/05_dispersion_vs_precio.png)

- **Tamaño:** `GrLivArea` (r = 0.71), `GarageCars`, `GarageArea` y `TotalBsmtSF` tienen relación lineal positiva con el precio, y la dispersión crece con el tamaño (heterocedasticidad), lo que también favorece usar el logaritmo.
- **Atípicos:** hay 2 viviendas con más de 4.000 pies² de área habitable vendidas por menos de 300k (puntos naranjas). Rompen la tendencia y el autor del dataset recomienda excluirlas; se eliminan en el preprocesamiento.
- **Antigüedad:** las casas más nuevas tienden a ser más caras (`YearBuilt`, r = 0.52).

![Precio por calidad](figuras/06_precio_por_calidad.png)

- **Calidad:** `OverallQual` es la variable más correlacionada (r = 0.79). La mediana del precio pasa de 50k en calidad 1 a 432k en calidad 10, y crece de forma casi exponencial. Las calidades exterior y de cocina muestran el mismo patrón ordenado, por eso se codifican como ordinales (0, 1, 2...) y no con one-hot.

![Precio por barrio](figuras/07_precio_por_barrio.png)

- **Ubicación:** la mediana por barrio va de 88k (MeadowV) a 315k (NridgHt). El barrio es un predictor fuerte y se incluye con one-hot encoding; también se usa para imputar `LotFrontage`.

## 6. Distribución de las variables numéricas

![Distribuciones](figuras/08_distribuciones_numericas.png)

- 20 variables numéricas tienen |asimetría| > 0,75, por ejemplo `MiscVal`, `PoolArea`, `LotArea`, `3SsnPorch`, `LowQualFinSF`, `KitchenAbvGr`. En el preprocesamiento se les aplica `log(1 + x)` para reducir el sesgo.
- 13 variables tienen más del 50 % de ceros (la mayoría de casas no tiene ese elemento): `PoolArea`, `3SsnPorch`, `LowQualFinSF`, `MiscVal`, `BsmtHalfBath`, `ScreenPorch`, `BsmtFinSF2`, `EnclosedPorch`, `HalfBath`, `MasVnrArea`, `BsmtFullBath`, `2ndFlrSF`, `WoodDeckSF`. Por eso se crean indicadores como `HasPool`, `Has2ndFloor` o `HasGarage`, y áreas agregadas como `TotalPorchSF`.

## 7. Comportamiento en el tiempo

![Ventas en el tiempo](figuras/10_ventas_en_el_tiempo.png)

- El precio mediano por año se mantiene estable (155k a 167k), aunque el periodo incluye la crisis hipotecaria de 2008. 2010 tiene menos ventas porque los datos llegan solo hasta julio.
- Las ventas se concentran entre mayo y julio (estacionalidad). `MoSold` y `YrSold` se tratan como categóricas.

## 8. Multicolinealidad

Pares de variables explicativas con |correlación| ≥ 0,8:

| variable_1 | variable_2 | correlación |
| --- | --- | --- |
| GarageCars | GarageArea | 0.88 |
| YearBuilt | GarageYrBlt | 0.83 |
| GrLivArea | TotRmsAbvGrd | 0.83 |
| TotalBsmtSF | 1stFlrSF | 0.82 |

Estas variables miden casi lo mismo (por ejemplo, carros que caben en el garaje y área del garaje). Para modelos lineales se usará regularización (Ridge, Lasso, ElasticNet), que maneja bien la colinealidad; los modelos de árboles no se ven afectados.

## 9. Conclusiones para el preprocesamiento y el modelamiento

1. Modelar `log(1 + SalePrice)` en lugar del precio original.
2. Eliminar los 2 atípicos de área > 4.000 pies² y precio < 300k.
3. Tratar los `NA` que significan "no tiene" como una categoría y no como dato perdido; imputar solo los faltantes reales.
4. Codificar como ordinales las variables de calidad y como one-hot las nominales (barrio, zonificación, tipo de venta, etc.).
5. Aplicar `log(1 + x)` a las variables numéricas sesgadas y crear variables agregadas (área total, baños totales, edad de la vivienda) e indicadores de presencia.
6. Usar modelos regularizados o de árboles por la multicolinealidad entre variables de tamaño.

## Archivos generados

- `estadisticas_numericas.csv`, `estadisticas_categoricas.csv`, `valores_faltantes.csv`, `correlaciones_saleprice.csv`
- Figuras: `figuras/01_variable_objetivo.png`, `figuras/02_valores_faltantes.png`, `figuras/03_correlacion_con_precio.png`, `figuras/04_mapa_calor_correlaciones.png`, `figuras/05_dispersion_vs_precio.png`, `figuras/06_precio_por_calidad.png`, `figuras/07_precio_por_barrio.png`, `figuras/08_distribuciones_numericas.png`, `figuras/09_frecuencia_categoricas.png`, `figuras/10_ventas_en_el_tiempo.png`
