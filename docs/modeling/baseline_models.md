# Reporte del Modelo Baseline

Proyecto: **Predicción del precio de venta de viviendas residenciales en Ames, Iowa**.
Código: `scripts/training/main.py`. Resultados completos: `docs/modeling/resultados/`.

## Descripción del modelo

La línea base sirve de punto de referencia: cualquier modelo más complejo debe superarla para
justificar su uso. Siguiendo el project charter, se definieron dos modelos de línea base:

1. **Mediana (`DummyRegressor`)**: predice para todas las viviendas el mismo valor, la mediana de
   `log(1 + SalePrice)` del conjunto de entrenamiento. No usa ninguna variable explicativa. Representa
   lo que se lograría sin modelo, asignando a cada casa el "precio típico".
2. **Regresión lineal múltiple sin regularizar (`LinearRegression`)**: ajusta por mínimos cuadrados
   una combinación lineal de todas las características. Antes del modelo se aplica `RobustScaler`
   dentro de un pipeline, para que el escalamiento se ajuste solo con los datos de entrenamiento de
   cada partición. No tiene hiperparámetros, así que no requiere búsqueda.

La regresión lineal es la línea base principal: es el modelo más simple que usa la información de
las viviendas y es fácil de interpretar.

## Variables de entrada

Ambos modelos reciben las **202 características** generadas por `scripts/feature_extraction/main.py`
a partir de los datos preprocesados. La regresión lineal las usa todas y la mediana no usa ninguna.

| Grupo | Ejemplos | Tratamiento previo |
| --- | --- | --- |
| Numéricas de tamaño | `GrLivArea`, `TotalBsmtSF`, `LotArea`, `GarageArea`, `TotalSF` | `log(1 + x)` en las 21 más sesgadas |
| Conteos y años | `FullBath`, `TotalBaths`, `GarageCars`, `YearBuilt`, `YearRemodAdd` | Sin cambios |
| Ordinales de calidad | `OverallQual`, `ExterQual`, `KitchenQual`, `BsmtQual`, `Functional` | Codificadas de 0 (no tiene / peor) en adelante |
| Indicadores | `HasGarage`, `HasPool`, `IsNew`, `IsRemodeled` | 0/1 |
| Interacciones | `Qual_x_Cond`, `Qual_x_GarageCars`, `Qual_x_Age`, `ExterQual_x_KitchenQual` | Creadas en la extracción de características |
| Nominales (one-hot) | `Neighborhood_*`, `MSZoning_*`, `SaleType_*`, `MSSubClass_*` | Una columna 0/1 por categoría con al menos 10 casos |

## Variable objetivo

`SalePrice_log = log(1 + SalePrice)`, donde `SalePrice` es el precio de venta en dólares. Se usa el
logaritmo porque el precio original está muy sesgado (asimetría 1,88, que baja a 0,12 con el
logaritmo) y porque la métrica oficial de la competencia mide el error sobre el logaritmo. Las
predicciones se devuelven a dólares con `exp(x) − 1`.

## Evaluación del modelo

### Métricas de evaluación

| Métrica | Definición | Por qué se usa |
| --- | --- | --- |
| **RMSE log** (principal) | Raíz del error cuadrático medio entre log(precio real) y log(precio predicho) | Métrica de Kaggle y del charter. Mide el error relativo y trata igual a casas baratas y caras. Meta: ≤ 0,14 |
| R² (log) | Proporción de la varianza de log(precio) explicada por el modelo | Facilita la interpretación (1 = perfecto, 0 = igual que la media) |
| MAE (USD) | Error absoluto medio en dólares | Error típico en unidades del negocio |
| RMSE (USD) | Raíz del error cuadrático medio en dólares | Penaliza más los errores grandes |
| MAPE | Error porcentual absoluto medio | Error relativo fácil de comunicar. Meta del charter: < 10 % |

**Esquema de validación.** `train.csv` (1.458 viviendas tras quitar 2 atípicos) se dividió al azar en:
- **Desarrollo (80 %, 1.166 viviendas):** validación cruzada de 5 particiones (`KFold`, `shuffle=True`,
  `random_state=42`).
- **Hold-out (20 %, 292 viviendas):** reservado solo para la evaluación final.

`test.csv` no se puede usar para evaluar porque no incluye el precio.

### Resultados de evaluación

| Modelo | RMSE log CV (media ± desv.) | RMSE log hold-out | R² log hold-out | MAE hold-out (USD) | RMSE hold-out (USD) | MAPE hold-out |
| --- | --- | --- | --- | --- | --- | --- |
| Mediana (Dummy) | 0,3972 ± 0,0288 | 0,4117 | −0,005 | 57.100 | 76.742 | 34,0 % |
| Regresión lineal | 0,1195 ± 0,0121 | 0,1141 | 0,923 | 13.937 | 19.191 | 8,4 % |

![Línea base en hold-out](resultados/linea_base_holdout.png)

## Análisis de los resultados

- **La mediana** tiene un error de 0,40 en escala logarítmica: en promedio se equivoca en un 34 %
  (unos 57.000 USD por vivienda). Su R² es prácticamente 0, como se espera de un modelo que no usa
  información. Este es el piso: cualquier modelo útil debe estar muy por debajo.
- **La regresión lineal** reduce el error en un 70 % frente a la mediana (de 0,397 a 0,120 en la
  validación cruzada) y explica el 92 % de la varianza del log(precio). Su error típico es de unos
  14.000 USD, un 8,4 % del precio. Ya cumple los criterios del charter (RMSE log ≤ 0,14 y MAPE < 10 %).
- **¿Por qué una línea base tan fuerte?** El preprocesamiento hizo que las relaciones con el precio
  fueran casi lineales: logaritmo del precio y de las áreas sesgadas, codificación ordinal de las
  calidades, eliminación de atípicos y variables agregadas.
- **Limitaciones observadas:**
  - Es el modelo con la **mayor variabilidad entre particiones** (desviación 0,012). Con 202 variables
    correlacionadas y sin regularización, los coeficientes son inestables.
  - Por la misma razón, puede sobreajustarse a combinaciones raras de categorías.
  - No captura relaciones no lineales ni interacciones distintas de las creadas manualmente.
  - Sus errores más grandes se concentran en viviendas baratas y antiguas, donde el precio depende de
    factores que los datos no registran bien (estado real, ventas forzadas).

## Conclusiones

- La regresión lineal es la **línea base de referencia**, con RMSE log de **0,1195** en validación
  cruzada y **0,1141** en hold-out. Los modelos candidatos deben mejorar ese valor de forma
  consistente para justificar su mayor complejidad.
- La gran diferencia frente a la mediana confirma que las características contienen mucha
  información sobre el precio.
- La inestabilidad de la regresión sin regularizar sugiere probar **modelos regularizados** (Ridge,
  Lasso, ElasticNet), que manejan mejor la multicolinealidad, y **modelos no lineales** (SVR y
  *boosting*) que capturen interacciones. Los resultados de esa comparación están en el reporte
  del modelo final (`docs/modeling/model_report.md`).

## Referencias

- De Cock, D. (2011). Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester
  Regression Project. *Journal of Statistics Education*, 19(3).
- Kaggle. *House Prices – Advanced Regression Techniques*.
  https://www.kaggle.com/c/house-prices-advanced-regression-techniques
- Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825-2830.
  Documentación de `DummyRegressor`, `LinearRegression`, `RobustScaler` y `KFold`.
