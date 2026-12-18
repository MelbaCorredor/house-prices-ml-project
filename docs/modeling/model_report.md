# Reporte del Modelo Final

Proyecto: **Predicción del precio de venta de viviendas residenciales en Ames, Iowa**.
Código: `scripts/feature_extraction/main.py` y `scripts/training/main.py`. Modelo entrenado:
`models/modelo_final.joblib`. Resultados: `docs/modeling/resultados/`.

## Resumen Ejecutivo

Se entrenaron y compararon 8 modelos de regresión y un ensamble para estimar el precio de venta de
viviendas. El modelo final es un **ensamble que promedia tres modelos de familias distintas: SVR,
Gradient Boosting y Lasso**. Es el de menor error en validación cruzada.

| Métrica | Línea base (regresión lineal) | Modelo final | Meta del charter |
| --- | --- | --- | --- |
| RMSE log, validación cruzada | 0,1195 ± 0,0121 | **0,1051 ± 0,0094** | ≤ 0,14 |
| RMSE log, hold-out | 0,1141 | **0,1060** | ≤ 0,14 |
| MAPE, hold-out | 8,4 % | **7,5 %** | < 10 % |
| MAE, hold-out | 13.937 USD | **12.246 USD** | — |
| R² log, hold-out | 0,923 | **0,933** | — |

El modelo **cumple los criterios de éxito del proyecto**. En viviendas que no vio durante el
entrenamiento, su error típico es del 7,5 % del precio (unos 12.000 USD). El 79 % de sus
predicciones queda a menos del 10 % del precio real, y el 92 % a menos del 20 %.

Frente a la línea base, reduce el error un 12 % en validación cruzada y es más estable entre
particiones. Las variables más influyentes son el **área habitable**, la **antigüedad**, la
**calidad** combinada con el estado y el garaje, el **área total** y el **tamaño del lote**.

## Descripción del Problema

**Contexto.** Fijar el precio de una vivienda es una decisión clave en una transacción
inmobiliaria. Un precio alto alarga el tiempo de venta y uno bajo hace perder dinero al vendedor.
Hoy el avalúo depende de peritos y de comparaciones manuales: es lento y poco consistente.

**Objetivo.** Construir un modelo de *machine learning* supervisado que estime el precio de venta
(`SalePrice`) de una vivienda residencial a partir de sus características físicas, de calidad, de
ubicación y de la venta. Debe servir como apoyo rápido y consistente para vendedores, compradores,
agentes inmobiliarios y entidades financieras.

**Datos.** Competencia de Kaggle *House Prices – Advanced Regression Techniques*: 1.460 ventas en
Ames, Iowa (2006-2010) con 79 variables explicativas, más 1.459 viviendas sin precio para predecir.

**Tipo de problema.** Regresión. Por el sesgo del precio, se modela `log(1 + SalePrice)`.

**Criterios de éxito (project charter).** RMSE sobre el logaritmo del precio ≤ 0,14 en validación
cruzada, MAPE < 10 %, mejora frente a la línea base y resultados reproducibles.

## Descripción del Modelo

### Flujo completo

```
data/raw  ──► preprocessing  ──► feature_extraction  ──► training
(81 col.)    limpieza, faltantes,  interacciones y filtro   búsqueda de hiperparámetros,
             log, ordinal, one-hot de variables (202 caract.)  comparación y modelo final
             (267 caract.)
```

**Extracción de características** (`scripts/feature_extraction/main.py`):
- Se crean 4 interacciones de la calidad: `Qual_x_Cond`, `Qual_x_GarageCars`, `Qual_x_Age` y
  `ExterQual_x_KitchenQual`.
- Se eliminan 69 variables sin información, con filtros que no usan el precio (para no generar fuga
  de información):
  - 55 columnas 0/1 con menos de 10 casos, que corresponden a categorías muy raras;
  - 14 variables casi duplicadas de otra (|r| > 0,95). Por ejemplo, `HouseAge` duplica a
    `YearBuilt` y `GarageType_Ninguno` duplica a `HasGarage`.
- Resultado: de 267 se pasa a **202 características**.
- Además, se calcula un ranking informativo con información mutua. Las variables más relacionadas
  con el precio son `TotalSF`, `Qual_x_GarageCars`, `OverallQual` y `GrLivArea`.

**Modelos evaluados** (`scripts/training/main.py`). Cada candidato se ajustó con `GridSearchCV`
(validación cruzada de 5 particiones sobre el 80 % de desarrollo). Los modelos lineales y el SVR
incluyen `RobustScaler` dentro del pipeline.

| Modelo | Familia | Mejores hiperparámetros |
| --- | --- | --- |
| Ridge | Lineal regularizado (L2) | alpha = 11,8 |
| Lasso | Lineal regularizado (L1) | alpha = 0,00059 |
| ElasticNet | Lineal regularizado (L1 + L2) | alpha = 0,00072; l1_ratio = 0,7 |
| SVR | Máquina de soporte vectorial, kernel RBF | C = 50; epsilon = 0,03; gamma = 0,0005 |
| Random Forest | Ensamble de árboles (bagging) | 400 árboles; max_features = 0,33; min_samples_leaf = 1 |
| Gradient Boosting | Boosting de árboles (pérdida Huber) | 2.000 árboles; learning_rate = 0,02; max_depth = 3; subsample = 0,8 |
| XGBoost | Boosting de árboles | 3.000 árboles; learning_rate = 0,01; max_depth = 3 |
| LightGBM | Boosting de árboles | 2.500 árboles; learning_rate = 0,01; num_leaves = 12 |

### Modelo final: ensamble por promedio

Se combinan los **mejores modelos de tres familias distintas**, según la validación cruzada:

1. **SVR** (kernel RBF): captura relaciones no lineales suaves.
2. **Gradient Boosting**: captura interacciones y umbrales entre variables. Su pérdida Huber lo hace
   robusto a ventas atípicas.
3. **Lasso**: modelo lineal que selecciona variables. Usa 96 de las 202 características y lleva a
   0 los coeficientes de las demás.

La predicción final es el **promedio simple** de los tres (`VotingRegressor`). Se combinan modelos
de familias distintas porque cometen errores diferentes: al promediarlos, parte de esos errores se
cancela.

**Entrenamiento final.** Tras evaluarlo en el hold-out, el ensamble se volvió a entrenar con las
1.458 viviendas de `train.csv`. Se guardó en `models/modelo_final.joblib` junto con la lista de
columnas esperadas, y se generaron las predicciones de `test.csv` en `models/submission.csv`, en el
formato de Kaggle.

## Evaluación del Modelo

### Comparación de modelos

Ordenados por RMSE log en validación cruzada, que es el criterio de selección:

| Modelo | RMSE log CV | RMSE log hold-out | R² log hold-out | MAE hold-out (USD) | MAPE hold-out |
| --- | --- | --- | --- | --- | --- |
| **Ensamble (SVR + GB + Lasso)** | **0,1051 ± 0,0094** | **0,1060** | **0,933** | **12.246** | **7,5 %** |
| SVR | 0,1070 ± 0,0084 | 0,1142 | 0,923 | 12.898 | 8,0 % |
| Gradient Boosting | 0,1088 ± 0,0107 | 0,1051 | 0,934 | 12.644 | 7,6 % |
| XGBoost | 0,1109 ± 0,0108 | 0,1084 | 0,930 | 13.337 | 8,0 % |
| Lasso | 0,1117 ± 0,0086 | 0,1106 | 0,927 | 13.661 | 8,1 % |
| ElasticNet | 0,1117 ± 0,0089 | 0,1106 | 0,928 | 13.657 | 8,1 % |
| Ridge | 0,1125 ± 0,0089 | 0,1144 | 0,922 | 13.753 | 8,3 % |
| LightGBM | 0,1134 ± 0,0105 | 0,1186 | 0,917 | 13.758 | 8,4 % |
| *Regresión lineal (línea base)* | *0,1195 ± 0,0121* | *0,1141* | *0,923* | *13.937* | *8,4 %* |
| Random Forest | 0,1269 ± 0,0124 | 0,1337 | 0,894 | 15.148 | 9,4 % |
| *Mediana (línea base)* | *0,3972 ± 0,0288* | *0,4117* | *−0,005* | *57.100* | *34,0 %* |

![Comparación de modelos](resultados/comparacion_modelos.png)

**Análisis:**
- Todos los candidatos, menos Random Forest, superan a la línea base lineal en validación cruzada.
  Los modelos regularizados la mejoran entre 0,007 y 0,008, y los no lineales (SVR y *boosting*)
  hasta 0,013.
- El **ensamble es el mejor en validación cruzada** y mantiene el resultado en el hold-out
  (0,1051 frente a 0,1060). Esto indica que no está sobreajustado.
- Gradient Boosting solo es apenas mejor en el hold-out (0,1051), pero en validación cruzada es peor
  y más variable (desviación 0,0107). Como la diferencia en el hold-out es mínima y el hold-out es
  una sola muestra de 292 casas, la decisión se basa en la validación cruzada, que promedia 5
  particiones.
- **Random Forest** fue el único peor que la línea base. Promediar árboles profundos tiende a
  "aplanar" los extremos: sobreestima las casas baratas y subestima las caras.

### Desempeño del modelo final en el hold-out

![Modelo final en hold-out](resultados/modelo_final_holdout.png)

- Las predicciones siguen de cerca la diagonal en todo el rango de precios. Los residuos están
  centrados en 0, sin patrón claro, y con dispersión similar en todos los niveles de precio.
- **Distribución del error:** la mitad de las predicciones tiene un error menor al 5,1 %. El 79 %
  queda dentro de ±10 % y el 92 % dentro de ±20 %.
- **Errores más grandes:** se concentran en **viviendas baratas y antiguas** con condiciones
  especiales. Por ejemplo, una casa de 1920 en zona comercial del barrio IDOTRR, vendida en
  40.000 USD, se estimó en 83.000. Otra, de 1949 y calidad 2, vendida en una venta anormal por
  35.000 USD, se estimó en 54.000. En estos casos el precio depende de factores que los datos no
  capturan bien, como el estado real de la casa o una venta forzada. Detalle en
  `resultados/errores_holdout.csv`.

### Importancia de las variables

La importancia se midió por **permutación en el hold-out**: cuánto aumenta el error del ensamble al
desordenar al azar cada variable.

![Importancia de variables](resultados/importancia_variables.png)

| Posición | Variable | Interpretación |
| --- | --- | --- |
| 1 | `GrLivArea` | Área habitable: el principal factor del precio |
| 2 | `YearBuilt` | Antigüedad: las casas nuevas valen más |
| 3 | `Qual_x_Cond` | Calidad combinada con el estado general |
| 4 | `TotalSF` | Área total (sótano + pisos) |
| 5 | `LotArea` | Tamaño del lote |
| 6 | `Qual_x_GarageCars` | Calidad combinada con la capacidad del garaje |
| 7 | `MSZoning_C (all)` | Zona comercial: reduce fuertemente el precio |
| 8 | `TotalBsmtSF` | Área del sótano |
| 9 | `TotalBaths` | Baños totales |
| 10 | `OverallCond` | Estado general |

Los resultados confirman el EDA: el precio depende sobre todo del **tamaño**, la **calidad** y la
**antigüedad**, y en menor medida de la **ubicación** (zonificación y barrio). Tres de las variables
creadas en la ingeniería de características (`Qual_x_Cond`, `TotalSF` y `Qual_x_GarageCars`) quedaron
entre las 6 más importantes. `OverallQual` aparece más abajo porque su información ya está repartida
en esas interacciones.

## Conclusiones y Recomendaciones

**Conclusiones**
- El ensamble SVR + Gradient Boosting + Lasso **cumple los criterios de éxito del charter**:
  - RMSE log de 0,105 en validación cruzada y 0,106 en hold-out, frente a la meta de 0,14;
  - MAPE de 7,5 %, frente a la meta de menos del 10 %;
  - mejora frente a ambas líneas base.
- El preprocesamiento y la ingeniería de características aportaron tanto como la elección del
  algoritmo. Con ellos, incluso la regresión lineal alcanza la meta. Los modelos más complejos dan
  una mejora adicional, moderada pero consistente.
- El modelo es confiable para viviendas "típicas" del mercado de Ames, que son la gran mayoría. Es
  menos preciso en casas muy baratas, antiguas o vendidas en condiciones anormales.

**Limitaciones**
- Solo es válido para el mercado de Ames entre 2006 y 2010. No debe usarse en otros mercados ni en
  otros periodos sin reentrenarlo con datos locales.
- Es una herramienta de apoyo y no reemplaza un avalúo oficial.
- El ensamble es menos interpretable que un modelo lineal. Para explicar predicciones individuales,
  se recomienda complementarlo con los coeficientes del Lasso o con técnicas como SHAP.
- Hay viviendas fuera del rango de entrenamiento. Por ejemplo, en `test.csv` hay una casa de
  5.095 pies² y calidad 10, parecida a los atípicos que se eliminaron del entrenamiento. Su
  predicción (≈ 949.000 USD) debe tomarse con cautela.
- Los estadísticos de imputación del preprocesamiento se calcularon con todo `train.csv`. Esto es
  una fuga de información menor que podría hacer la validación cruzada levemente optimista.

**Recomendaciones**
- **Despliegue:** exponer `models/modelo_final.joblib` mediante una API o una aplicación sencilla.
  El mismo preprocesamiento y la misma extracción de características deben aplicarse a cada
  vivienda nueva.
- **Mejoras futuras:**
  - integrar el preprocesamiento en un único `Pipeline` de scikit-learn;
  - probar ponderaciones del ensamble optimizadas (*stacking*) en lugar del promedio simple;
  - agregar señales para identificar ventas anormales.
- **Monitoreo:** si se usara con datos recientes, medir el error periódicamente y reentrenar cuando
  aumente.

## Referencias

- De Cock, D. (2011). Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester
  Regression Project. *Journal of Statistics Education*, 19(3).
- Kaggle. *House Prices – Advanced Regression Techniques*.
  https://www.kaggle.com/c/house-prices-advanced-regression-techniques
- Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825-2830.
- Chen, T. y Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *KDD '16*.
- Ke, G. et al. (2017). LightGBM: A Highly Efficient Gradient Boosting Decision Tree. *NeurIPS 30*.
- Friedman, J. (2001). Greedy Function Approximation: A Gradient Boosting Machine.
  *Annals of Statistics*, 29(5).
- Hastie, T., Tibshirani, R. y Friedman, J. (2009). *The Elements of Statistical Learning* (2.ª ed.).
  Springer.
- Breiman, L. (2001). Random Forests. *Machine Learning*, 45, 5-32.
