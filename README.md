# Predict Future Sales — Análisis exploratorio de datos

<a target="_blank" href="https://cookiecutter-data-science.drivendata.org/">
    <img src="https://img.shields.io/badge/CCDS-Project%20template-328F97?logo=cookiecutter" />
</a>

Análisis exploratorio (EDA) de las ventas diarias de **1C Company**, una cadena rusa de software,
videojuegos y entretenimiento, como preparación para pronosticar las ventas mensuales de cada par
tienda-producto en **noviembre de 2015**. Proyecto del curso de Product Development de la maestría en
Business Intelligence.

## Entregables

| Entregable | Enlace |
|---|---|
| Notebook del EDA (secciones 1 a 10, con salidas) | [notebooks/01_exploratory_data_analysis.ipynb](notebooks/01_exploratory_data_analysis.ipynb) |
| Figuras clave y tabla resumen de ACF/PACF | [reports/figures/](reports/figures/) |
| Evidencia del pull del repositorio | [reports/evidencias/pull_repositorio.png](reports/evidencias/pull_repositorio.png) |

## Datos

Los datos provienen de la competencia de Kaggle
[Predict Future Sales](https://www.kaggle.com/competitions/competitive-data-science-predict-future-sales).

| Archivo | Contenido |
|---|---|
| `sales_train.csv` | Ventas diarias por tienda y producto, enero 2013 – octubre 2015 (2,935,849 registros) |
| `items.csv` | Catálogo de productos (22,170) |
| `item_categories.csv` | Catálogo de categorías (84) |
| `shops.csv` | Catálogo de tiendas (60) |
| `test.csv` | 214,200 pares tienda-producto a pronosticar para noviembre de 2015 |

Los CSV no se incluyen en el repositorio (`data/` está en `.gitignore`). Para descargarlos:

1. Acepta las reglas de la competencia en Kaggle.
2. Descárgalos con la [CLI de Kaggle](https://github.com/Kaggle/kaggle-api) (requiere tu token en
   `~/.kaggle/kaggle.json`) o desde la pestaña *Data* de la competencia:

   ```bash
   kaggle competitions download -c competitive-data-science-predict-future-sales -p data/raw
   unzip data/raw/competitive-data-science-predict-future-sales.zip -d data/raw
   ```

3. Comprueba que los cinco archivos quedan directamente en `data/raw/`. Esa carpeta no se modifica nunca:
   los datos intermedios se generan en `data/interim/`.

## Entorno

El proyecto usa Python 3.11 con paquetes de conda-forge y OpenBLAS.

**Opción recomendada: conda**

```bash
conda env create -f environment.yml
conda activate env_future_sales
python -m ipykernel install --user --name env_future_sales --display-name "Python (env_future_sales)"
```

**Alternativa: pip**

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows; en Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` fija las versiones exactas, agrupadas por categoría, e instala el módulo del proyecto en
modo editable (`-e .`).

## Estructura del proyecto

```
├── data
│   ├── raw            <- CSV originales de Kaggle (no se versionan ni se modifican)
│   └── interim        <- Datos intermedios generados por el notebook (Parquet)
├── notebooks
│   ├── 01_exploratory_data_analysis.ipynb   <- Fase 1: EDA
│   └── 02_… a 05_….ipynb                    <- Fase 2: pipeline de ML (ver abajo)
├── models             <- Pipelines .pkl y submission.csv (fase 2)
├── reports
│   ├── figures        <- Figuras clave del EDA (PNG a 150 dpi) y tabla resumen de ACF/PACF
│   ├── evidencias     <- Captura del pull del repositorio
│   └── model_results.csv  <- Resultados de los modelos (fase 2)
├── predict_future_sales   <- Módulo Python: config.py, features.py (grilla y variables) y
│                             transformers.py (transformadores propios del pipeline)
├── environment.yml    <- Entorno conda (env_future_sales)
├── requirements.txt   <- Dependencias con versiones exactas
├── pyproject.toml     <- Metadatos del paquete y configuración de ruff
└── CLAUDE.md          <- Convenciones de trabajo del proyecto
```

## Cómo ejecutar el notebook

Abre `notebooks/01_exploratory_data_analysis.ipynb` en JupyterLab o VS Code con el kernel
**Python (env_future_sales)** y ejecuta todas las celdas. También puede ejecutarse completo desde la
terminal, guardando las salidas:

```bash
python -m nbconvert --to notebook --execute --inplace notebooks/01_exploratory_data_analysis.ipynb
```

La ejecución completa tarda unos minutos y genera:

- `data/interim/sales_train_clean.parquet`: ventas limpias (sección 4).
- `data/interim/sales_enriched.parquet`: ventas limpias con revenue, categoría principal, ciudad y tipo de
  tienda (sección 5).
- Las figuras de `reports/figures/` (secciones 8, 9 y 10).

El notebook sigue las 10 secciones del enunciado: contexto, comprensión inicial, validación de estructura,
valores faltantes y duplicados, análisis descriptivo, exploración temporal, comparación entre tiendas y
productos, visualizaciones clave, ACF/PACF e insights.

## Principales hallazgos

1. **Datos limpios y consistentes.** No hay nulos ni días faltantes. Solo hubo que eliminar 6 duplicados,
   imputar 1 precio inválido y unificar 3 pares de tiendas repetidas (0→57, 1→58 y 11→10).
2. **El volumen cae y los ingresos se sostienen.** Las unidades de enero a octubre caen un 17.2 % en 2014 y
   un 26.1 % en 2015, mientras el revenue sube un 10.5 % en 2014 y baja un 13.3 % en 2015.
3. **Estacionalidad de fin de año.** Diciembre está un 57.9 % por encima de la tendencia y noviembre un
   9.2 %. Noviembre superó a octubre en los dos años con datos.
4. **Los lanzamientos mueven el negocio.** GTA V, la PlayStation 4 y The Witcher 3 generan los picos de
   revenue, y la PS4 pasa a representar el 20.9 % de las unidades de videojuegos en 2015.
5. **Ventas concentradas.** El 17.8 % de los productos genera el 80 % de las unidades, y Moscú concentra el
   33.3 % del revenue.
6. **El mes anterior es el mejor predictor.** La autocorrelación de rezago 1 va de 0.44 a 0.77 en las
   series mensuales. El rezago 12 solo es significativo en series agregadas.
7. **La mitad de `test.csv` no tiene historial propio.** El 52.0 % de los pares vendió alguna vez, el
   40.8 % son productos nuevos para la tienda y el 7.1 % son productos nunca vendidos. Las 42 tiendas de
   `test.csv` están activas en octubre de 2015.

![Ventas totales mensuales](reports/figures/8a_serie_ventas_totales.png)

![Mezcla de ventas por categoría y plataforma](reports/figures/8d_heatmap_categoria_mes.png)

![Cobertura de test.csv](reports/figures/10b_cobertura_test.png)

## Evidencia del pull

Actualización del repositorio local con `git pull origin main` desde GitHub (punto 1.f del enunciado):

![Evidencia del git pull](reports/evidencias/pull_repositorio.png)

## Fase 2: Pipeline de ML

La fase 2 construye, entrena y aplica el pipeline que pronostica `item_cnt_month` (unidades mensuales por par
tienda-producto, recortadas a [0, 20]) para noviembre de 2015. La métrica es el RMSE con validación temporal:
entrenamiento con los meses 12–26 y validación con los meses 27–33.

### Notebooks

| Notebook | Contenido | Salida |
|---|---|---|
| [02_feature_exploration](notebooks/02_feature_exploration.ipynb) | Grilla mensual, evaluación de lags (1, 2, 3, 6, 12) y variables, comprobación de fuga de información, y elección de una operación por proceso (imputación, codificación, outliers, transformación, escalado) | Tabla de decisiones del pipeline |
| [03_feature_creation](notebooks/03_feature_creation.ipynb) | Pipeline de sklearn con transformadores propios (`Mapper`, `CategoricalImputer`, `Winsorizer`, `MeanTargetEncoder`), ajustado con los meses 12–26 | `models/preprocessing_pipeline.pkl` |
| [04_model_training_n_tunning](notebooks/04_model_training_n_tunning.ipynb) | 3 líneas base y 18 entrenamientos (6 modelos × 3 configuraciones), pruebas de codificación, importancia de variables y reentrenamiento del ganador con los meses 12–33 | `models/full_pipeline.pkl`, `reports/model_results.csv` |
| [05_inference_calculation](notebooks/05_inference_calculation.ipynb) | Variables del mes 34, predicción de `test.csv`, verificaciones y análisis de las predicciones | `models/submission.csv`, `models/preprocessing_pipeline_final.pkl` |

### Entregables

| Entregable | Enlace |
|---|---|
| Notebooks de la fase 2 | [02](notebooks/02_feature_exploration.ipynb) · [03](notebooks/03_feature_creation.ipynb) · [04](notebooks/04_model_training_n_tunning.ipynb) · [05](notebooks/05_inference_calculation.ipynb) |
| Pipeline de preprocesamiento (notebook 03) | [models/preprocessing_pipeline.pkl](models/preprocessing_pipeline.pkl) |
| Pipeline completo: preprocesamiento + modelo | [models/full_pipeline.pkl](models/full_pipeline.pkl) |
| Preprocesamiento final extraído del pipeline completo | [models/preprocessing_pipeline_final.pkl](models/preprocessing_pipeline_final.pkl) |
| Resultados de los modelos | [reports/model_results.csv](reports/model_results.csv) |
| Predicciones de `test.csv` (formato Kaggle) | [models/submission.csv](models/submission.csv) |
| Evidencia del resultado en Kaggle | [reports/evidencias/kaggle_score.png](reports/evidencias/kaggle_score.png) |

### Resultados principales

| Modelo | RMSE validación (meses 27–33) | Mejora vs mejor línea base |
|---|---|---|
| Línea base: predecir 0 | 1.1075 | — |
| Línea base: mes anterior (lag 1) | 1.0273 | — |
| Línea base: media del par en los últimos 3 meses | 0.9517 | referencia |
| **LightGBM #2 + one-hot de la tienda (ganador)** | **0.7934** | **+16.6 %** |
| LightGBM #2 (600 árboles, tasa 0.03, 127 hojas) | 0.7956 | +16.4 % |
| HistGradientBoosting #2 | 0.7973 | +16.2 % |
| XGBoost #3 | 0.7993 | +16.0 % |
| Random Forest #2 | 0.8142 | +14.4 % |
| Árbol de decisión #2 | 0.8199 | +13.8 % |
| Ridge | 0.8608 | +9.5 % |

- **Modelo ganador:** LightGBM con one-hot de la tienda, reentrenado con los meses 12–33. El pipeline completo
  pesa 6.6 MB.
- **Variables más importantes:** el historial del par (`pair_lag_1`) y del producto (`item_lag_1`, antigüedad
  y subcategoría).
- **Predicción para noviembre de 2015:** 66,683 unidades en los pares de `test.csv`, un +21.8 % sobre octubre.
  El aumento proviene sobre todo de los 363 productos que se lanzan en noviembre.

### Resultado en Kaggle

| Conjunto | RMSE |
|---|---|
| Validación interna (meses 27–33) | 0.7934 |
| Kaggle — Public Score | 0.90210 |
| **Kaggle — Private Score** | **0.90048** |

El envío de `models/submission.csv` se hizo fuera de plazo. El RMSE en Kaggle es mayor que en validación por
tres motivos:

- **Noviembre es un mes más difícil:** tiene alza estacional y más variabilidad.
- **Lanzamientos:** los 363 productos que se lanzan en noviembre no tienen historial y son el grupo con más
  riesgo de sobreestimación.
- **Composición de `test.csv`:** incluye pares tienda-producto que nunca se vendieron.

La diferencia entre el score público y el privado es de solo 0.0016, lo que indica que el modelo es estable en
las dos particiones de `test.csv`.

![Resultado del envío en Kaggle](reports/evidencias/kaggle_score.png)

### Cómo ejecutar la inferencia

Con el entorno activo y los CSV de Kaggle en `data/raw/`, primero se genera
`data/interim/sales_enriched.parquet` ejecutando el notebook 01. Después se ejecuta el notebook 05, que
carga `models/full_pipeline.pkl` y escribe `models/submission.csv`:

```bash
python -m nbconvert --to notebook --execute --inplace notebooks/05_inference_calculation.ipynb
```

El pipeline también puede usarse directamente desde Python:

```python
import joblib
import pandas as pd
from predict_future_sales import features as F

sales = pd.read_parquet("data/interim/sales_enriched.parquet")
test, items, item_categories, shops = (pd.read_csv(f"data/raw/{name}.csv")
                                       for name in ["test", "items", "item_categories", "shops"])
frame = F.build_feature_frame(sales, test, items, item_categories, shops)
X_test = test.merge(frame[frame["date_block_num"] == F.TEST_BLOCK], on=["shop_id", "item_id"], how="left")
predictions = joblib.load("models/full_pipeline.pkl").predict(X_test[F.MODEL_INPUT_FEATURES])
```

## Fase 3: API y web app

El modelo de la fase 2 (`models/full_pipeline.pkl`) se publica en dos
repositorios nuevos:

| Repositorio | Contenido |
|---|---|
| [predict_future_sales_api](https://github.com/LuisCruz1996/predict_future_sales_api) | API en FastAPI que carga el pipeline y expone `/health`, `/predict_one_row` y `/predict_multiple_rows` |
| [predict_future_sales_webapp](https://github.com/LuisCruz1996/predict_future_sales_webapp) | Web app en Streamlit con el dashboard de ventas históricas y la predicción que consume el API ([evidencia](https://github.com/LuisCruz1996/predict_future_sales_webapp#evidencia-de-funcionamiento)) |

Los insumos de los dos repositorios se generan desde este con
`python -m predict_future_sales.export` (carpeta `exports/`, ignorada por
git).

## Recomendaciones del EDA para el modelado

Las recomendaciones de la fase 1, que la fase 2 aplicó:

- construir la grilla mensual tienda-producto con el objetivo recortado a [0, 20];
- generar rezagos (1, 2, 3 y 12 a nivel agregado), la antigüedad del producto y variables de tienda y
  categoría;
- excluir las tiendas de evento 9 y 20 del entrenamiento;
- validar de forma temporal.

Autor: Luis Manuel Cruz — Maestría en BI, Product Development
