# CLAUDE.md

Reglas que se siguen siempre en este proyecto.

## Contexto

- Proyecto: EDA del dataset Predict Future Sales (Kaggle) para un curso de maestría. El enunciado está dividido en secciones 1 a 10.
- Notebook principal: `notebooks/01_exploratory_data_analysis.ipynb`. Ese nombre lo exige el curso; no usar otra convención.
- Entorno y kernel: `env_future_sales` (`C:\Users\luisi\anaconda3\envs\env_future_sales`). Conda no está en el PATH:
  - Python: `C:\Users\luisi\anaconda3\envs\env_future_sales\python.exe`
  - Conda: `C:\Users\luisi\anaconda3\Scripts\conda.exe`

## Notebook

- Antes de cada celda de código va una celda markdown con un título numerado según la sección del enunciado (por ejemplo `## 4. Análisis de valores faltantes` y `### 4.a ...`) y una descripción breve, directa y profesional, en español.
- En el código, comentarios solo donde aporten.
- Después de cada gráfica o tabla relevante va una celda markdown **Interpretación** con lo que muestran los datos, usando las cifras reales obtenidas al ejecutar el notebook.
- Gráficas: `sns.set_theme(style="whitegrid")`, título, ejes con etiqueta, separador de miles en los valores grandes y `tight_layout`.
- Tablas: las columnas de texto (celdas y encabezado) van alineadas a la izquierda. Mostrarlas con la función `style_table` del notebook (sección "Presentación de tablas"), que además oculta el índice y aplica separador de miles.
- Carga de datos con rutas parametrizadas y una función que lance `FileNotFoundError("No se encontró el archivo: ...")`.
- Después de editar el notebook, ejecutarlo completo para validarlo y guardar las salidas (bash):

  ```
  PYTHONNOUSERSITE=1 /c/Users/luisi/anaconda3/envs/env_future_sales/python.exe -m nbconvert --to notebook --execute --inplace notebooks/01_exploratory_data_analysis.ipynb
  ```

  - Usar `-m nbconvert`, no `-m jupyter nbconvert`: este último resuelve a otro Jupyter del PATH del sistema.
  - `PYTHONNOUSERSITE=1` evita que se carguen paquetes de `AppData\Roaming\Python\Python311\site-packages`, que
    tapan a los del entorno (ipykernel, IPython, zmq...). El kernelspec `env_future_sales` ya lo define en su `env`.

  Luego resumir los resultados clave.

## Datos y dependencias

- `data/raw` nunca se modifica ni se sube al repositorio.
- Si se agrega una librería, instalarla en `env_future_sales` y añadirla a `requirements.txt` y `environment.yml` en su categoría.
- Instalar desde conda-forge y mantener OpenBLAS (`libblas=*=*openblas`); no usar MKL, porque hacía caer el kernel de VS Code.

## Fase 2: Pipeline de ML

- Notebooks (nombres exactos que exige el enunciado; no cambiarlos): `notebooks/02_feature_exploration.ipynb`,
  `notebooks/03_feature_creation.ipynb`, `notebooks/04_model_training_n_tunning.ipynb` y
  `notebooks/05_inference_calculation.ipynb`.
- Variable objetivo: `item_cnt_month` = suma de `item_cnt_day` por `date_block_num`, `shop_id` e `item_id`,
  recortada a [0, 20] como se recomendó en el EDA. Métrica: RMSE.
- Validación temporal, nunca aleatoria: entrenamiento con los meses 0–26 y validación con los meses 27–33.
  El mes 34 corresponde a `test.csv`.
- Regla contra la fuga de información: cada lag se construye solo con meses anteriores al mes que se predice.
- La grilla mensual y los lags se construyen con funciones en `predict_future_sales/features.py`, que usan los
  notebooks 03, 04 y 05.
- El pipeline de sklearn (`.pkl`) contiene imputación, codificación, tratamiento de outliers, transformación,
  escalado y, en el pipeline completo, el modelo.
- Los `.pkl` van en `models/` y los `.csv` de predicciones en `models/` o `reports/`. Se suben a GitHub, así
  que cada archivo debe pesar menos de 100 MB.
- Se reutilizan las decisiones del EDA: unificación de tiendas {0→57, 1→58, 11→10},
  `data/interim/sales_enriched.parquet`, `categoria_principal`, `ciudad` y `tipo_tienda`.
- Se aplican las mismas reglas de formato de la fase 1: títulos numerados según el enunciado, descripciones,
  interpretaciones con cifras reales, `style_table` y gráficas profesionales.
- Librerías de modelado: scikit-learn, lightgbm, xgboost y joblib. xgboost quedó instalado en su versión con
  soporte CUDA (el equipo tiene GPU NVIDIA); para que los resultados sean reproducibles en CPU, usar
  `device="cpu"`.

## General

- Hacer solo lo que pide cada prompt.
