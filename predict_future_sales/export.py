"""Exportación de insumos para el API y la web app (fase 3).

Genera en ``exports/`` los archivos que consumen los repositorios
``predict_future_sales_api`` y ``predict_future_sales_webapp``:

- ``exports/api``: esquema de entrada de ``full_pipeline.pkl``, IDs y
  categorías vistos en entrenamiento y ejemplos reales del mes 34.
- ``exports/webapp``: datos agregados del dashboard, catálogos, un feature
  store ligero para calcular las variables del modelo en el mes 34 y los
  valores típicos para los formularios.

Al final compara, para 1,000 pares de test, las variables calculadas desde el
feature store con las de ``build_feature_frame``.

Uso::

    python -m predict_future_sales.export
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
from typing import Any

import joblib
from loguru import logger
import numpy as np
import pandas as pd

from predict_future_sales import features as F
from predict_future_sales.config import (
    INTERIM_DATA_DIR,
    MODELS_DIR,
    PROJ_ROOT,
    RAW_DATA_DIR,
)

EXPORTS_DIR = PROJ_ROOT / "exports"
API_DIR = EXPORTS_DIR / "api"
WEBAPP_DIR = EXPORTS_DIR / "webapp"
DASHBOARD_DIR = WEBAPP_DIR / "dashboard"
CATALOGS_DIR = WEBAPP_DIR / "catalogos"
FEATURE_STORE_DIR = WEBAPP_DIR / "feature_store"

PIPELINE_FILE = "full_pipeline.pkl"
ENRICHED_SALES_FILE = "sales_enriched.parquet"
RAW_FILES = ("items", "item_categories", "shops", "test")

TRAIN_MONTHS = (12, 33)
OCTOBER_2015 = 33
RANDOM_STATE = 42
N_VERIFY = 1_000
TOP_PRODUCTS = 20
MAX_WEBAPP_MB = 20
FLOAT_DECIMALS = 6
TOLERANCE = 1e-6

INTEGER_FEATURES = ["item_age", "shop_age", "month", "shop_id",
                    "item_category_id"]
CATEGORICAL_FEATURES = ["shop_id", "item_category_id", "month"]
FLOAT_FEATURES = F.LAG_FEATURES + [F.PRICE_FEATURE, F.SINCE_FEATURE]

# Nombre de archivo del feature store para cada grupo de lags
MEAN_FILES = {
    "item": "medias_producto",
    "shop": "medias_tienda",
    "cat": "medias_categoria",
    "shopcat": "medias_tienda_categoria",
}

LAG_TEXT = {
    "pair": ("Unidades vendidas del par tienda-producto hace {k} mes(es), "
             "recortadas a [0, 20]; null si la tienda o el producto no "
             "tuvieron ventas ese mes."),
    "item": ("Media de unidades por tienda del producto hace {k} mes(es); "
             "null si el producto no tuvo ventas ese mes."),
    "shop": ("Media de unidades por producto de la tienda hace {k} "
             "mes(es); null si la tienda no tuvo ventas ese mes."),
    "cat": ("Media de unidades por par tienda-producto de la categoría "
            "principal hace {k} mes(es)."),
    "shopcat": ("Media de unidades por producto de la tienda en la "
                "categoría principal hace {k} mes(es); null si no hubo "
                "ventas de esa combinación ese mes."),
}

FEATURE_DESCRIPTIONS = {
    **{f"{base}_lag_{k}": LAG_TEXT[base].format(k=k)
       for base, lags in F.SELECTED_LAGS.items() for k in lags},
    "item_price_mean": ("Precio medio histórico del producto (ingresos / "
                        "unidades) en los meses anteriores; null si no "
                        "tiene ventas previas."),
    "months_since_last_sale": ("Meses desde la última venta del par "
                               "tienda-producto; null si el par nunca "
                               "vendió."),
    "item_age": ("Meses desde la primera venta del producto; 0 si es "
                 "nuevo."),
    "shop_age": "Meses desde la primera venta de la tienda; 0 si es nueva.",
    "month": ("Mes del año (1-12) del mes que se predice; 11 para "
              "noviembre de 2015 (mes 34)."),
    "shop_id": ("ID de la tienda, después de unificar las duplicadas "
                "(0→57, 1→58, 11→10)."),
    "item_category_id": "ID de la subcategoría del producto.",
}

SUBCATEGORY_ES = {
    0: "PC - Auriculares y diademas",
    1: "Accesorios - PS2",
    2: "Accesorios - PS3",
    3: "Accesorios - PS4",
    4: "Accesorios - PSP",
    5: "Accesorios - PSVita",
    6: "Accesorios - XBOX 360",
    7: "Accesorios - XBOX ONE",
    8: "Boletos (digital)",
    9: "Envío de productos",
    10: "Consolas - PS2",
    11: "Consolas - PS3",
    12: "Consolas - PS4",
    13: "Consolas - PSP",
    14: "Consolas - PSVita",
    15: "Consolas - XBOX 360",
    16: "Consolas - XBOX ONE",
    17: "Consolas - Otras",
    18: "Videojuegos - PS2",
    19: "Videojuegos - PS3",
    20: "Videojuegos - PS4",
    21: "Videojuegos - PSP",
    22: "Videojuegos - PSVita",
    23: "Videojuegos - XBOX 360",
    24: "Videojuegos - XBOX ONE",
    25: "Videojuegos - Accesorios para juegos",
    26: "Videojuegos Android - Digital",
    27: "Videojuegos MAC - Digital",
    28: "Videojuegos PC - Ediciones adicionales",
    29: "Videojuegos PC - Ediciones de colección",
    30: "Videojuegos PC - Ediciones estándar",
    31: "Videojuegos PC - Digital",
    32: "Tarjetas de pago (cine, música, juegos)",
    33: "Tarjetas de pago - Live!",
    34: "Tarjetas de pago - Live! (digital)",
    35: "Tarjetas de pago - PSN",
    36: "Tarjetas de pago - Windows (digital)",
    37: "Cine - Blu-Ray",
    38: "Cine - Blu-Ray 3D",
    39: "Cine - Blu-Ray 4K",
    40: "Cine - DVD",
    41: "Cine - Ediciones de colección",
    42: "Libros - Artbooks y enciclopedias",
    43: "Libros - Audiolibros",
    44: "Libros - Audiolibros (digital)",
    45: "Libros - Audiolibros 1C",
    46: "Libros - Negocios",
    47: "Libros - Cómics y manga",
    48: "Libros - Informática",
    49: "Libros - Materiales didácticos 1C",
    50: "Libros - Postales",
    51: "Libros - Divulgación",
    52: "Libros - Guías de viaje",
    53: "Libros - Ficción",
    54: "Libros - Digital",
    55: "Música - CD de producción local",
    56: "Música - CD de sello discográfico",
    57: "Música - MP3",
    58: "Música - Vinilo",
    59: "Música - Video musical",
    60: "Música - Ediciones de regalo",
    61: "Regalos - Artículos de marca",
    62: "Regalos - Gadgets, robots y deporte",
    63: "Regalos - Peluches",
    64: "Regalos - Juegos de mesa",
    65: "Regalos - Juegos de mesa (compactos)",
    66: "Regalos - Postales y calcomanías",
    67: "Regalos - Desarrollo infantil",
    68: "Regalos - Certificados y servicios",
    69: "Regalos - Souvenirs",
    70: "Regalos - Souvenirs (para colgar)",
    71: "Regalos - Bolsas, álbumes y mousepads",
    72: "Regalos - Figuras",
    73: "Software - 1C:Enterprise 8",
    74: "Software - MAC (digital)",
    75: "Software - Hogar y oficina",
    76: "Software - Hogar y oficina (digital)",
    77: "Software - Educativo",
    78: "Software - Educativo (digital)",
    79: "Servicio",
    80: "Servicio - Boletos",
    81: "Medios vírgenes (en eje)",
    82: "Medios vírgenes (por pieza)",
    83: "Baterías",
}


# ------------------------------------------------------------- utilidades
def check_file(path: Path) -> Path:
    """Verifica que un archivo exista.

    Args:
        path: Ruta del archivo.

    Returns:
        La misma ruta.

    Raises:
        FileNotFoundError: Si el archivo no existe.
    """
    if not path.exists():
        raise FileNotFoundError(f"No se encontró el archivo: {path}")
    return path


def to_json_value(value: Any) -> Any:
    """Convierte un valor de numpy o pandas a un tipo nativo para JSON.

    Args:
        value: Valor escalar.

    Returns:
        ``None`` para faltantes, ``int``, ``float`` redondeado, ``bool`` o
        el valor original.
    """
    if value is None or (np.ndim(value) == 0 and pd.isna(value)):
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return round(float(value), FLOAT_DECIMALS)
    return value


def write_json(data: Any, path: Path) -> None:
    """Guarda ``data`` como JSON UTF-8 con sangría.

    Args:
        data: Objeto serializable (los escalares de numpy se convierten).
        path: Ruta de destino.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2,
                  default=to_json_value)
        file.write("\n")


def write_parquet(frame: pd.DataFrame, path: Path) -> None:
    """Guarda un DataFrame en Parquet sin índice.

    Args:
        frame: Datos.
        path: Ruta de destino.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.reset_index(drop=True).to_parquet(path, index=False)


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    """Guarda un DataFrame en CSV UTF-8 sin índice.

    Args:
        frame: Datos.
        path: Ruta de destino.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8")


def month_start(block: pd.Series) -> pd.Series:
    """Fecha del primer día del mes de cada date_block_num.

    Args:
        block: Meses (0 = enero de 2013).

    Returns:
        Serie de fechas.
    """
    block = block.astype("int64")
    parts = pd.DataFrame({"year": 2013 + block // 12,
                          "month": block % 12 + 1, "day": 1})
    return pd.to_datetime(parts)


def describe(values: pd.Series | np.ndarray) -> dict[str, float]:
    """Resumen numérico de una serie.

    Args:
        values: Valores numéricos.

    Returns:
        Mínimo, percentiles 50, 90 y 99, máximo y media.
    """
    series = pd.Series(values, dtype="float64").dropna()
    return {
        "minimo": series.min(),
        "p50": series.quantile(0.50),
        "p90": series.quantile(0.90),
        "p99": series.quantile(0.99),
        "maximo": series.max(),
        "media": series.mean(),
    }


# ------------------------------------------------------------------ datos
def load_inputs() -> dict[str, pd.DataFrame]:
    """Carga los CSV de ``data/raw`` y las ventas enriquecidas del EDA.

    Returns:
        Diccionario con items, item_categories, shops, test y sales.
    """
    inputs = {name: pd.read_csv(check_file(RAW_DATA_DIR / f"{name}.csv"))
              for name in RAW_FILES}
    inputs["sales"] = pd.read_parquet(
        check_file(INTERIM_DATA_DIR / ENRICHED_SALES_FILE))
    return inputs


def build_frame(inputs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Construye el conjunto de variables de los meses 12-34.

    Args:
        inputs: Salida de :func:`load_inputs`.

    Returns:
        Resultado de ``features.build_feature_frame``.
    """
    return F.build_feature_frame(
        inputs["sales"], inputs["test"], inputs["items"],
        inputs["item_categories"], inputs["shops"],
        first_month=TRAIN_MONTHS[0])


def training_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Filas de los meses con los que se entrenó ``full_pipeline.pkl``.

    Args:
        frame: Conjunto de variables.

    Returns:
        Filas de los meses 12-33.
    """
    return frame[frame["date_block_num"].between(*TRAIN_MONTHS)]


# -------------------------------------------------------------------- API
def build_input_schema(train: pd.DataFrame) -> dict[str, Any]:
    """Describe las columnas de entrada de ``full_pipeline.pkl``.

    Args:
        train: Filas de entrenamiento (meses 12-33).

    Returns:
        Esquema con tipo, descripción, nulos y rango o valores válidos.
    """
    columns = []
    for name in F.MODEL_INPUT_FEATURES:
        values = train[name]
        entry = {
            "nombre": name,
            "tipo": "integer" if name in INTEGER_FEATURES else "number",
            "rol": ("categórica" if name in CATEGORICAL_FEATURES
                    else "numérica"),
            "descripcion": FEATURE_DESCRIPTIONS[name],
            "admite_null": bool(values.isna().any()),
            "porcentaje_null_entrenamiento": round(
                float(values.isna().mean()) * 100, 2),
        }
        if name in CATEGORICAL_FEATURES:
            entry["valores_validos"] = sorted(
                int(v) for v in values.dropna().unique())
        else:
            entry["minimo"] = values.min()
            entry["maximo"] = values.max()
        columns.append(entry)
    return {
        "modelo": PIPELINE_FILE,
        "descripcion": ("Columnas de entrada de full_pipeline.pkl, en el "
                        "orden de build_feature_frame. Rangos y valores "
                        "observados en los meses de entrenamiento."),
        "meses_entrenamiento": list(TRAIN_MONTHS),
        "mes_prediccion": F.TEST_BLOCK,
        "filas_entrenamiento": len(train),
        "orden_columnas": F.MODEL_INPUT_FEATURES,
        "columnas": columns,
    }


def build_training_categories(train: pd.DataFrame,
                              inputs: dict[str, pd.DataFrame],
                              predictions: np.ndarray) -> dict[str, Any]:
    """IDs y categorías vistos en entrenamiento y rango de la predicción.

    Args:
        train: Filas de entrenamiento (meses 12-33).
        inputs: Salida de :func:`load_inputs`.
        predictions: Predicciones del pipeline para el mes 34.

    Returns:
        Diccionario para las advertencias del log del API.
    """
    maps = F.mapper_dictionaries(inputs["item_categories"], inputs["shops"])
    shops = sorted(int(s) for s in train["shop_id"].unique())
    subcategories = sorted(int(c) for c in train["item_category_id"].unique())
    return {
        "meses_entrenamiento": list(TRAIN_MONTHS),
        "tiendas": shops,
        "tiendas_excluidas_del_entrenamiento": F.EXCLUDED_TRAINING_SHOPS,
        "unificacion_tiendas": {str(k): v
                                for k, v in F.SHOP_ID_MAP.items()},
        "subcategorias": subcategories,
        "categorias_principales": sorted(
            {maps["category_to_main"][c] for c in subcategories}),
        "ciudades": sorted({maps["shop_to_city"][s] for s in shops}),
        "tipos_tienda": sorted({maps["shop_to_type"][s] for s in shops}),
        "productos": sorted(int(i) for i in train["item_id"].unique()),
        "rango_prediccion": {
            "minimo": float(F.TARGET_CLIP[0]),
            "maximo": float(F.TARGET_CLIP[1]),
            "descripcion": ("El pipeline recorta la predicción a [0, 20] "
                            "(ClippedRegressor), igual que el objetivo."),
            "objetivo_entrenamiento": describe(train[F.TARGET]),
            "predicciones_mes_34": describe(predictions),
        },
    }


def feature_record(row: pd.Series) -> dict[str, Any]:
    """Convierte una fila en un registro JSON con las columnas del modelo.

    Args:
        row: Fila del conjunto de variables.

    Returns:
        Diccionario columna → valor (``None`` para nulos).
    """
    record = {}
    for name in F.MODEL_INPUT_FEATURES:
        value = to_json_value(row[name])
        if name in INTEGER_FEATURES and value is not None:
            value = int(value)
        record[name] = value
    return record


def pick_examples(test_rows: pd.DataFrame) -> pd.DataFrame:
    """Elige 3 pares reales del mes 34: dos completos y uno con nulos.

    Args:
        test_rows: Filas del mes 34.

    Returns:
        Tres filas; la última tiene al menos un nulo.
    """
    shuffled = test_rows.sample(frac=1, random_state=RANDOM_STATE)
    has_null = shuffled[F.MODEL_INPUT_FEATURES].isna().any(axis=1)
    complete = shuffled[~has_null & (shuffled["pair_lag_1"] > 0)].head(2)
    return pd.concat([complete, shuffled[has_null].head(1)])


def export_api(frame: pd.DataFrame, inputs: dict[str, pd.DataFrame],
               pipeline: Any) -> None:
    """Escribe los archivos de ``exports/api``.

    Args:
        frame: Conjunto de variables de los meses 12-34.
        inputs: Salida de :func:`load_inputs`.
        pipeline: ``full_pipeline.pkl`` cargado.
    """
    train = training_rows(frame)
    test_rows = frame[frame["date_block_num"] == F.TEST_BLOCK]
    predictions = pipeline.predict(test_rows[F.MODEL_INPUT_FEATURES])

    write_json(build_input_schema(train), API_DIR / "input_schema.json")
    write_json(build_training_categories(train, inputs, predictions),
               API_DIR / "training_categories.json")

    examples = [feature_record(row)
                for _, row in pick_examples(test_rows).iterrows()]
    write_json(examples[0], API_DIR / "example_one_row.json")
    write_json(examples, API_DIR / "example_multiple_rows.json")


# ---------------------------------------------------------------- web app
def category_catalog(item_categories: pd.DataFrame) -> pd.DataFrame:
    """Catálogo de categorías principales con ID, nombre original y español.

    Args:
        item_categories: ``item_categories.csv``.

    Returns:
        Columnas categoria_id, nombre_original y nombre_es.
    """
    prefix = (item_categories["item_category_name"].str.split(" - ")
              .str[0].str.strip())
    table = pd.DataFrame({
        "nombre_original": prefix,
        "nombre_es": F.item_category_table(item_categories)[
            "categoria_principal"],
    })
    grouped = (table.drop_duplicates()
               .groupby("nombre_es")["nombre_original"]
               .agg(lambda names: " | ".join(sorted(names)))
               .reset_index())
    grouped.insert(0, "categoria_id", range(len(grouped)))
    return grouped[["categoria_id", "nombre_original", "nombre_es"]]


def subcategory_catalog(item_categories: pd.DataFrame,
                        categories: pd.DataFrame) -> pd.DataFrame:
    """Catálogo de subcategorías con nombre original, español y categoría.

    Args:
        item_categories: ``item_categories.csv``.
        categories: Salida de :func:`category_catalog`.

    Returns:
        Una fila por item_category_id.
    """
    main = F.item_category_table(item_categories)
    table = pd.DataFrame({
        "item_category_id": item_categories["item_category_id"],
        "nombre_original": item_categories["item_category_name"],
        "nombre_es": item_categories["item_category_id"].map(SUBCATEGORY_ES),
        "categoria_es": main["categoria_principal"],
    })
    if table["nombre_es"].isna().any():
        raise ValueError("Hay subcategorías sin traducción al español")
    ids = categories.set_index("nombre_es")["categoria_id"]
    table.insert(3, "categoria_id", table["categoria_es"].map(ids))
    return table


def shop_catalog(shops: pd.DataFrame, item_categories: pd.DataFrame,
                 sales: pd.DataFrame) -> pd.DataFrame:
    """Catálogo de las 60 tiendas con ciudad, tipo y actividad.

    Las tiendas duplicadas 0, 1 y 11 se conservan con su ID unificado.

    Args:
        shops: ``shops.csv``.
        item_categories: ``item_categories.csv``.
        sales: Ventas enriquecidas (ya unificadas).

    Returns:
        Columnas shop_id, nombre_original, shop_id_unificado, ciudad,
        tipo_tienda y activa_oct_2015.
    """
    maps = F.mapper_dictionaries(item_categories, shops)
    unified = shops["shop_id"].replace(F.SHOP_ID_MAP)
    active = set(sales.loc[sales["date_block_num"] == OCTOBER_2015,
                           "shop_id"].unique())
    return pd.DataFrame({
        "shop_id": shops["shop_id"],
        "nombre_original": shops["shop_name"],
        "shop_id_unificado": unified,
        "ciudad": unified.map(maps["shop_to_city"]),
        "tipo_tienda": unified.map(maps["shop_to_type"]),
        "activa_oct_2015": shops["shop_id"].isin(active),
    })


def dashboard_monthly(sales: pd.DataFrame) -> pd.DataFrame:
    """Ventas agregadas por mes, tienda y subcategoría.

    Args:
        sales: Ventas enriquecidas.

    Returns:
        Unidades, ingresos y transacciones por grupo.
    """
    keys = ["date_block_num", "shop_id", "item_category_id"]
    monthly = sales.groupby(keys, as_index=False).agg(
        unidades=("item_cnt_day", "sum"),
        ingresos=("revenue", "sum"),
        transacciones=("item_cnt_day", "size"),
    )
    monthly.insert(1, "fecha", month_start(monthly["date_block_num"]))
    return monthly.astype({"unidades": "int32", "transacciones": "int32",
                           "ingresos": "float64"})


def dashboard_products(sales: pd.DataFrame) -> pd.DataFrame:
    """Ventas agregadas por mes, tienda y producto.

    Permite calcular los productos más vendidos con cualquier filtro de
    tienda, categoría o fechas.

    Args:
        sales: Ventas enriquecidas.

    Returns:
        Unidades e ingresos por mes, tienda y producto.
    """
    keys = ["date_block_num", "shop_id", "item_id"]
    products = sales.groupby(keys, as_index=False).agg(
        unidades=("item_cnt_day", "sum"),
        ingresos=("revenue", "sum"),
    )
    return products.astype({"unidades": "int32", "ingresos": "float32"})


def dashboard_top_products(sales: pd.DataFrame, items: pd.DataFrame,
                           subcategories: pd.DataFrame) -> pd.DataFrame:
    """Productos más vendidos (por unidades) de cada mes.

    Args:
        sales: Ventas enriquecidas.
        items: ``items.csv``.
        subcategories: Salida de :func:`subcategory_catalog`.

    Returns:
        Los ``TOP_PRODUCTS`` productos de cada mes con nombres originales
        y en español de su subcategoría y categoría.
    """
    keys = ["date_block_num", "item_id"]
    totals = sales.groupby(keys, as_index=False).agg(
        unidades=("item_cnt_day", "sum"),
        ingresos=("revenue", "sum"),
        transacciones=("item_cnt_day", "size"),
    )
    totals = totals.sort_values(
        ["date_block_num", "unidades", "ingresos"],
        ascending=[True, False, False])
    top = totals.groupby("date_block_num").head(TOP_PRODUCTS).copy()
    top["posicion"] = top.groupby("date_block_num").cumcount() + 1
    top = top.merge(items, on="item_id", how="left").merge(
        subcategories.rename(columns={
            "nombre_original": "subcategoria_original",
            "nombre_es": "subcategoria_es"}),
        on="item_category_id", how="left")
    top.insert(1, "fecha", month_start(top["date_block_num"]))
    columns = ["date_block_num", "fecha", "posicion", "item_id",
               "item_name", "item_category_id", "subcategoria_original",
               "subcategoria_es", "categoria_es", "unidades", "ingresos",
               "transacciones"]
    return top[columns].astype({"unidades": "int32",
                                "transacciones": "int32"})


def build_feature_store(inputs: dict[str, pd.DataFrame],
                        block: int = F.TEST_BLOCK) -> dict[str, pd.DataFrame]:
    """Construye las tablas ligeras para calcular las variables del mes.

    Replica las reglas de ``build_feature_frame`` con solo los meses que
    usan los lags de ``block``, de modo que la web app no necesita cargar
    sales_train.

    Args:
        inputs: Salida de :func:`load_inputs`.
        block: Mes que se predice.

    Returns:
        Diccionario nombre de archivo → tabla.
    """
    sales = inputs["sales"][inputs["sales"]["date_block_num"] < block]
    items = inputs["items"]
    grid = F.add_categorical_features(
        F.build_monthly_grid(sales), items, inputs["item_categories"],
        inputs["shops"])
    lag_months = {base: [block - k for k in lags]
                  for base, lags in F.SELECTED_LAGS.items()}

    pair_grid = grid[grid["date_block_num"].isin(lag_months["pair"])]
    store = {
        "ventas_pares": pair_grid.loc[pair_grid[F.TARGET] != 0,
                                      [*F.KEYS, F.TARGET]],
        "tiendas_activas": pair_grid[["date_block_num", "shop_id"]]
        .drop_duplicates(),
        "productos_activos": pair_grid[["date_block_num", "item_id"]]
        .drop_duplicates(),
    }
    for base, file_name in MEAN_FILES.items():
        means = F.monthly_mean_target(grid, F.LAG_GROUPS[base], base)
        store[file_name] = means[
            means["date_block_num"].isin(lag_months[base])]

    sold = sales[sales["item_cnt_day"] > 0]
    store["historial_pares"] = (
        sold.groupby(["shop_id", "item_id"])["date_block_num"].max()
        .rename("ultima_venta").reset_index())

    # Precio medio acumulado: mismas operaciones que add_history_features
    valid = sales[sales["item_price"] > 0]
    units = valid["item_cnt_day"].clip(lower=0)
    item_month = (valid.assign(revenue=valid["item_price"] * units,
                               units=units)
                  .groupby(["date_block_num", "item_id"], as_index=False)
                  [["revenue", "units"]].sum()
                  .sort_values("date_block_num"))
    cumulative = item_month.groupby("item_id")[["revenue", "units"]].cumsum()
    item_month[F.PRICE_FEATURE] = (cumulative["revenue"]
                                   / cumulative["units"].replace(0, np.nan))
    price_mean = (item_month.dropna(subset=[F.PRICE_FEATURE])
                  .groupby("item_id")[F.PRICE_FEATURE].last())

    categories = F.item_category_table(inputs["item_categories"])
    products = items[["item_id", "item_category_id"]].merge(
        categories, on="item_category_id", how="left")
    products["primera_venta"] = products["item_id"].map(
        sales.groupby("item_id")["date_block_num"].min()).astype("Int8")
    products[F.PRICE_FEATURE] = products["item_id"].map(price_mean)
    products["precio_mediano"] = products["item_id"].map(
        valid.groupby("item_id")["item_price"].median())
    store["productos"] = products

    store["tiendas"] = (sales.groupby("shop_id")["date_block_num"].min()
                        .rename("primera_venta").reset_index())
    return {name: table.reset_index(drop=True)
            for name, table in store.items()}


def feature_store_metadata(block: int = F.TEST_BLOCK) -> dict[str, Any]:
    """Describe los archivos del feature store y cómo se usan.

    Args:
        block: Mes que se predice.

    Returns:
        Metadatos para la web app.
    """
    lag_months = {base: {str(k): block - k for k in lags}
                  for base, lags in F.SELECTED_LAGS.items()}
    return {
        "mes_objetivo": block,
        "mes_del_anio": block % 12 + 1,
        "meses_por_lag": lag_months,
        "orden_columnas_modelo": F.MODEL_INPUT_FEATURES,
        "archivos": {
            "ventas_pares": ("item_cnt_month (recortado a [0, 20]) de los "
                             "pares con valor distinto de 0 en los meses "
                             "de pair_lag_*."),
            "tiendas_activas": "Tiendas con ventas en cada mes de pair_lag_*.",
            "productos_activos": ("Productos con ventas en cada mes de "
                                  "pair_lag_*."),
            "medias_producto": "Valor de item_lag_* por mes y producto.",
            "medias_tienda": "Valor de shop_lag_* por mes y tienda.",
            "medias_categoria": ("Valor de cat_lag_* por mes y categoría "
                                 "principal."),
            "medias_tienda_categoria": ("Valor de shopcat_lag_* por mes, "
                                        "tienda y categoría principal."),
            "historial_pares": ("Último mes con unidades > 0 de cada par "
                                "tienda-producto."),
            "productos": ("Subcategoría, categoría principal, primer mes "
                          "con ventas, item_price_mean y precio mediano "
                          "(referencia, no lo usa el modelo)."),
            "tiendas": "Primer mes con ventas de cada tienda.",
            "verificacion_pares": ("Muestra de 1,000 pares del mes objetivo "
                                   "con las variables de build_feature_frame "
                                   "(referencia para pruebas)."),
        },
        "reglas": {
            "pair_lag_k": ("Si la tienda está en tiendas_activas y el "
                           "producto en productos_activos del mes "
                           "objetivo - k: valor de ventas_pares o 0; si "
                           "no, null."),
            "item_lag_k / shop_lag_k / cat_lag_k / shopcat_lag_k": (
                "Valor de la tabla de medias en el mes objetivo - k; "
                "null si no existe."),
            "item_price_mean": "Valor de productos; null si no existe.",
            "months_since_last_sale": ("mes objetivo - ultima_venta; null "
                                       "si el par no está en "
                                       "historial_pares."),
            "item_age / shop_age": ("mes objetivo - primera_venta; 0 si no "
                                    "hay ventas previas."),
            "month": "Mes del año del mes objetivo.",
            "unificacion_tiendas": {str(k): v
                                    for k, v in F.SHOP_ID_MAP.items()},
        },
    }


def load_feature_store(path: Path = FEATURE_STORE_DIR
                       ) -> dict[str, pd.DataFrame]:
    """Lee las tablas Parquet del feature store.

    Args:
        path: Carpeta del feature store.

    Returns:
        Diccionario nombre de archivo → tabla.
    """
    return {file.stem: pd.read_parquet(file)
            for file in sorted(check_file(path).glob("*.parquet"))}


def features_from_store(store: dict[str, pd.DataFrame], pairs: pd.DataFrame,
                        block: int = F.TEST_BLOCK) -> pd.DataFrame:
    """Calcula las variables del modelo de pares tienda-producto.

    Args:
        store: Salida de :func:`build_feature_store` o
            :func:`load_feature_store`.
        pairs: Columnas shop_id e item_id.
        block: Mes que se predice (el del feature store).

    Returns:
        Las columnas de ``MODEL_INPUT_FEATURES`` en el orden del modelo.
    """
    frame = pairs[["shop_id", "item_id"]].reset_index(drop=True).astype(
        {"shop_id": "int8", "item_id": "int16"})
    frame.insert(0, "date_block_num", np.int8(block))
    frame["date_block_num"] = frame["date_block_num"].astype("int8")
    products = store["productos"].set_index("item_id")
    frame["item_category_id"] = frame["item_id"].map(
        products["item_category_id"])
    frame["categoria_principal"] = frame["item_id"].map(
        products["categoria_principal"])

    pair_keys = ["shop_id", "item_id"]
    for k in F.SELECTED_LAGS["pair"]:
        month = block - k
        sales = store["ventas_pares"]
        sales = sales[sales["date_block_num"] == month]
        value = frame[pair_keys].merge(sales[[*pair_keys, F.TARGET]],
                                       on=pair_keys, how="left")[F.TARGET]
        shops = store["tiendas_activas"]
        items = store["productos_activos"]
        in_grid = (
            frame["shop_id"].isin(
                shops.loc[shops["date_block_num"] == month, "shop_id"])
            & frame["item_id"].isin(
                items.loc[items["date_block_num"] == month, "item_id"]))
        frame[f"pair_lag_{k}"] = np.where(
            in_grid, value.fillna(0).to_numpy(), np.nan)

    for base, file_name in MEAN_FILES.items():
        frame = F.add_lag_features(frame, store[file_name], base,
                                   F.LAG_GROUPS[base],
                                   F.SELECTED_LAGS[base], prefix=base)

    frame[F.PRICE_FEATURE] = frame["item_id"].map(products[F.PRICE_FEATURE])
    last_sale = frame[pair_keys].merge(store["historial_pares"],
                                       on=pair_keys, how="left")
    frame[F.SINCE_FEATURE] = block - last_sale["ultima_venta"].to_numpy(
        dtype="float64", na_value=np.nan)

    first_shop = store["tiendas"].set_index("shop_id")["primera_venta"]
    for key, name, first in [("item_id", "item_age",
                              products["primera_venta"]),
                             ("shop_id", "shop_age", first_shop)]:
        age = block - frame[key].map(first).astype("float64")
        frame[name] = age.where(age >= 0).fillna(0).astype("int8")
    frame["month"] = np.int8(block % 12 + 1)

    frame[FLOAT_FEATURES] = frame[FLOAT_FEATURES].astype("float32")
    return frame[F.MODEL_INPUT_FEATURES]


def verification_pairs(frame: pd.DataFrame, n: int = N_VERIFY,
                       block: int = F.TEST_BLOCK) -> pd.DataFrame:
    """Muestra de pares del mes ``block`` con sus variables esperadas.

    Args:
        frame: Conjunto de variables de ``build_feature_frame``.
        n: Número de pares.
        block: Mes que se predice.

    Returns:
        shop_id, item_id y las columnas de ``MODEL_INPUT_FEATURES``.
    """
    sample = (frame[frame["date_block_num"] == block]
              .sample(n=n, random_state=RANDOM_STATE)
              .reset_index(drop=True))
    columns = ["item_id", *F.MODEL_INPUT_FEATURES]
    return sample[columns]


def verify_feature_store(store: dict[str, pd.DataFrame], frame: pd.DataFrame,
                         n: int = N_VERIFY,
                         block: int = F.TEST_BLOCK) -> dict[str, Any]:
    """Compara las variables del feature store con build_feature_frame.

    Args:
        store: Tablas del feature store.
        frame: Conjunto de variables de ``build_feature_frame``.
        n: Número de pares de test que se comparan.
        block: Mes que se predice.

    Returns:
        Resultado con las diferencias por variable y si todo coincide.
    """
    expected = verification_pairs(frame, n, block)
    computed = features_from_store(store, expected, block)
    differences, max_diff = {}, 0.0
    for name in F.MODEL_INPUT_FEATURES:
        left = expected[name].to_numpy(dtype="float64", na_value=np.nan)
        right = computed[name].to_numpy(dtype="float64", na_value=np.nan)
        both_nan = np.isnan(left) & np.isnan(right)
        close = np.isclose(left, right, rtol=0, atol=TOLERANCE)
        differences[name] = int((~(close | both_nan)).sum())
        finite = ~np.isnan(left) & ~np.isnan(right)
        if finite.any():
            max_diff = max(max_diff,
                           float(np.abs(left - right)[finite].max()))
    return {
        "pares_comparados": n,
        "mes": block,
        "variables": len(F.MODEL_INPUT_FEATURES),
        "tolerancia": TOLERANCE,
        "pares_con_algun_null": int(
            expected[F.MODEL_INPUT_FEATURES].isna().any(axis=1).sum()),
        "pares_sin_pair_lag_1": int(expected["pair_lag_1"].isna().sum()),
        "diferencia_absoluta_maxima": max_diff,
        "diferencias_por_variable": differences,
        "coinciden": all(count == 0 for count in differences.values()),
    }


def typical_values(train: pd.DataFrame,
                   inputs: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Mediana y rango observado de las numéricas y moda de las categóricas.

    Args:
        train: Filas de entrenamiento (meses 12-33).
        inputs: Salida de :func:`load_inputs`.

    Returns:
        Valores iniciales para los formularios de la web app.
    """
    maps = F.mapper_dictionaries(inputs["item_categories"], inputs["shops"])
    derived = pd.DataFrame({
        "categoria_principal": train["item_category_id"].map(
            maps["category_to_main"]),
        "ciudad": train["shop_id"].map(maps["shop_to_city"]),
        "tipo_tienda": train["shop_id"].map(maps["shop_to_type"]),
    })
    numeric = [c for c in F.MODEL_INPUT_FEATURES
               if c not in CATEGORICAL_FEATURES]
    return {
        "meses": list(TRAIN_MONTHS),
        "numericas_mediana": {c: train[c].median() for c in numeric},
        "rangos": {c: {"minimo": train[c].min(), "maximo": train[c].max(),
                       "p99": train[c].quantile(0.99)}
                   for c in numeric},
        "categoricas_moda": {
            **{c: int(train[c].mode().iloc[0])
               for c in CATEGORICAL_FEATURES},
            **{c: derived[c].mode().iloc[0] for c in derived.columns},
        },
    }


def export_webapp(frame: pd.DataFrame,
                  inputs: dict[str, pd.DataFrame]) -> None:
    """Escribe los archivos de ``exports/webapp``.

    Args:
        frame: Conjunto de variables de los meses 12-34.
        inputs: Salida de :func:`load_inputs`.
    """
    sales, items = inputs["sales"], inputs["items"]
    categories = category_catalog(inputs["item_categories"])
    subcategories = subcategory_catalog(inputs["item_categories"],
                                        categories)

    write_parquet(dashboard_monthly(sales),
                  DASHBOARD_DIR / "ventas_mensuales.parquet")
    write_parquet(dashboard_products(sales),
                  DASHBOARD_DIR / "ventas_productos.parquet")
    write_parquet(dashboard_top_products(sales, items, subcategories),
                  DASHBOARD_DIR / "top_productos_mensuales.parquet")

    write_csv(shop_catalog(inputs["shops"], inputs["item_categories"],
                           sales),
              CATALOGS_DIR / "tiendas.csv")
    write_csv(subcategories, CATALOGS_DIR / "subcategorias.csv")
    write_csv(categories, CATALOGS_DIR / "categorias.csv")
    write_csv(items[["item_id", "item_name", "item_category_id"]],
              CATALOGS_DIR / "productos.csv")

    for name, table in build_feature_store(inputs).items():
        write_parquet(table, FEATURE_STORE_DIR / f"{name}.parquet")
    write_json(feature_store_metadata(),
               FEATURE_STORE_DIR / "metadata.json")

    write_json(typical_values(training_rows(frame), inputs),
               WEBAPP_DIR / "valores_tipicos.json")


def report_sizes() -> pd.DataFrame:
    """Tamaño de cada archivo exportado.

    Returns:
        Tabla con ruta relativa y tamaño en KB.

    Raises:
        ValueError: Si ``exports/webapp`` pesa ``MAX_WEBAPP_MB`` o más.
    """
    files = sorted(p for p in EXPORTS_DIR.rglob("*") if p.is_file())
    sizes = pd.DataFrame({
        "archivo": [p.relative_to(EXPORTS_DIR).as_posix() for p in files],
        "kb": [round(p.stat().st_size / 1024, 1) for p in files],
    })
    webapp_mb = sizes.loc[sizes["archivo"].str.startswith("webapp/"),
                          "kb"].sum() / 1024
    if webapp_mb >= MAX_WEBAPP_MB:
        raise ValueError(f"exports/webapp pesa {webapp_mb:.1f} MB, por "
                         f"encima de {MAX_WEBAPP_MB} MB")
    return sizes


def main() -> None:
    """Genera todos los archivos de exportación y verifica el store."""
    if EXPORTS_DIR.exists():
        shutil.rmtree(EXPORTS_DIR)
    inputs = load_inputs()
    logger.info("Construyendo build_feature_frame (meses 12-34)...")
    frame = build_frame(inputs)
    pipeline = joblib.load(check_file(MODELS_DIR / PIPELINE_FILE))

    logger.info("Exportando insumos del API...")
    export_api(frame, inputs, pipeline)
    logger.info("Exportando insumos de la web app...")
    export_webapp(frame, inputs)

    logger.info("Verificando el feature store contra build_feature_frame...")
    result = verify_feature_store(load_feature_store(), frame)
    write_json(result, FEATURE_STORE_DIR / "verificacion.json")
    write_parquet(verification_pairs(frame),
                  FEATURE_STORE_DIR / "verificacion_pares.parquet")

    sizes = report_sizes()
    print(sizes.to_string(index=False))
    for root in ("api", "webapp"):
        total = sizes.loc[sizes["archivo"].str.startswith(f"{root}/"),
                          "kb"].sum()
        print(f"Total exports/{root}: {total / 1024:.2f} MB")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["coinciden"]:
        raise ValueError("El feature store no coincide con "
                         "build_feature_frame")
    logger.success("Exportación completa en exports/")


if __name__ == "__main__":
    main()
