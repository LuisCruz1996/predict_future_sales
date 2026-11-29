"""Construcción de la grilla mensual y de variables para el pronóstico de item_cnt_month.

Funciones compartidas por los notebooks 02 a 05. Regla contra la fuga de información: toda variable
temporal de una fila del mes ``m`` se calcula solo con meses estrictamente anteriores a ``m``.
"""

from __future__ import annotations

import calendar
from collections.abc import Iterable

import numpy as np
import pandas as pd

KEYS = ["date_block_num", "shop_id", "item_id"]
TARGET = "item_cnt_month"
TARGET_CLIP = (0, 20)
TEST_BLOCK = 34

# Decisiones del EDA (notebook 01, secciones 4 y 5)
SHOP_ID_MAP = {0: 57, 1: 58, 11: 10}

CATEGORY_TRANSLATION = {
    "Игры": "Videojuegos",
    "Игры PC": "Videojuegos",
    "Игры Android": "Videojuegos",
    "Игры MAC": "Videojuegos",
    "Кино": "Cine",
    "Музыка": "Música",
    "Книги": "Libros",
    "Подарки": "Regalos",
    "Программы": "Software",
    "Аксессуары": "Accesorios",
    "PC": "Accesorios",
    "Игровые консоли": "Consolas",
    "Карты оплаты": "Tarjetas de pago",
    "Карты оплаты (Кино, Музыка, Игры)": "Tarjetas de pago",
}

CITY_TRANSLITERATION = {
    "Адыгея": "Adygeya", "Балашиха": "Balashikha", "Волжский": "Volzhsky", "Вологда": "Vologda",
    "Воронеж": "Voronezh", "Жуковский": "Zhukovsky", "Казань": "Kazan", "Калуга": "Kaluga",
    "Коломна": "Kolomna", "Красноярск": "Krasnoyarsk", "Курск": "Kursk", "Москва": "Moskva",
    "Мытищи": "Mytishchi", "Н.Новгород": "Nizhny Novgorod", "Новосибирск": "Novosibirsk",
    "Омск": "Omsk", "РостовНаДону": "Rostov-na-Donu", "СПб": "Sankt-Peterburg", "Самара": "Samara",
    "Сергиев": "Sergiyev Posad", "Сургут": "Surgut", "Томск": "Tomsk", "Тюмень": "Tyumen",
    "Уфа": "Ufa", "Химки": "Khimki", "Чехов": "Chekhov", "Якутск": "Yakutsk",
    "Ярославль": "Yaroslavl",
}
NON_PHYSICAL_SHOPS = {"Интернет-магазин", "Цифровой", "Выездная"}


# ---------------------------------------------------------------------------------------------- mapeos
def item_category_table(item_categories: pd.DataFrame) -> pd.DataFrame:
    """Devuelve item_category_id con su categoría principal traducida (los prefijos raros pasan a Otros)."""
    prefix = item_categories["item_category_name"].str.split(" - ").str[0].str.strip()
    return pd.DataFrame({
        "item_category_id": item_categories["item_category_id"],
        "categoria_principal": prefix.map(CATEGORY_TRANSLATION).fillna("Otros"),
    })


def shop_table(shops: pd.DataFrame) -> pd.DataFrame:
    """Devuelve shop_id con ciudad transliterada y tipo de tienda, sin los IDs duplicados del EDA."""
    first_word = shops["shop_name"].str.replace("!", "").str.split().str[0]
    non_physical = first_word.isin(NON_PHYSICAL_SHOPS)
    table = pd.DataFrame({
        "shop_id": shops["shop_id"],
        "ciudad": np.where(non_physical, "Online/Otros", first_word.map(CITY_TRANSLITERATION)),
        "tipo_tienda": np.where(non_physical, "Online/Otros", "Física"),
    })
    if table["ciudad"].isna().any():
        raise ValueError("Hay tiendas sin transliteración de ciudad")
    return table[~table["shop_id"].isin(SHOP_ID_MAP)].reset_index(drop=True)


def unify_shops(frame: pd.DataFrame) -> pd.DataFrame:
    """Aplica la unificación de tiendas duplicadas {0→57, 1→58, 11→10}."""
    frame = frame.copy()
    frame["shop_id"] = frame["shop_id"].replace(SHOP_ID_MAP).astype("int8")
    return frame


# ----------------------------------------------------------------------------------------------- grilla
def build_monthly_grid(sales: pd.DataFrame, clip: tuple[int, int] | None = TARGET_CLIP) -> pd.DataFrame:
    """Construye la grilla mensual tienda-producto con el objetivo item_cnt_month.

    Para cada mes incluye todas las combinaciones de tiendas y productos con ventas en ese mes; los pares
    sin ventas reciben 0. El objetivo es la suma de item_cnt_day por mes, tienda y producto, recortada a
    ``clip`` (``None`` para no recortar).
    """
    grid = pd.concat(
        [
            pd.MultiIndex.from_product(
                [[block], frame["shop_id"].unique(), frame["item_id"].unique()], names=KEYS
            ).to_frame(index=False)
            for block, frame in sales.groupby("date_block_num")
        ],
        ignore_index=True,
    )
    monthly = sales.groupby(KEYS, as_index=False)["item_cnt_day"].sum().rename(
        columns={"item_cnt_day": TARGET}
    )
    grid = grid.merge(monthly, on=KEYS, how="left")
    grid[TARGET] = grid[TARGET].fillna(0)
    if clip is not None:
        grid[TARGET] = grid[TARGET].clip(*clip)
    return grid.astype({"date_block_num": "int8", "shop_id": "int8", "item_id": "int16",
                        TARGET: "float32"}).sort_values(KEYS, ignore_index=True)


def append_test_month(grid: pd.DataFrame, test: pd.DataFrame, block: int = TEST_BLOCK) -> pd.DataFrame:
    """Añade los pares de test.csv como mes ``block`` con objetivo desconocido (NaN)."""
    test_rows = test[["shop_id", "item_id"]].assign(date_block_num=block)[KEYS]
    test_rows = test_rows.astype({"date_block_num": "int8", "shop_id": "int8", "item_id": "int16"})
    test_rows[TARGET] = np.nan
    return pd.concat([grid, test_rows], ignore_index=True)


# ------------------------------------------------------------------------------------------------- lags
def monthly_mean_target(grid: pd.DataFrame, group_cols: list[str], name: str) -> pd.DataFrame:
    """Media mensual del objetivo por grupo (por ejemplo, por producto o por tienda-categoría)."""
    observed = grid[grid[TARGET].notna()]
    return observed.groupby(["date_block_num", *group_cols], as_index=False, observed=True)[TARGET].mean() \
        .rename(columns={TARGET: name})


def add_lag_features(frame: pd.DataFrame, source: pd.DataFrame, value_col: str, keys: list[str],
                     lags: Iterable[int], prefix: str | None = None) -> pd.DataFrame:
    """Añade ``value_col`` desplazado ``k`` meses para cada ``k`` en ``lags``.

    ``source`` tiene date_block_num, ``keys`` y ``value_col``. La fila del mes ``m`` recibe el valor del
    mes ``m - k``; si el grupo no existía en ese mes, queda NaN.
    """
    prefix = prefix or value_col
    base = source[["date_block_num", *keys, value_col]]
    for lag in lags:
        shifted = base.assign(date_block_num=(base["date_block_num"] + lag).astype("int8"))
        shifted = shifted.rename(columns={value_col: f"{prefix}_lag_{lag}"})
        frame = frame.merge(shifted, on=["date_block_num", *keys], how="left")
    return frame


def add_previous_value(frame: pd.DataFrame, events: pd.DataFrame, by: list[str], value_col: str,
                       name: str) -> pd.DataFrame:
    """Añade el último valor de ``value_col`` registrado en un mes estrictamente anterior al de la fila.

    ``events`` tiene date_block_num, ``by`` y ``value_col``. Se usa para variables que miran el historial
    completo sin fuga de información, como el mes de la última venta o el precio acumulado.
    """
    left = frame.reset_index().sort_values("date_block_num")
    right = events[["date_block_num", *by, value_col]].rename(columns={value_col: name})
    right = right.sort_values("date_block_num")
    merged = pd.merge_asof(left, right, on="date_block_num", by=by, allow_exact_matches=False,
                           direction="backward")
    return merged.set_index("index").sort_index().rename_axis(None)


# ------------------------------------------------------------------------------------ variables extra
def days_in_month(block: pd.Series) -> pd.Series:
    """Número de días del mes correspondiente a cada date_block_num (0 = enero de 2013)."""
    block = block.astype("int64")
    years = 2013 + block // 12
    months = block % 12 + 1
    return pd.Series([calendar.monthrange(int(y), int(m))[1] for y, m in zip(years, months)],
                     index=block.index, dtype="int8")


def add_calendar_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Añade el mes del año y el número de días del mes."""
    frame = frame.copy()
    frame["month"] = (frame["date_block_num"] % 12 + 1).astype("int8")
    frame["days_in_month"] = days_in_month(frame["date_block_num"])
    return frame


def add_age_features(frame: pd.DataFrame, sales: pd.DataFrame) -> pd.DataFrame:
    """Añade la antigüedad (meses desde la primera venta) del producto y de la tienda.

    La primera venta de un producto que aparece en el mes ``m`` es siempre de un mes ≤ ``m``; los
    productos o tiendas sin ventas previas (por ejemplo, lanzamientos del mes de test) reciben 0.
    """
    frame = frame.copy()
    for key, name in [("item_id", "item_age"), ("shop_id", "shop_age")]:
        first = sales.groupby(key)["date_block_num"].min()
        age = frame["date_block_num"] - frame[key].map(first)
        frame[name] = age.where(age >= 0).fillna(0).astype("int8")
    return frame


def add_history_features(frame: pd.DataFrame, sales: pd.DataFrame) -> pd.DataFrame:
    """Añade meses desde la última venta del par y precio medio histórico del producto.

    Ambas variables usan solo meses estrictamente anteriores al de la fila. Quedan NaN cuando no hay
    historial (par que nunca vendió o producto nuevo).
    """
    pair_months = sales[sales["item_cnt_day"] > 0][KEYS].drop_duplicates()
    pair_months = pair_months.assign(last_sale_block=pair_months["date_block_num"])
    frame = add_previous_value(frame, pair_months, ["shop_id", "item_id"], "last_sale_block",
                               "last_sale_block")
    frame["months_since_last_sale"] = frame["date_block_num"] - frame["last_sale_block"]
    frame = frame.drop(columns="last_sale_block")

    valid = sales[sales["item_price"] > 0]
    item_month = valid.assign(revenue=valid["item_price"] * valid["item_cnt_day"].clip(lower=0),
                              units=valid["item_cnt_day"].clip(lower=0)) \
        .groupby(["date_block_num", "item_id"], as_index=False)[["revenue", "units"]].sum()
    item_month = item_month.sort_values("date_block_num")
    cumulative = item_month.groupby("item_id")[["revenue", "units"]].cumsum()
    item_month["item_price_mean"] = cumulative["revenue"] / cumulative["units"].replace(0, np.nan)
    return add_previous_value(frame, item_month.dropna(subset=["item_price_mean"]), ["item_id"],
                              "item_price_mean", "item_price_mean")


def add_categorical_features(frame: pd.DataFrame, items: pd.DataFrame, item_categories: pd.DataFrame,
                             shops: pd.DataFrame) -> pd.DataFrame:
    """Añade item_category_id, categoria_principal, ciudad y tipo_tienda."""
    item_info = items[["item_id", "item_category_id"]].merge(item_category_table(item_categories),
                                                             on="item_category_id")
    frame = frame.merge(item_info, on="item_id", how="left")
    return frame.merge(shop_table(shops), on="shop_id", how="left")


# ------------------------------------------------------------------- conjunto de variables (notebook 02)
SELECTED_LAGS = {"pair": [1, 2, 3, 6, 12], "item": [1, 2, 3], "shop": [1, 12], "cat": [1, 12],
                 "shopcat": [1, 12]}
LAG_GROUPS = {"pair": ["shop_id", "item_id"], "item": ["item_id"], "shop": ["shop_id"],
              "cat": ["categoria_principal"], "shopcat": ["shop_id", "categoria_principal"]}
LAG_FEATURES = [f"{base}_lag_{lag}" for base, lags in SELECTED_LAGS.items() for lag in lags]
PRICE_FEATURE = "item_price_mean"
SINCE_FEATURE = "months_since_last_sale"
PASSTHROUGH_FEATURES = ["item_age", "shop_age", "month"]
ONEHOT_FEATURES = ["tipo_tienda", "categoria_principal"]
TARGET_ENCODED_FEATURES = ["shop_id", "item_category_id", "ciudad"]
MODEL_INPUT_FEATURES = (LAG_FEATURES + [PRICE_FEATURE, SINCE_FEATURE] + PASSTHROUGH_FEATURES
                        + ["shop_id", "item_category_id"])
EXCLUDED_TRAINING_SHOPS = [9, 20]


def mapper_dictionaries(item_categories: pd.DataFrame, shops: pd.DataFrame) -> dict[str, dict]:
    """Diccionarios del EDA para el Mapper: tienda → ciudad y tipo_tienda, subcategoría → categoría."""
    shop_info = shop_table(shops).set_index("shop_id")
    category_info = item_category_table(item_categories).set_index("item_category_id")
    return {
        "shop_unification": dict(SHOP_ID_MAP),
        "shop_to_city": shop_info["ciudad"].to_dict(),
        "shop_to_type": shop_info["tipo_tienda"].to_dict(),
        "category_to_main": category_info["categoria_principal"].to_dict(),
    }


def build_feature_frame(sales: pd.DataFrame, test: pd.DataFrame, items: pd.DataFrame,
                        item_categories: pd.DataFrame, shops: pd.DataFrame, first_month: int = 12,
                        exclude_shops: Iterable[int] = EXCLUDED_TRAINING_SHOPS) -> pd.DataFrame:
    """Construye el conjunto de variables de los meses ``first_month``–34 con las decisiones del notebook 02.

    Incluye la grilla con el objetivo recortado, los lags elegidos, el historial (meses desde la última
    venta, precio medio), la antigüedad, el mes del año y las categóricas. Las tiendas de evento 9 y 20 se
    excluyen. Todas las variables temporales usan solo meses anteriores al de cada fila.
    """
    grid = build_monthly_grid(sales)
    full = add_categorical_features(append_test_month(grid, test), items, item_categories, shops)
    frame = full[(full["date_block_num"] >= first_month) & ~full["shop_id"].isin(list(exclude_shops))]
    frame = frame[["date_block_num", "shop_id", "item_id", TARGET, "item_category_id", "categoria_principal"]]

    for base, lags in SELECTED_LAGS.items():
        group_cols = LAG_GROUPS[base]
        if base == "pair":
            source, value_col = full[["date_block_num", *group_cols, TARGET]], TARGET
        else:
            source, value_col = monthly_mean_target(full, group_cols, base), base
        frame = add_lag_features(frame, source, value_col, group_cols, lags, prefix=base)

    frame = add_history_features(add_calendar_features(add_age_features(frame, sales)), sales)
    frame = frame.drop(columns=["days_in_month", "categoria_principal"])
    float_cols = LAG_FEATURES + [PRICE_FEATURE, SINCE_FEATURE]
    frame[float_cols] = frame[float_cols].astype("float32")
    return frame.sort_values(KEYS, ignore_index=True)
