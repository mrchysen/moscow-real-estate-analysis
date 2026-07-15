import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder

DROP_COLS = ['id', 'date_posted', 'district', 'metro_station', 'metro_line']

ORDINAL_COLS = ['renovation', 'metro_distance_type']
ORDINAL_CATEGORIES = [
    ['no_renovation', 'cosmetic', 'euro', 'designer'],  # renovation
    ['walk', 'transport'],                              # metro_distance_type
]

OHE_COLS = ['okrug', 'building_type', 'seller_type']


def preprocess(df: pd.DataFrame) -> tuple[pd.DataFrame, ColumnTransformer]:
    """Готовит датафрейм к кластеризации: чистит мусорные колонки и кодирует категориальные признаки.

    Args:
        df: Исходный датафрейм с колонкой has_balcony типа bool.

    Returns:
        Кортеж (X, preprocessor), где X - закодированная матрица признаков,
        а preprocessor - обученный ColumnTransformer (для инспекции имён колонок и т.п.).
    """
    df = df.copy()
    df['has_balcony'] = df['has_balcony'].astype(int)

    df_clean = df.drop(columns=DROP_COLS)

    numeric_cols = df_clean.select_dtypes(include=['int', 'float']).columns.tolist()

    preprocessor = ColumnTransformer(transformers=[
        ('num', 'passthrough', numeric_cols),
        ('ord', OrdinalEncoder(categories=ORDINAL_CATEGORIES), ORDINAL_COLS),
        ('ohe', OneHotEncoder(sparse_output=False, handle_unknown='ignore'), OHE_COLS),
    ])

    X = preprocessor.fit_transform(df_clean)

    return X, preprocessor
