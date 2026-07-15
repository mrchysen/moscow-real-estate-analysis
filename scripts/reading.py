import pandas as pd

def read_csv(path, print_cols=True, print_df=True) -> pd.DataFrame:
    """Читает CSV-файл в DataFrame, опционально печатая список колонок и первые строки.

    Args:
        path: Путь к CSV-файлу.
        print_cols: Если True, печатает список колонок через запятую.
        print_df: Если True, печатает первые строки датафрейма (df.head()).

    Returns:
        Загруженный DataFrame.
    """
    df = pd.read_csv(path)

    if print_cols:
        print(", ".join(df.columns.tolist()))

    if print_df:
        print(df.head())

    return df
