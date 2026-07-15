from typing import Iterable

import numpy as np

NAME_WIDTH = 35


def print_pca_component(text: str, features: Iterable[str], weights: np.ndarray, print_first: int = 5) -> None:
    """Печатает заголовок и первые print_first пар признак/вес, отсортированные по убыванию веса."""
    print(text)

    top = sorted(zip(features, weights), key=lambda pair: pair[1], reverse=True)[:print_first]
    for name, weight in top:
        print(f'{name:<{NAME_WIDTH}s} {weight:.4f}')