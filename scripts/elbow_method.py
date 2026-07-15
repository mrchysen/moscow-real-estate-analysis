import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

def elbow(X: np.ndarray, max_k: int = 10, random_state: int = 42) -> list[float]:
    """Считает inertia KMeans для k от 1 до max_k, строит график метода локтя и возвращает список inertia."""
    k_range = range(1, max_k + 1)
    inertias = [
        KMeans(n_clusters=k, random_state=random_state, n_init=10).fit(X).inertia_
        for k in k_range
    ]

    plt.figure(figsize=(8, 5))
    plt.plot(k_range, inertias, 'bo-')
    plt.xlabel('Количество кластеров (k)')
    plt.ylabel('Inertia')
    plt.title('Метод локтя')
    plt.grid(True, alpha=0.3)
    plt.show()

    return inertias

def recommend_clusters(inertias: list[float], threshold: float = 0.05) -> int:
    """Находит первое k, после которого относительное падение inertia становится меньше threshold."""
    print(inertias)
    print([abs(inertias[i] - inertias[i + 1]) / inertias[i] for i in range(len(inertias) - 1)])

    for i in range(len(inertias) - 1):
        # Если относительная разница между двумя меньше граничного (5%)
        if abs(inertias[i] - inertias[i + 1]) / inertias[i] < threshold:
            return i + 1

    return len(inertias)
    