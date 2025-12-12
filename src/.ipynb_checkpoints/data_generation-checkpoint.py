import numpy as np
import pandas as pd

def generate_data(n=10_000, seed=42):
    np.random.seed(seed)

    surface = np.random.randint(30, 300, n)
    pieces = np.array([max(1, min(10, int(s / 25))) for s in surface])
    age = np.random.randint(0, 80, n)
    quartier = np.random.choice([1, 2, 3], size=n, p=[0.5, 0.3, 0.2])
    garage = np.array([
        1 if (s > 120 and np.random.rand() < 0.8) or (q == 3 and np.random.rand() < 0.7) else 0
        for s, q in zip(surface, quartier)
    ])
    balcon = np.array([
        1 if np.random.rand() < (0.2 + 0.3 * (q - 1)) else 0
        for q in quartier
    ])

    prix = (
        surface * np.random.uniform(1800, 3000) * (quartier / 2) +
        pieces * 8000 +
        garage * 15000 +
        balcon * 8000 -
        age * 700 +
        np.random.normal(0, 20000, n)
    )

    df = pd.DataFrame({
        "surface": surface,
        "pieces": pieces,
        "age": age,
        "quartier": quartier,
        "garage": garage,
        "balcon": balcon,
        "prix": prix
    })
    return df
