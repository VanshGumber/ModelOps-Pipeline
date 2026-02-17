import numpy as np

def topsis(df, weights, impacts):
    if df.shape[1] < 3:
        raise ValueError("Need at least 3 columns")

    data = df.iloc[:, 1:].astype(float)

    if len(weights) != data.shape[1] or len(impacts) != data.shape[1]:
        raise ValueError("Weights/impacts mismatch")

    weights = np.array(weights)

    norm = data / np.sqrt((data**2).sum())

    norm = norm * weights

    ideal_best = []
    ideal_worst = []

    for i, imp in enumerate(impacts):
        if imp == "+":
            ideal_best.append(norm.iloc[:, i].max())
            ideal_worst.append(norm.iloc[:, i].min())
        else:
            ideal_best.append(norm.iloc[:, i].min())
            ideal_worst.append(norm.iloc[:, i].max())

    ideal_best = np.array(ideal_best)
    ideal_worst = np.array(ideal_worst)

    s_plus = np.sqrt(((norm - ideal_best)**2).sum(axis=1))
    s_minus = np.sqrt(((norm - ideal_worst)**2).sum(axis=1))

    score = s_minus / (s_plus + s_minus)

    df = df.copy()
    df["Topsis Score"] = score
    df["Rank"] = score.rank(ascending=False, method="max").astype(int)

    return df
