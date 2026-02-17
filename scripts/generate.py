import cantera as ct
import numpy as np
import pandas as pd

def generate_data(
    n_samples=1000,
    seed=42,
    temp_range=(600,900),
    pressure_range=(50,300),
    composition="N2:0.25, H2:0.75",
    save_path=None
):
    np.random.seed(seed)
    gas = ct.Solution("gri30.yaml")

    rows = []

    for _ in range(n_samples):
        t = np.random.uniform(*temp_range)
        p = np.random.uniform(*pressure_range)

        gas.TP = t, p * ct.one_atm
        gas.X = composition
        gas.equilibrate("TP")

        nh3 = gas["NH3"].X[0]
        rows.append([t, p, nh3])

    df = pd.DataFrame(rows, columns=["Temp", "Pressure", "Result"])

    if save_path:
        df.to_csv(save_path, index=False)

    return df
