import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def train_models(df, test_size=0.2, seed=42, save_path=None):

    x = df[["Temp", "Pressure"]].values
    y = df["Result"].values

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, random_state=seed
    )

    knn = Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsRegressor(n_neighbors=10))
    ])

    svr = Pipeline([
        ("scaler", StandardScaler()),
        ("svr", SVR(kernel="rbf", C=10))
    ])

    nn = Pipeline([
        ("scaler", StandardScaler()),
        ("nn", MLPRegressor(
            hidden_layer_sizes=(16,),
            activation="relu",
            max_iter=500,
            random_state=seed
        ))
    ])

    models = {
        "LinearRegression": LinearRegression(),
        "RidgeRegression": Ridge(alpha=1.0),
        "KNN": knn,
        "DecisionTree": DecisionTreeRegressor(random_state=seed),
        "RandomForest": RandomForestRegressor(n_estimators=200, random_state=seed),
        "GradientBoosting": GradientBoostingRegressor(random_state=seed),
        "SVR_RBF": svr,
        "NeuralNet": nn
    }

    results = []
    trained = {}

    for name, model in models.items():
        model.fit(x_train, y_train)

        preds = model.predict(x_test)

        mse = mean_squared_error(y_test, preds)
        rmse = np.sqrt(mse)

        results.append({
            "Model": name,
            "RMSE": rmse,
            "MAE": mean_absolute_error(y_test, preds),
            "R2": r2_score(y_test, preds),
        })

        trained[name] = model

    results_df = pd.DataFrame(results).sort_values("RMSE")

    if save_path:
        results_df.to_csv(save_path, index=False)

    return results_df, trained
