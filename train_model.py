from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "modelo_arr_delay_nyc_flights.joblib"
DATASET_URL = "https://raw.githubusercontent.com/byuidatascience/data4python4ds/master/data-raw/flights/flights.csv"

FEATURES = ["dep_delay", "month", "day", "carrier", "dest", "distance"]
TARGET = "arr_delay"


def main():
    df = pd.read_csv(DATASET_URL)
    df_clean = df.dropna(subset=[TARGET]).copy()
    df_model = df_clean.sample(n=25000, random_state=42).copy()

    x = df_model[FEATURES].copy()
    y = df_model[TARGET].copy()

    numeric_with_nulls = ["dep_delay"]
    numeric_without_nulls = ["month", "day", "distance"]
    categorical_features = ["carrier", "dest"]

    preprocessor = ColumnTransformer(
        [
            (
                "num_con_nulos",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_with_nulls,
            ),
            ("num_sin_nulos", StandardScaler(), numeric_without_nulls),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_features,
            ),
        ]
    )

    model = TransformedTargetRegressor(
        regressor=MLPRegressor(
            hidden_layer_sizes=(96, 48),
            activation="relu",
            learning_rate_init=0.001,
            alpha=0.0005,
            max_iter=220,
            early_stopping=True,
            random_state=42,
        ),
        transformer=StandardScaler(),
    )

    pipeline = Pipeline(
        [
            ("preprocesamiento", preprocessor),
            ("modelo", model),
        ]
    )

    kfold = KFold(n_splits=7, shuffle=True, random_state=42)
    results = cross_validate(
        pipeline,
        x,
        y,
        cv=kfold,
        scoring={"r2": "r2", "mae": "neg_mean_absolute_error"},
        n_jobs=1,
    )

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.20,
        random_state=42,
    )

    pipeline.fit(x_train, y_train)
    predictions = pipeline.predict(x_test)

    print(f"R2 validacion cruzada: {results['test_r2'].mean():.4f}")
    print(f"MAE validacion cruzada: {-results['test_mae'].mean():.4f}")
    print(f"R2 test: {r2_score(y_test, predictions):.4f}")
    print(f"MAE test: {mean_absolute_error(y_test, predictions):.4f}")

    pipeline.fit(x, y)
    joblib.dump(pipeline, MODEL_PATH, compress=3)
    print(f"Modelo guardado en: {MODEL_PATH}")


if __name__ == "__main__":
    main()
