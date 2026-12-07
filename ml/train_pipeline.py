from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from ml.transformers import (
    CATEGORICAL_FEATURES,
    MODEL_INPUT_COLUMNS,
    NUMERIC_FEATURES,
    AirbnbFeatureEngineer,
    _normalize_zipcode,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "Airbnb_data.xlsx"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"


def train_and_export() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Loading dataset from {DATA_PATH} ...")
    df = pd.read_excel(DATA_PATH)
    print(f"Loaded {len(df)} rows and {len(df.columns)} columns.")

    # Match notebook filtering: drop missing host_since and log_price
    df["host_since"] = pd.to_datetime(df["host_since"], errors="coerce")
    df = df.dropna(subset=["host_since", "log_price"]).copy()

    y = df["log_price"].astype(float)
    X = df.drop(columns=["log_price"])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Compute training-set reference statistics (no leakage)
    ref_date = pd.Timestamp.today().normalize().strftime("%Y-%m-%d")
    review_score_median = float(
        X_train.loc[X_train["number_of_reviews"] > 0, "review_scores_rating"].median()
    )

    train_neigh = X_train["neighbourhood"].fillna("Unknown").astype(str).str.strip()
    pop_series = (
        X_train.assign(_neigh=train_neigh)
        .groupby("_neigh")["number_of_reviews"]
        .sum()
    )
    neighbourhood_popularity_map = {str(k): float(v) for k, v in pop_series.items()}
    default_neighbourhood_popularity = float(pop_series.median()) if len(pop_series) else 0.0

    feature_engineer = AirbnbFeatureEngineer(
        neighbourhood_popularity_map=neighbourhood_popularity_map,
        default_neighbourhood_popularity=default_neighbourhood_popularity,
        reference_date=ref_date,
        review_score_median=review_score_median,
    )

    numeric_transformer = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median"))]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
            (
                "encoder",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )

    model = RandomForestRegressor(
        n_estimators=200,
        criterion="squared_error",
        random_state=94,
        n_jobs=-1,
    )

    pipeline = Pipeline(
        steps=[
            ("feature_engineer", feature_engineer),
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )

    print("Training RandomForestRegressor pipeline...")
    pipeline.fit(X_train, y_train)

    print("Evaluating on test set...")
    y_pred = pipeline.predict(X_test)
    mse = float(mean_squared_error(y_test, y_pred))
    mae = float(mean_absolute_error(y_test, y_pred))
    r2 = float(r2_score(y_test, y_pred))
    print(f"Test MSE: {mse:.4f} | MAE: {mae:.4f} | R2: {r2:.4f}")

    # Extract feature importances
    importances = pipeline.named_steps["model"].feature_importances_
    feat_imp = sorted(
        [
            {"feature": name, "importance": round(float(imp), 4)}
            for name, imp in zip(MODEL_INPUT_COLUMNS, importances)
        ],
        key=lambda x: x["importance"],
        reverse=True,
    )

    # Compute clean defaults for UI & parsers
    engineered_train = feature_engineer.transform(X_train)
    numeric_medians = {
        col: round(float(engineered_train[col].median()), 4)
        for col in NUMERIC_FEATURES
    }
    categorical_options = {
        col: sorted(
            [
                str(v)
                for v in engineered_train[col].dropna().unique().tolist()
                if str(v) != "Unknown"
            ]
        )[:50]
        for col in ["property_type", "room_type", "bed_type", "cancellation_policy", "city"]
    }

    # City -> representative lat/lon/zipcode for quick fallback when user only specifies city
    city_geo = {}
    for city_name, grp in X_train.groupby("city"):
        if pd.isna(city_name):
            continue
        zip_mode = grp["zipcode"].dropna().apply(_normalize_zipcode)
        top_zip = str(zip_mode.mode().iloc[0]) if len(zip_mode) else "Unknown"
        city_geo[str(city_name).strip()] = {
            "latitude": round(float(grp["latitude"].median()), 5),
            "longitude": round(float(grp["longitude"].median()), 5),
            "zipcode": top_zip,
        }

    metadata = {
        "metrics": {
            "mse": round(mse, 4),
            "mae": round(mae, 4),
            "r2": round(r2, 4),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
        },
        "feature_importances": feat_imp[:12],
        "numeric_medians": numeric_medians,
        "categorical_options": categorical_options,
        "city_geo": city_geo,
        "top_neighbourhoods": sorted(
            neighbourhood_popularity_map.keys(),
            key=lambda k: neighbourhood_popularity_map[k],
            reverse=True,
        )[:40],
    }

    pipeline_path = ARTIFACTS_DIR / "airbnb_pipeline.joblib"
    metadata_path = ARTIFACTS_DIR / "metadata.json"

    joblib.dump(pipeline, pipeline_path, compress=3)
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"Saved pipeline to {pipeline_path}")
    print(f"Saved metadata to {metadata_path}")


if __name__ == "__main__":
    train_and_export()
