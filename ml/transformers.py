from __future__ import annotations

import re
from typing import Dict, Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

NUMERIC_FEATURES = [
    "accommodates",
    "bathrooms",
    "host_response_rate",
    "latitude",
    "longitude",
    "number_of_reviews",
    "review_scores_rating",
    "bedrooms",
    "beds",
    "host_tenure",
    "days_since_last_review",
    "amenities_count",
    "neighbourhood_popularity",
]

CATEGORICAL_FEATURES = [
    "property_type",
    "room_type",
    "bed_type",
    "cancellation_policy",
    "cleaning_fee",
    "city",
    "host_has_profile_pic",
    "host_identity_verified",
    "instant_bookable",
    "zipcode",
]

MODEL_INPUT_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def _normalize_bool_tf(val: object, default: str = "f") -> str:
    if pd.isna(val):
        return default
    s = str(val).strip().lower()
    if s in {"t", "true", "1", "yes", "y"}:
        return "t"
    if s in {"f", "false", "0", "no", "n"}:
        return "f"
    return default


def _normalize_cleaning_fee(val: object) -> str:
    if pd.isna(val):
        return "False"
    s = str(val).strip().lower()
    if s in {"t", "true", "1", "yes", "y"}:
        return "True"
    return "False"


def _normalize_zipcode(val: object) -> str:
    if pd.isna(val):
        return "Unknown"
    s = str(val).strip()
    if not s or s.lower() in {"nan", "none", "unknown"}:
        return "Unknown"
    if re.fullmatch(r"\d+\.0+", s):
        return s.split(".")[0]
    return s


def _count_amenities(val: object) -> int:
    if pd.isna(val):
        return 0
    if isinstance(val, (int, float)):
        return int(val)
    s = str(val).strip()
    if not s or s == "{}":
        return 0
    items = [item.strip() for item in s.strip("{}").split(",") if item.strip()]
    return len(items)


class AirbnbFeatureEngineer(BaseEstimator, TransformerMixin):
    """Transforms raw Airbnb listing columns into model-ready numeric and categorical features."""

    def __init__(
        self,
        neighbourhood_popularity_map: Optional[Dict[str, float]] = None,
        default_neighbourhood_popularity: float = 0.0,
        reference_date: Optional[str] = None,
        review_score_median: float = 96.0,
    ) -> None:
        self.neighbourhood_popularity_map = neighbourhood_popularity_map
        self.default_neighbourhood_popularity = default_neighbourhood_popularity
        self.reference_date = reference_date
        self.review_score_median = review_score_median

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "AirbnbFeatureEngineer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        ref_dt = pd.to_datetime(self.reference_date) if self.reference_date else pd.Timestamp.today().normalize()
        pop_map = self.neighbourhood_popularity_map or {}

        # Numeric coercions
        for col in [
            "accommodates",
            "bathrooms",
            "host_response_rate",
            "latitude",
            "longitude",
            "number_of_reviews",
            "review_scores_rating",
            "bedrooms",
            "beds",
        ]:
            if col not in df.columns:
                df[col] = np.nan
            df[col] = pd.to_numeric(df[col], errors="coerce")

        # Review score rule from notebook: 0 when number_of_reviews == 0, else median
        no_reviews_mask = df["review_scores_rating"].isna() & (df["number_of_reviews"].fillna(0) == 0)
        df.loc[no_reviews_mask, "review_scores_rating"] = 0.0
        has_reviews_mask = df["review_scores_rating"].isna() & (df["number_of_reviews"].fillna(0) > 0)
        df.loc[has_reviews_mask, "review_scores_rating"] = self.review_score_median

        # Amenities count
        if "amenities_count" in df.columns and df["amenities_count"].notna().all():
            df["amenities_count"] = pd.to_numeric(df["amenities_count"], errors="coerce").fillna(0)
        elif "amenities" in df.columns:
            df["amenities_count"] = df["amenities"].apply(_count_amenities)
        else:
            df["amenities_count"] = 0

        # Host tenure (days)
        if "host_tenure" in df.columns and df["host_tenure"].notna().all():
            df["host_tenure"] = pd.to_numeric(df["host_tenure"], errors="coerce")
        elif "host_since" in df.columns:
            host_since = pd.to_datetime(df["host_since"], errors="coerce")
            df["host_tenure"] = (ref_dt - host_since).dt.days
        else:
            df["host_tenure"] = np.nan

        # Days since last review
        if "days_since_last_review" in df.columns and df["days_since_last_review"].notna().all():
            df["days_since_last_review"] = pd.to_numeric(df["days_since_last_review"], errors="coerce")
        elif "last_review" in df.columns:
            last_review = pd.to_datetime(df["last_review"], errors="coerce")
            df["days_since_last_review"] = (ref_dt - last_review).dt.days
        else:
            df["days_since_last_review"] = np.nan

        # Neighbourhood popularity
        if "neighbourhood_popularity" in df.columns and df["neighbourhood_popularity"].notna().all():
            df["neighbourhood_popularity"] = pd.to_numeric(df["neighbourhood_popularity"], errors="coerce")
        else:
            neigh = df.get("neighbourhood", pd.Series(["Unknown"] * len(df), index=df.index))
            neigh_clean = neigh.fillna("Unknown").astype(str).str.strip()
            df["neighbourhood_popularity"] = neigh_clean.map(pop_map).fillna(
                self.default_neighbourhood_popularity
            )

        # Categorical normalizations
        df["cleaning_fee"] = (
            df["cleaning_fee"].apply(_normalize_cleaning_fee)
            if "cleaning_fee" in df.columns
            else "False"
        )
        for tf_col in ["host_has_profile_pic", "host_identity_verified", "instant_bookable"]:
            df[tf_col] = (
                df[tf_col].apply(_normalize_bool_tf)
                if tf_col in df.columns
                else "f"
            )
        df["zipcode"] = (
            df["zipcode"].apply(_normalize_zipcode)
            if "zipcode" in df.columns
            else "Unknown"
        )

        for cat_col in ["property_type", "room_type", "bed_type", "cancellation_policy", "city"]:
            if cat_col not in df.columns:
                df[cat_col] = "Unknown"
            df[cat_col] = df[cat_col].fillna("Unknown").astype(str).str.strip()
            df.loc[df[cat_col] == "", cat_col] = "Unknown"

        return df[MODEL_INPUT_COLUMNS]
