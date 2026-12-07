from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class TextPredictRequest(BaseModel):
    text: str = Field(..., min_length=3, description="Raw listing description or key-value text")


class FormPredictRequest(BaseModel):
    property_type: str = "Apartment"
    room_type: str = "Entire home/apt"
    amenities: str = "{Wireless Internet,Kitchen,Heating,Essentials}"
    accommodates: int = 2
    bathrooms: float = 1.0
    bed_type: str = "Real Bed"
    cancellation_policy: str = "moderate"
    cleaning_fee: bool = True
    city: str = "NYC"
    host_has_profile_pic: str = "t"
    host_identity_verified: str = "t"
    host_response_rate: float = 1.0
    host_since: str = "2018-01-01"
    instant_bookable: str = "f"
    last_review: str = "2023-01-01"
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    neighbourhood: str = "Unknown"
    number_of_reviews: int = 10
    review_scores_rating: float = 96.0
    zipcode: Optional[str] = None
    bedrooms: int = 1
    beds: int = 1


class PredictionResponse(BaseModel):
    predicted_price: float
    log_price: float
    source_type: str
    features_used: Dict[str, Any]
    recognized_fields: List[str]
    imputed_fields: List[str]
    extracted_text_preview: Optional[str] = None
