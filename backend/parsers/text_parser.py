from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple

KEY_ALIASES: Dict[str, str] = {
    "property_type": "property_type",
    "property type": "property_type",
    "property": "property_type",
    "type": "property_type",
    "room_type": "room_type",
    "room type": "room_type",
    "room": "room_type",
    "amenities": "amenities",
    "amenity": "amenities",
    "amenities_count": "amenities_count",
    "accommodates": "accommodates",
    "guests": "accommodates",
    "max guests": "accommodates",
    "bathrooms": "bathrooms",
    "bathroom": "bathrooms",
    "baths": "bathrooms",
    "bath": "bathrooms",
    "bed_type": "bed_type",
    "bed type": "bed_type",
    "cancellation_policy": "cancellation_policy",
    "cancellation policy": "cancellation_policy",
    "cancellation": "cancellation_policy",
    "cleaning_fee": "cleaning_fee",
    "cleaning fee": "cleaning_fee",
    "city": "city",
    "location": "city",
    "host_has_profile_pic": "host_has_profile_pic",
    "host has profile pic": "host_has_profile_pic",
    "profile pic": "host_has_profile_pic",
    "host_identity_verified": "host_identity_verified",
    "host identity verified": "host_identity_verified",
    "identity verified": "host_identity_verified",
    "host_response_rate": "host_response_rate",
    "host response rate": "host_response_rate",
    "response rate": "host_response_rate",
    "host_since": "host_since",
    "host since": "host_since",
    "instant_bookable": "instant_bookable",
    "instant bookable": "instant_bookable",
    "last_review": "last_review",
    "last review": "last_review",
    "latitude": "latitude",
    "lat": "latitude",
    "longitude": "longitude",
    "lon": "longitude",
    "lng": "longitude",
    "neighbourhood": "neighbourhood",
    "neighborhood": "neighbourhood",
    "number_of_reviews": "number_of_reviews",
    "number of reviews": "number_of_reviews",
    "reviews": "number_of_reviews",
    "review_scores_rating": "review_scores_rating",
    "review scores rating": "review_scores_rating",
    "review score": "review_scores_rating",
    "rating": "review_scores_rating",
    "zipcode": "zipcode",
    "zip code": "zipcode",
    "zip": "zipcode",
    "postal code": "zipcode",
    "bedrooms": "bedrooms",
    "bedroom": "bedrooms",
    "beds": "beds",
    "bed": "beds",
}

CITY_SYNONYMS: Dict[str, str] = {
    "new york": "NYC",
    "new york city": "NYC",
    "nyc": "NYC",
    "manhattan": "NYC",
    "brooklyn": "NYC",
    "los angeles": "LA",
    "la": "LA",
    "san francisco": "SF",
    "sf": "SF",
    "washington": "DC",
    "washington dc": "DC",
    "dc": "DC",
    "chicago": "Chicago",
    "boston": "Boston",
}

ROOM_TYPES = ["Entire home/apt", "Private room", "Shared room"]
PROPERTY_TYPES = [
    "Apartment",
    "House",
    "Condominium",
    "Loft",
    "Townhouse",
    "Hostel",
    "Guest suite",
    "Guesthouse",
    "Bed & Breakfast",
    "Bungalow",
    "Villa",
    "Dorm",
    "Cabin",
    "Camper/RV",
    "Boat",
]
BED_TYPES = ["Real Bed", "Futon", "Pull-out Sofa", "Airbed", "Couch"]
CANCELLATION_POLICIES = ["strict", "moderate", "flexible", "super_strict_30", "super_strict_60"]

KNOWN_AMENITIES = [
    "wifi",
    "wireless internet",
    "internet",
    "kitchen",
    "air conditioning",
    "ac",
    "heating",
    "tv",
    "washer",
    "dryer",
    "free parking",
    "parking",
    "elevator",
    "gym",
    "pool",
    "hot tub",
    "breakfast",
    "pets allowed",
    "family/kid friendly",
    "smoke detector",
    "carbon monoxide detector",
    "essentials",
    "shampoo",
    "hair dryer",
    "iron",
    "laptop friendly workspace",
    "workspace",
]


def _parse_bool(val: str) -> bool:
    return val.strip().lower() in {"true", "t", "yes", "y", "1", "included", "required"}


def _parse_number(val: str) -> float | None:
    cleaned = val.strip().replace("%", "").replace(",", "")
    m = re.search(r"-?\d+(?:\.\d+)?", cleaned)
    if not m:
        return None
    return float(m.group(0))


def parse_listing_text(text: str, metadata: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str], List[str]]:
    """
    Extract structured Airbnb listing features from raw or key-value text.
    Returns (features_dict, extracted_keys, imputed_keys).
    """
    extracted: Dict[str, Any] = {}

    # Pass 1: Key-Value extraction (lines like "Key: Value" or "Key = Value")
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        match = re.match(r"^([A-Za-z0-9_ /()-]{2,40})\s*[:=]\s*(.+)$", line)
        if not match:
            continue
        raw_key = match.group(1).strip().lower()
        raw_val = match.group(2).strip()
        canonical = KEY_ALIASES.get(raw_key)
        if not canonical or not raw_val:
            continue

        if canonical in {
            "accommodates",
            "bathrooms",
            "bedrooms",
            "beds",
            "number_of_reviews",
            "review_scores_rating",
            "latitude",
            "longitude",
            "amenities_count",
        }:
            num = _parse_number(raw_val)
            if num is not None:
                extracted[canonical] = int(num) if canonical in {"accommodates", "bedrooms", "beds", "number_of_reviews", "amenities_count"} else num
        elif canonical == "host_response_rate":
            num = _parse_number(raw_val)
            if num is not None:
                extracted[canonical] = num / 100.0 if ("%" in raw_val or num > 1.0) else num
        elif canonical == "cleaning_fee":
            extracted[canonical] = _parse_bool(raw_val)
        elif canonical in {"host_has_profile_pic", "host_identity_verified", "instant_bookable"}:
            extracted[canonical] = "t" if _parse_bool(raw_val) else "f"
        elif canonical == "city":
            extracted[canonical] = CITY_SYNONYMS.get(raw_val.lower(), raw_val)
        else:
            extracted[canonical] = raw_val

    # Pass 2: Natural language heuristics for any missing fields
    lower = text.lower()

    if "city" not in extracted:
        for alias, city_code in CITY_SYNONYMS.items():
            if re.search(rf"\b{re.escape(alias)}\b", lower):
                extracted["city"] = city_code
                break

    if "room_type" not in extracted:
        for rt in ROOM_TYPES:
            if rt.lower() in lower:
                extracted["room_type"] = rt
                break
        else:
            if "entire" in lower:
                extracted["room_type"] = "Entire home/apt"
            elif "private" in lower:
                extracted["room_type"] = "Private room"
            elif "shared" in lower:
                extracted["room_type"] = "Shared room"

    if "property_type" not in extracted:
        for pt in PROPERTY_TYPES:
            if re.search(rf"\b{re.escape(pt.lower())}\b", lower):
                extracted["property_type"] = pt
                break

    if "bed_type" not in extracted:
        for bt in BED_TYPES:
            if bt.lower() in lower:
                extracted["bed_type"] = bt
                break

    if "cancellation_policy" not in extracted:
        for cp in CANCELLATION_POLICIES:
            if cp in lower:
                extracted["cancellation_policy"] = cp
                break

    if "accommodates" not in extracted:
        m = re.search(r"(?:accommodates|sleeps|for)\s+(\d+)\s*(?:guests?|people)?", lower) or re.search(r"(\d+)\s+guests?", lower)
        if m:
            extracted["accommodates"] = int(m.group(1))

    if "bedrooms" not in extracted:
        m = re.search(r"(\d+)\s*(?:bedrooms?|br\b)", lower)
        if m:
            extracted["bedrooms"] = int(m.group(1))

    if "bathrooms" not in extracted:
        m = re.search(r"(\d+(?:\.\d+)?)\s*(?:bathrooms?|baths?|ba\b)", lower)
        if m:
            extracted["bathrooms"] = float(m.group(1))

    if "beds" not in extracted:
        m = re.search(r"(\d+)\s*(?:beds?)\b", lower)
        if m:
            extracted["beds"] = int(m.group(1))

    if "review_scores_rating" not in extracted:
        m = re.search(r"(?:rating|score)\s*(?:of|:)?\s*(\d{2,3}(?:\.\d+)?)", lower)
        if m:
            extracted["review_scores_rating"] = float(m.group(1))

    if "number_of_reviews" not in extracted:
        m = re.search(r"(\d+)\s+reviews?\b", lower)
        if m:
            extracted["number_of_reviews"] = int(m.group(1))

    if "zipcode" not in extracted:
        m = re.search(r"\b(\d{5})\b", text)
        if m:
            extracted["zipcode"] = m.group(1)

    if "cleaning_fee" not in extracted and "cleaning fee" in lower:
        extracted["cleaning_fee"] = "no cleaning fee" not in lower and "without cleaning fee" not in lower

    if "instant_bookable" not in extracted and "instant book" in lower:
        extracted["instant_bookable"] = "f" if "not instant" in lower else "t"

    if "amenities" not in extracted and "amenities_count" not in extracted:
        found_amenities = [am for am in KNOWN_AMENITIES if re.search(rf"\b{re.escape(am)}\b", lower)]
        if found_amenities:
            extracted["amenities"] = "{" + ",".join(found_amenities) + "}"

    recognized_keys = sorted(extracted.keys())

    # Apply defaults / medians for missing fields
    medians = metadata.get("numeric_medians", {})
    city_geo = metadata.get("city_geo", {})

    city = extracted.get("city", "NYC")
    geo_defaults = city_geo.get(city, {"latitude": 40.7128, "longitude": -74.006, "zipcode": "10001"})

    defaults: Dict[str, Any] = {
        "property_type": "Apartment",
        "room_type": "Entire home/apt",
        "amenities": "{Wireless Internet,Kitchen,Heating,Essentials}",
        "accommodates": int(round(medians.get("accommodates", 2))),
        "bathrooms": medians.get("bathrooms", 1.0),
        "bed_type": "Real Bed",
        "cancellation_policy": "moderate",
        "cleaning_fee": True,
        "city": city,
        "host_has_profile_pic": "t",
        "host_identity_verified": "t",
        "host_response_rate": medians.get("host_response_rate", 1.0),
        "host_since": "2018-01-01",
        "instant_bookable": "f",
        "last_review": "2023-01-01",
        "latitude": geo_defaults["latitude"],
        "longitude": geo_defaults["longitude"],
        "neighbourhood": "Unknown",
        "number_of_reviews": int(round(medians.get("number_of_reviews", 6))),
        "review_scores_rating": medians.get("review_scores_rating", 96.0),
        "zipcode": geo_defaults["zipcode"],
        "bedrooms": int(round(medians.get("bedrooms", 1))),
        "beds": int(round(medians.get("beds", 1))),
    }

    final_features: Dict[str, Any] = {}
    imputed_keys: List[str] = []
    for key, default_val in defaults.items():
        if key in extracted:
            final_features[key] = extracted[key]
        else:
            final_features[key] = default_val
            if key not in {"host_since", "last_review"}:
                imputed_keys.append(key)

    if "amenities_count" in extracted:
        final_features["amenities_count"] = extracted["amenities_count"]

    return final_features, recognized_keys, imputed_keys
