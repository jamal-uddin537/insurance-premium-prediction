"""Strict JSON contracts. income_lpa means INR lakh per year (100,000 INR)."""
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

Category = Literal["Low", "Medium", "High"]


class Applicant(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False,
                              json_schema_extra={"examples": [{"age": 35, "weight": 72.0,
                                  "height": 1.75, "income_lpa": 12.0, "smoker": False,
                                  "city": "Pune", "occupation": "private_job"}]})
    age: Annotated[int, Field(strict=True, ge=18, le=80)]
    weight: Annotated[float, Field(strict=True, ge=30, le=200, description="Kilograms")]
    height: Annotated[float, Field(strict=True, ge=1.3, le=2.1, description="Meters")]
    income_lpa: Annotated[float, Field(strict=True, ge=0, le=150, description="Annual income in INR lakh; 1 lakh = 100,000 INR")]
    smoker: Annotated[bool, Field(strict=True)]
    city: Annotated[str, Field(min_length=1, max_length=100)]
    occupation: Literal["private_job", "government_job", "business_owner", "freelancer",
                        "student", "retired", "unemployed"]


class Probabilities(BaseModel):
    Low: Annotated[float, Field(ge=0, le=1)]
    Medium: Annotated[float, Field(ge=0, le=1)]
    High: Annotated[float, Field(ge=0, le=1)]


class Prediction(BaseModel):
    predicted_category: Category
    probabilities: Probabilities
    model_version: str
    dataset_kind: Literal["synthetic_demonstration"]
    warning: str


class Health(BaseModel):
    status: Literal["healthy", "unavailable"]
    model_loaded: bool
    model_version: str | None


class ModelInfo(BaseModel):
    model_version: str
    estimator: str
    dataset_kind: Literal["synthetic_demonstration"]
    input_features: list[str]
    classes: list[str]
    selection_metric: str
    test_metrics: dict[str, float]
    feature_rules_version: str
    limitation: str
