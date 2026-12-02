
"""FastAPI application for the marketing uplift model."""

from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from uplift_marketing.modeling.predict_uplift import (
    load_inference_artifacts,
    predict_customer_uplift,
)


artifacts = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model artifacts once when the API starts."""

    global artifacts

    try:
        artifacts = load_inference_artifacts()
    except Exception as exc:
        raise RuntimeError(
            f"Could not load model artifacts: {exc}"
        ) from exc

    yield

    artifacts = None


app = FastAPI(
    title="Marketing Uplift Prediction API",
    description=(
        "API for estimating incremental conversion uplift "
        "from marketing email treatment."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


class CustomerFeatures(BaseModel):
    """Input schema for one customer."""

    model_config = ConfigDict(extra="forbid")

    recency: float = Field(ge=0)
    history: float = Field(ge=0)
    mens: int = Field(ge=0, le=1)
    womens: int = Field(ge=0, le=1)
    newbie: int = Field(ge=0, le=1)
    history_segment: str = Field(min_length=1)
    zip_code: str = Field(min_length=1)
    channel: str = Field(min_length=1)


class PredictionRequest(BaseModel):
    """Request schema for multiple customer predictions."""

    customers: list[CustomerFeatures] = Field(min_length=1)


class CustomerPrediction(BaseModel):
    """Prediction response for one customer."""

    predicted_conversion_if_emailed: float
    predicted_conversion_if_not_emailed: float
    estimated_uplift: float
    experimental_recommendation: str


class PredictionResponse(BaseModel):
    """Response schema for the prediction endpoint."""

    predictions: list[CustomerPrediction]


@app.get("/health")
def health_check():
    """Report whether the model is loaded."""

    return {
        "status": "healthy" if artifacts is not None else "not_ready",
        "model_loaded": artifacts is not None,
    }


@app.get("/model-info")
def model_info():
    """Return model metadata without exposing model internals."""

    if artifacts is None:
        raise HTTPException(
            status_code=503,
            detail="Model artifacts are not loaded.",
        )

    metadata = artifacts["metadata"]

    return {
        "model_name": metadata["model_name"],
        "training_rows": metadata["training_rows"],
        "outcome": metadata["outcome"],
        "treatment_definition": metadata["treatment_definition"],
        "feature_columns": metadata["feature_columns"],
        "transformed_feature_count": metadata[
            "transformed_feature_count"
        ],
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    """Generate uplift predictions for submitted customers."""

    if artifacts is None:
        raise HTTPException(
            status_code=503,
            detail="Model artifacts are not loaded.",
        )

    try:
        customers = pd.DataFrame(
            [customer.model_dump() for customer in request.customers]
        )

        results = predict_customer_uplift(customers, artifacts)

        return {
            "predictions": results.to_dict(orient="records")
        }

    except (ValueError, TypeError) as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Prediction failed due to an internal error.",
        ) from exc
