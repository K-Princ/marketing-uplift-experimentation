
"""Automated tests for the FastAPI application."""

import pytest
from fastapi.testclient import TestClient

from uplift_marketing.api.main import app


@pytest.fixture(scope="module")
def client():
    """Start the API and load real model artifacts for testing."""

    with TestClient(app) as test_client:
        yield test_client


VALID_CUSTOMER = {
    "recency": 2,
    "history": 727.63,
    "mens": 1,
    "womens": 0,
    "newbie": 1,
    "history_segment": "2) $100 - $200",
    "zip_code": "Urban",
    "channel": "Web",
}


def test_health_endpoint(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "healthy",
        "model_loaded": True,
    }


def test_model_info_endpoint(client):
    response = client.get("/model-info")

    assert response.status_code == 200

    data = response.json()

    assert data["model_name"] == "RandomForestTLearner"
    assert data["training_rows"] == 42613
    assert data["outcome"] == "conversion"
    assert data["treatment_definition"]["treatment"] == "Mens E-Mail"
    assert data["treatment_definition"]["control"] == "No E-Mail"
    assert len(data["feature_columns"]) == 8
    assert data["transformed_feature_count"] == 18


def test_predict_endpoint_returns_valid_predictions(client):
    response = client.post(
        "/predict",
        json={"customers": [VALID_CUSTOMER]},
    )

    assert response.status_code == 200

    data = response.json()

    assert len(data["predictions"]) == 1

    prediction = data["predictions"][0]

    expected_keys = {
        "predicted_conversion_if_emailed",
        "predicted_conversion_if_not_emailed",
        "estimated_uplift",
        "experimental_recommendation",
    }

    assert set(prediction.keys()) == expected_keys

    assert 0 <= prediction["predicted_conversion_if_emailed"] <= 1
    assert 0 <= prediction["predicted_conversion_if_not_emailed"] <= 1

    expected_uplift = (
        prediction["predicted_conversion_if_emailed"]
        - prediction["predicted_conversion_if_not_emailed"]
    )

    assert prediction["estimated_uplift"] == pytest.approx(
        expected_uplift
    )


def test_predict_endpoint_supports_multiple_customers(client):
    second_customer = {
        **VALID_CUSTOMER,
        "recency": 6,
        "history": 807.45,
        "mens": 0,
        "womens": 1,
        "newbie": 0,
        "history_segment": "4) $350 - $500",
        "zip_code": "Rural",
        "channel": "Phone",
    }

    response = client.post(
        "/predict",
        json={
            "customers": [
                VALID_CUSTOMER,
                second_customer,
            ]
        },
    )

    assert response.status_code == 200
    assert len(response.json()["predictions"]) == 2


def test_predict_endpoint_rejects_missing_feature(client):
    invalid_customer = {
        key: value
        for key, value in VALID_CUSTOMER.items()
        if key != "channel"
    }

    response = client.post(
        "/predict",
        json={"customers": [invalid_customer]},
    )

    assert response.status_code == 422


def test_predict_endpoint_rejects_invalid_binary_feature(client):
    invalid_customer = {
        **VALID_CUSTOMER,
        "mens": 5,
    }

    response = client.post(
        "/predict",
        json={"customers": [invalid_customer]},
    )

    assert response.status_code == 422


def test_predict_endpoint_rejects_empty_customer_list(client):
    response = client.post(
        "/predict",
        json={"customers": []},
    )

    assert response.status_code == 422


def test_predict_endpoint_rejects_unexpected_feature(client):
    invalid_customer = {
        **VALID_CUSTOMER,
        "conversion": 1,
    }

    response = client.post(
        "/predict",
        json={"customers": [invalid_customer]},
    )

    assert response.status_code == 422


def test_predict_endpoint_rejects_negative_recency(client):
    invalid_customer = {
        **VALID_CUSTOMER,
        "recency": -1,
    }

    response = client.post(
        "/predict",
        json={"customers": [invalid_customer]},
    )

    assert response.status_code == 422
