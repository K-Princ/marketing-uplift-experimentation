
"""Tests for batch customer CSV validation."""

import sys
from io import StringIO
from pathlib import Path

import pandas as pd
import pytest


# Add the project root to Python's import path.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from app.streamlit_app import validate_batch_csv


FEATURE_COLUMNS = [
    "recency",
    "history",
    "mens",
    "womens",
    "newbie",
    "history_segment",
    "zip_code",
    "channel",
]


def make_valid_batch_data(n=3):
    """Create a valid batch customer DataFrame."""

    return pd.DataFrame(
        {
            "customer_id": [
                f"CUST{i + 1:03d}" for i in range(n)
            ],
            "recency": [2, 6, 3][:n],
            "history": [727.63, 807.45, 450.00][:n],
            "mens": [1, 0, 1][:n],
            "womens": [0, 1, 1][:n],
            "newbie": [1, 0, 0][:n],
            "history_segment": [
                "2) $100 - $200",
                "4) $350 - $500",
                "3) $200 - $350",
            ][:n],
            "zip_code": ["Urban", "Rural", "Urban"][:n],
            "channel": ["Web", "Phone", "Multichannel"][:n],
        }
    )


def test_valid_batch_csv_with_customer_ids():
    data = make_valid_batch_data()

    customer_ids, features = validate_batch_csv(data)

    assert customer_ids.tolist() == [
        "CUST001",
        "CUST002",
        "CUST003",
    ]

    assert list(features.columns) == FEATURE_COLUMNS
    assert features.shape == (3, 8)


def test_valid_batch_csv_without_customer_ids():
    data = make_valid_batch_data().drop(
        columns=["customer_id"]
    )

    customer_ids, features = validate_batch_csv(data)

    assert customer_ids.tolist() == [
        "Customer_1",
        "Customer_2",
        "Customer_3",
    ]

    assert features.shape == (3, 8)


def test_batch_csv_rejects_empty_dataframe():
    data = pd.DataFrame(columns=FEATURE_COLUMNS)

    with pytest.raises(
        ValueError,
        match="no customer records",
    ):
        validate_batch_csv(data)


def test_batch_csv_rejects_missing_columns():
    data = make_valid_batch_data().drop(
        columns=["history"]
    )

    with pytest.raises(
        ValueError,
        match="Missing required columns",
    ):
        validate_batch_csv(data)


def test_batch_csv_rejects_unexpected_columns():
    data = make_valid_batch_data()
    data["conversion"] = 1

    with pytest.raises(
        ValueError,
        match="Unexpected columns",
    ):
        validate_batch_csv(data)


def test_batch_csv_rejects_duplicate_column_names():
    data = make_valid_batch_data()

    data.columns = [
        "recency",
        "history",
        "mens",
        "womens",
        "newbie",
        "history_segment",
        "zip_code",
        "channel",
        "channel",
    ]

    with pytest.raises(
        ValueError,
        match="duplicate column names",
    ):
        validate_batch_csv(data)


def test_batch_csv_rejects_missing_customer_ids():
    data = make_valid_batch_data()
    data.loc[0, "customer_id"] = None

    with pytest.raises(
        ValueError,
        match="customer_id cannot contain missing values",
    ):
        validate_batch_csv(data)


def test_batch_csv_rejects_empty_customer_ids():
    data = make_valid_batch_data()
    data.loc[0, "customer_id"] = "   "

    with pytest.raises(
        ValueError,
        match="customer_id cannot contain empty values",
    ):
        validate_batch_csv(data)


def test_batch_csv_parses_quoted_category_values_with_commas():
    csv_content = """customer_id,recency,history,mens,womens,newbie,history_segment,zip_code,channel
CUST001,2,1200,1,0,0,"7) $1,000 +",Urban,Web
"""

    data = pd.read_csv(StringIO(csv_content))

    customer_ids, features = validate_batch_csv(data)

    assert customer_ids.tolist() == ["CUST001"]

    assert features.loc[0, "history_segment"] == "7) $1,000 +"

    assert features.shape == (1, 8)
