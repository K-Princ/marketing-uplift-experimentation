
import numpy as np
import pytest

from uplift_marketing.modeling.rf_t_learner import (
    RandomForestTLearner,
)


@pytest.fixture
def training_data():
    rng = np.random.default_rng(42)

    X = rng.normal(size=(200, 5))
    treatment = np.array([0, 1] * 100)

    # Generate binary outcomes with both classes in each group.
    probabilities = 1 / (
        1 + np.exp(-(
            X[:, 0]
            + 0.5 * X[:, 1] * treatment
        ))
    )

    y = rng.binomial(1, probabilities)

    return X, treatment, y


@pytest.fixture
def fitted_model(training_data):
    X, treatment, y = training_data

    model = RandomForestTLearner(
        model_params={
            "n_estimators": 50,
            "min_samples_leaf": 5,
            "random_state": 42,
            "n_jobs": 1,
        }
    )

    model.fit(X, treatment, y)

    return model


def test_model_initially_not_fitted():
    model = RandomForestTLearner()

    assert model.is_fitted is False


def test_fit_returns_model(training_data):
    X, treatment, y = training_data

    model = RandomForestTLearner(
        model_params={
            "n_estimators": 20,
            "min_samples_leaf": 5,
            "random_state": 42,
            "n_jobs": 1,
        }
    )

    result = model.fit(X, treatment, y)

    assert result is model
    assert model.is_fitted is True


def test_both_models_are_fitted(fitted_model):
    assert fitted_model.treatment_model is not None
    assert fitted_model.control_model is not None


def test_predict_potential_outcomes_shape(
    fitted_model,
    training_data,
):
    X, _, _ = training_data

    mu1, mu0 = fitted_model.predict_potential_outcomes(X)

    assert mu1.shape == (len(X),)
    assert mu0.shape == (len(X),)


def test_predicted_probabilities_are_valid(
    fitted_model,
    training_data,
):
    X, _, _ = training_data

    mu1, mu0 = fitted_model.predict_potential_outcomes(X)

    assert np.isfinite(mu1).all()
    assert np.isfinite(mu0).all()

    assert ((mu1 >= 0) & (mu1 <= 1)).all()
    assert ((mu0 >= 0) & (mu0 <= 1)).all()


def test_predict_uplift_shape(fitted_model, training_data):
    X, _, _ = training_data

    uplift = fitted_model.predict_uplift(X)

    assert uplift.shape == (len(X),)


def test_predict_uplift_matches_potential_outcomes(
    fitted_model,
    training_data,
):
    X, _, _ = training_data

    mu1, mu0 = fitted_model.predict_potential_outcomes(X)
    uplift = fitted_model.predict_uplift(X)

    np.testing.assert_allclose(uplift, mu1 - mu0)


def test_prediction_before_fit_raises_error():
    model = RandomForestTLearner()

    with pytest.raises(RuntimeError, match="fitted"):
        model.predict_uplift(np.zeros((5, 5)))


def test_rejects_mismatched_lengths():
    model = RandomForestTLearner()

    with pytest.raises(ValueError, match="equal lengths"):
        model.fit(
            np.zeros((10, 5)),
            np.array([0, 1] * 4),
            np.array([0, 1] * 5),
        )


def test_rejects_invalid_treatment():
    model = RandomForestTLearner()

    with pytest.raises(ValueError, match="Treatment"):
        model.fit(
            np.zeros((10, 5)),
            np.array([0, 1, 2, 0, 1, 0, 1, 0, 1, 0]),
            np.array([0, 1] * 5),
        )


def test_rejects_invalid_outcome():
    model = RandomForestTLearner()

    with pytest.raises(ValueError, match="Outcome"):
        model.fit(
            np.zeros((10, 5)),
            np.array([0, 1] * 5),
            np.array([0, 1, 2, 0, 1, 0, 1, 0, 1, 0]),
        )


def test_rejects_non_finite_features():
    model = RandomForestTLearner()

    X = np.zeros((10, 5))
    X[0, 0] = np.nan

    with pytest.raises(ValueError, match="finite"):
        model.fit(
            X,
            np.array([0, 1] * 5),
            np.array([0, 1] * 5),
        )


def test_rejects_missing_treatment_group():
    model = RandomForestTLearner()

    with pytest.raises(ValueError, match="Both treatment and control"):
        model.fit(
            np.zeros((10, 5)),
            np.ones(10),
            np.array([0, 1] * 5),
        )


def test_rejects_single_outcome_class_in_treatment():
    model = RandomForestTLearner()

    treatment = np.array([1] * 10 + [0] * 10)
    y = np.array([0] * 10 + [0, 1] * 5)

    with pytest.raises(ValueError, match="Treatment group"):
        model.fit(
            np.zeros((20, 5)),
            treatment,
            y,
        )


def test_rejects_single_outcome_class_in_control():
    model = RandomForestTLearner()

    treatment = np.array([1] * 10 + [0] * 10)
    y = np.array([0, 1] * 5 + [0] * 10)

    with pytest.raises(ValueError, match="Control group"):
        model.fit(
            np.zeros((20, 5)),
            treatment,
            y,
        )


def test_reproducible_predictions(training_data):
    X, treatment, y = training_data

    params = {
        "n_estimators": 30,
        "min_samples_leaf": 5,
        "random_state": 42,
        "n_jobs": 1,
    }

    first_model = RandomForestTLearner(params)
    second_model = RandomForestTLearner(params)

    first_model.fit(X, treatment, y)
    second_model.fit(X, treatment, y)

    first_predictions = first_model.predict_uplift(X)
    second_predictions = second_model.predict_uplift(X)

    np.testing.assert_allclose(
        first_predictions,
        second_predictions,
    )
