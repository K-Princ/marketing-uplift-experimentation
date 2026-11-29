
import numpy as np
import pytest

from uplift_marketing.modeling.t_learner import TLearner


@pytest.fixture
def training_data():
    rng = np.random.default_rng(42)

    X = rng.normal(size=(200, 5))

    treatment = np.array([1] * 100 + [0] * 100)

    y_treatment = (
        rng.random(100) < 0.30
    ).astype(int)

    y_control = (
        rng.random(100) < 0.10
    ).astype(int)

    y = np.concatenate([
        y_treatment,
        y_control,
    ])

    return X, treatment, y


def test_t_learner_fits_successfully(training_data):
    X, treatment, y = training_data

    model = TLearner()
    model.fit(X, treatment, y)

    assert model.is_fitted is True


def test_t_learner_predicts_potential_outcomes(training_data):
    X, treatment, y = training_data

    model = TLearner()
    model.fit(X, treatment, y)

    mu_1, mu_0 = model.predict_potential_outcomes(X[:20])

    assert len(mu_1) == 20
    assert len(mu_0) == 20

    assert np.all((mu_1 >= 0) & (mu_1 <= 1))
    assert np.all((mu_0 >= 0) & (mu_0 <= 1))


def test_t_learner_predicts_uplift(training_data):
    X, treatment, y = training_data

    model = TLearner()
    model.fit(X, treatment, y)

    uplift = model.predict_uplift(X[:20])

    assert len(uplift) == 20
    assert np.all(uplift >= -1)
    assert np.all(uplift <= 1)


def test_t_learner_rejects_invalid_treatment(training_data):
    X, treatment, y = training_data

    treatment[0] = 2

    model = TLearner()

    with pytest.raises(ValueError, match="Treatment must contain"):
        model.fit(X, treatment, y)


def test_t_learner_rejects_invalid_outcome(training_data):
    X, treatment, y = training_data

    y[0] = 2

    model = TLearner()

    with pytest.raises(ValueError, match="Outcome must contain"):
        model.fit(X, treatment, y)


def test_t_learner_rejects_mismatched_lengths(training_data):
    X, treatment, y = training_data

    model = TLearner()

    with pytest.raises(ValueError, match="equal lengths"):
        model.fit(X, treatment[:-1], y)


def test_t_learner_rejects_missing_treatment_group(training_data):
    X, treatment, y = training_data

    treatment[:] = 1

    model = TLearner()

    with pytest.raises(ValueError, match="control customers"):
        model.fit(X, treatment, y)


def test_t_learner_rejects_single_outcome_class():
    X = np.random.default_rng(42).normal(size=(100, 5))

    treatment = np.array([1] * 50 + [0] * 50)
    y = np.zeros(100, dtype=int)

    model = TLearner()

    with pytest.raises(ValueError, match="both outcome classes"):
        model.fit(X, treatment, y)


def test_t_learner_rejects_prediction_before_fit():
    model = TLearner()

    X = np.random.default_rng(42).normal(size=(10, 5))

    with pytest.raises(RuntimeError, match="must be fitted"):
        model.predict_uplift(X)
