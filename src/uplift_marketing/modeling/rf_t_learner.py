
import numpy as np
from sklearn.ensemble import RandomForestClassifier


class RandomForestTLearner:
    """
    T-Learner using separate Random Forest classifiers
    for treatment and control groups.
    """

    def __init__(self, model_params=None):
        self.model_params = model_params or {
            "n_estimators": 300,
            "min_samples_leaf": 20,
            "max_features": "sqrt",
            "random_state": 42,
            "n_jobs": -1,
        }

        self.treatment_model = RandomForestClassifier(
            **self.model_params
        )

        self.control_model = RandomForestClassifier(
            **self.model_params
        )

        self.is_fitted = False

    def fit(self, X, treatment, y):
        X = np.asarray(X)
        treatment = np.asarray(treatment)
        y = np.asarray(y)

        if X.ndim != 2:
            raise ValueError("X must be a two-dimensional array.")

        if treatment.ndim != 1 or y.ndim != 1:
            raise ValueError("Treatment and outcome must be one-dimensional.")

        if len(X) != len(treatment) or len(X) != len(y):
            raise ValueError("X, treatment, and outcome must have equal lengths.")

        if len(X) == 0:
            raise ValueError("Training data must not be empty.")

        if not np.isfinite(X).all():
            raise ValueError("X must contain only finite values.")

        if not np.isin(treatment, [0, 1]).all():
            raise ValueError("Treatment must contain only 0 and 1.")

        if not np.isin(y, [0, 1]).all():
            raise ValueError("Outcome must contain only 0 and 1.")

        treatment_mask = treatment == 1
        control_mask = treatment == 0

        if not treatment_mask.any() or not control_mask.any():
            raise ValueError("Both treatment and control groups are required.")

        if len(np.unique(y[treatment_mask])) < 2:
            raise ValueError(
                "Treatment group must contain both outcome classes."
            )

        if len(np.unique(y[control_mask])) < 2:
            raise ValueError(
                "Control group must contain both outcome classes."
            )

        self.treatment_model.fit(
            X[treatment_mask],
            y[treatment_mask],
        )

        self.control_model.fit(
            X[control_mask],
            y[control_mask],
        )

        self.is_fitted = True

        return self

    def predict_potential_outcomes(self, X):
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before prediction.")

        X = np.asarray(X)

        if X.ndim != 2:
            raise ValueError("X must be a two-dimensional array.")

        if not np.isfinite(X).all():
            raise ValueError("X must contain only finite values.")

        mu1 = self.treatment_model.predict_proba(X)[:, 1]
        mu0 = self.control_model.predict_proba(X)[:, 1]

        return mu1, mu0

    def predict_uplift(self, X):
        mu1, mu0 = self.predict_potential_outcomes(X)

        return mu1 - mu0
