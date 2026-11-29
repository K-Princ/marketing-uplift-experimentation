
import numpy as np
from sklearn.linear_model import LogisticRegression


class TLearner:
    """
    T-Learner for binary-outcome uplift modeling.

    Trains two separate outcome models:
    - Treatment model: estimates outcomes when T=1.
    - Control model: estimates outcomes when T=0.

    Predicted uplift = treatment probability - control probability.
    """

    def __init__(
        self,
        model_params=None,
    ):
        self.model_params = model_params or {
            "max_iter": 1000,
            "random_state": 42,
        }

        self.treatment_model = LogisticRegression(
            **self.model_params
        )

        self.control_model = LogisticRegression(
            **self.model_params
        )

        self.is_fitted = False

    def fit(self, X, treatment, y):
        """
        Train treatment and control outcome models.

        Parameters:
            X: Preprocessed feature matrix.
            treatment: Binary treatment assignment (0 or 1).
            y: Binary outcome (0 or 1).
        """
        treatment = np.asarray(treatment)
        y = np.asarray(y)

        if len(X) != len(treatment) or len(X) != len(y):
            raise ValueError(
                "X, treatment, and y must have equal lengths."
            )

        if len(X) == 0:
            raise ValueError("Training data must not be empty.")

        if not np.isin(treatment, [0, 1]).all():
            raise ValueError(
                "Treatment must contain only 0 and 1."
            )

        if not np.isin(y, [0, 1]).all():
            raise ValueError(
                "Outcome must contain only 0 and 1."
            )

        if not np.isfinite(np.asarray(X, dtype=float)).all():
            raise ValueError(
                "Features must contain only finite numeric values."
            )

        treatment_mask = treatment == 1
        control_mask = treatment == 0

        if not treatment_mask.any():
            raise ValueError(
                "Training data must contain treatment customers."
            )

        if not control_mask.any():
            raise ValueError(
                "Training data must contain control customers."
            )

        X_treatment = X[treatment_mask]
        y_treatment = y[treatment_mask]

        X_control = X[control_mask]
        y_control = y[control_mask]

        if np.unique(y_treatment).size < 2:
            raise ValueError(
                "Treatment group must contain both outcome classes."
            )

        if np.unique(y_control).size < 2:
            raise ValueError(
                "Control group must contain both outcome classes."
            )

        self.treatment_model.fit(
            X_treatment,
            y_treatment,
        )

        self.control_model.fit(
            X_control,
            y_control,
        )

        self.is_fitted = True

        return self

    def predict_potential_outcomes(self, X):
        """
        Predict conversion probabilities under treatment and control.

        Returns:
            mu_1: Predicted probability under treatment.
            mu_0: Predicted probability under control.
        """
        if not self.is_fitted:
            raise RuntimeError(
                "T-Learner must be fitted before prediction."
            )

        X = np.asarray(X)

        if not np.isfinite(np.asarray(X, dtype=float)).all():
            raise ValueError(
                "Prediction features must be finite numeric values."
            )

        mu_1 = self.treatment_model.predict_proba(X)[:, 1]
        mu_0 = self.control_model.predict_proba(X)[:, 1]

        return mu_1, mu_0

    def predict_uplift(self, X):
        """
        Estimate customer-level conditional treatment effects.

        Predicted uplift = mu_1 - mu_0.
        """
        mu_1, mu_0 = self.predict_potential_outcomes(X)

        return mu_1 - mu_0
