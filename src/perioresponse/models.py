"""Model factory: the paper's Random Forest configuration plus benchmarks."""

from __future__ import annotations

from sklearn.base import ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

MODEL_NAMES = ("rf_paper", "logistic", "gradient_boosting", "svm", "knn")


def make_model(name: str, n_features: int, seed: int = 0) -> ClassifierMixin:
    """Create an unfitted classifier.

    ``rf_paper`` reproduces the hyperparameters reported by Feher et al. (2025): 200 trees, maximum
    depth 5, 10 features per split (capped at the number of features), at most 20 leaves,
    at least 8 samples per leaf and 10 per split, bootstrap sampling with out-of-bag scoring.
    The benchmarks use fixed, conventional settings (no tuning), with standardisation where needed.
    ``gradient_boosting`` (scikit-learn histogram gradient boosting) stands in for XGBoost.
    """
    if name == "rf_paper":
        return RandomForestClassifier(
            n_estimators=200,
            max_depth=5,
            max_features=min(10, n_features),
            max_leaf_nodes=20,
            min_samples_leaf=8,
            min_samples_split=10,
            bootstrap=True,
            oob_score=True,
            random_state=seed,
            n_jobs=1,
        )
    if name == "logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
    if name == "gradient_boosting":
        return HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.05, max_iter=200, random_state=seed
        )
    if name == "svm":
        svc = SVC(C=1.0, random_state=seed)  # Platt-scaled via 5-fold CalibratedClassifierCV
        cal = CalibratedClassifierCV(svc, method="sigmoid", cv=5, ensemble=False)
        return make_pipeline(StandardScaler(), cal)
    if name == "knn":
        return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15))
    raise ValueError(f"unknown model {name!r}; choose from {', '.join(MODEL_NAMES)}")
