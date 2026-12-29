"""Keep HROCH 1.4's estimator interface compatible with the project's scikit-learn."""
from __future__ import annotations

from HROCH import SymbolicRegressor
from sklearn.utils import RegressorTags
from sklearn.utils.validation import validate_data


class CompatibleSymbolicRegressor(SymbolicRegressor):
    """Restore renamed validation and estimator tags without changing native search."""
    _estimator_type = "regressor"

    def _validate_data(self, *args, **kwargs):
        return validate_data(self, *args, **kwargs)

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.estimator_type = "regressor"
        tags.target_tags.required = True
        tags.regressor_tags = RegressorTags()
        return tags
