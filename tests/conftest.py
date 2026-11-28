import os

import pytest

# The public suite must pass without the private core, even if it is installed.
os.environ["DETASSURE_NO_CORE"] = "1"


@pytest.fixture(scope="session")
def small_cfg():
    from detassure.experiment import Config
    return Config(n_days=20, events_per_day=150, train_days=14, daily_budget=8,
                  budgets=(4, 8, 16))
