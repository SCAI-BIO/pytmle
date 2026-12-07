# fixtures for synthetic model inputs can be defined here
import pytest
from typing import Dict, Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from tausurv.linear import CoxPH

from pytmle.estimates import InitialEstimates, UpdatedEstimates
from pytmle.get_influence_curve import get_eic


DEFAULT_SEED = 42


@pytest.fixture()
def seed() -> int:
    """The single seed every test uses for data and model randomness."""
    return DEFAULT_SEED


def get_mock_input_data(
    n_samples: int = 700, seed: int = DEFAULT_SEED
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    data = {
        "group": rng.binomial(1, 0.5, n_samples),
        "event_indicator": rng.choice([0, 1, 2], n_samples, p=[0.6, 0.2, 0.2]),
        "event_time": np.round(rng.exponential(scale=10, size=n_samples), 2),
        "x1": rng.normal(0, 1, n_samples),
        "x2": rng.normal(0, 1, n_samples),
        "x3": rng.normal(0, 1, n_samples),
    }

    df = pd.DataFrame(data)
    return df


def get_mock_initial_estimates(df: pd.DataFrame) -> Dict[int, InitialEstimates]:
    # Columns of 0s and 1s for potential outcomes
    df["group_1"] = 1
    df["group_0"] = 0

    # Estimate propensity scores
    treatment_model = LogisticRegression()
    treatment_model.fit(df[["x1", "x2", "x3"]], df["group"])
    propensity_scores = treatment_model.predict_proba(df[["x1", "x2", "x3"]])

    # One explicit grid shared by all nuisance functions: tausurv CoxPH's
    # ``times_`` only spans the model's own unique event times, which differs
    # between the censoring and cause-specific fits.
    covariate_columns = ["group", "x1", "x2", "x3"]
    X = df[covariate_columns].to_numpy()
    X_1 = df[["group_1", "x1", "x2", "x3"]].to_numpy()
    X_0 = df[["group_0", "x1", "x2", "x3"]].to_numpy()
    event_times = df["event_time"].to_numpy()
    times = np.unique(event_times)

    # Estimate censoring survival function with cause-specific tausurv CoxPH
    cph_censoring = CoxPH()
    cph_censoring.fit(X, event_times, (df["event_indicator"] == 0).to_numpy())
    censoring_survival_function_1 = cph_censoring.predict_survival_function(
        X_1, times=times
    )
    censoring_survival_function_0 = cph_censoring.predict_survival_function(
        X_0, times=times
    )

    # Fit cause-specific Cox proportional hazards models for each event type
    cause_cumhaz_1 = []
    cause_cumhaz_0 = []
    for cause in (1, 2):
        cph_event = CoxPH()
        cph_event.fit(
            X, event_times, (df["event_indicator"] == cause).to_numpy()
        )
        cause_cumhaz_1.append(
            cph_event.predict_cumulative_hazard(X_1, times=times)
        )
        cause_cumhaz_0.append(
            cph_event.predict_cumulative_hazard(X_0, times=times)
        )

    cumhaz_1 = np.stack(cause_cumhaz_1, axis=-1)
    cumhaz_0 = np.stack(cause_cumhaz_0, axis=-1)
    event_1_hazards_1 = np.diff(cumhaz_1, axis=1, prepend=0)
    event_1_hazards_0 = np.diff(cumhaz_0, axis=1, prepend=0)

    initial_estimates_1 = InitialEstimates(
        propensity_scores=propensity_scores[:, 1],
        censoring_survival_function=censoring_survival_function_1,
        event_free_survival_function=np.exp(-cumhaz_1.sum(axis=-1)),
        hazards=event_1_hazards_1,
        g_star_obs=df["group"].to_numpy(),
        times=times,
    )
    initial_estimates_0 = InitialEstimates(
        propensity_scores=propensity_scores[:, 0],
        censoring_survival_function=censoring_survival_function_0,
        event_free_survival_function=np.exp(-cumhaz_0.sum(axis=-1)),
        hazards=event_1_hazards_0,
        g_star_obs=1 - df["group"].to_numpy(),
        times=times,
    )

    initial_estimates = {0: initial_estimates_0, 1: initial_estimates_1}
    return initial_estimates

@pytest.fixture()
def mock_main_class_inputs(seed) -> Dict[str, Any]:
    # create mock initial estimates for testing
    df = get_mock_input_data(seed=seed)
    mock_inputs = {
        "initial_estimates": get_mock_initial_estimates(df),
        "target_times": [1.0, 2.0, 3.0, 10.0, 20.0],
        "data": df
    }
    return mock_inputs


@pytest.fixture()
def mock_tmle_update_inputs(seed) -> Dict[str, Any]:
    # create mock initial estimates for testing
    df = get_mock_input_data(seed=seed)

    # Ensure the array is writeable by making a copy
    event_indicator_array = df["event_indicator"].values.copy()

    mock_inputs = {
        "initial_estimates": get_mock_initial_estimates(df),
        "target_times": [1.0, 2.0, 3.0, 10.0, 20.0],
        "event_times": df["event_time"].values,
        "event_indicator": event_indicator_array,
        "max_updates": 100,
    }
    return mock_inputs

@pytest.fixture(params=[[1], [1,2]])
def mock_updated_estimates(request, mock_tmle_update_inputs) -> Dict[int, UpdatedEstimates]:
    target_events = request.param
    updated_estimates = {
        i: UpdatedEstimates.from_initial_estimates(
            mock_tmle_update_inputs["initial_estimates"][i],
            target_events=target_events,
            target_times=mock_tmle_update_inputs["target_times"],
        )
        for i in mock_tmle_update_inputs["initial_estimates"].keys()
    }
    # TODO: Change to actual TMLE update function when implemented
    updated_estimates = get_eic(
        estimates=updated_estimates,
        event_times=mock_tmle_update_inputs["event_times"],
        event_indicator=mock_tmle_update_inputs["event_indicator"],
        g_comp=True
    )
    return updated_estimates

if __name__ == "__main__":
    mock_inputs = get_mock_input_data()
    mock_initial_estimates = get_mock_initial_estimates(mock_inputs)
