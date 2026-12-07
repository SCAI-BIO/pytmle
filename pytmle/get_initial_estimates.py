import inspect
import mlflow
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    StackingClassifier,
)
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from typing import Tuple, Optional, List, Literal
from copy import deepcopy
import time
import warnings

from tausurv.predictor import (
    CauseSpecificPredictor,
    CompetingRisksPredictor,
    SurvivalPredictor,
)

from ._random import _seed_int, _spawn
from .initial_estimates_default_models import get_default_models


def _is_neural_model(model: SurvivalPredictor) -> bool:
    """Whether a tausurv model is a torch-backed ``tausurv.nn`` estimator."""
    return type(model).__module__.startswith("tausurv.nn")


def _validate_survival_models(models: List[SurvivalPredictor]) -> None:
    """Reject anything that is not a tausurv predictor."""
    for model in models:
        if model is not None and not isinstance(model, SurvivalPredictor):
            raise TypeError(
                f"Unsupported survival model {type(model).__module__}."
                f"{type(model).__name__}; PyTMLE accepts only tausurv "
                "predictors (tausurv.predictor.SurvivalPredictor)."
            )


def _prepare_survival_model(model: SurvivalPredictor, 
                            event_indicator: np.ndarray):
    """Adapt a tausurv model to a per-fold competing-risks predictor.

    Single-event models are composed into one model per cause with
    ``CauseSpecificPredictor`` whenever the full data contain more than one
    cause. Using the full-data indicator keeps the number of cause columns
    identical across folds. ``event_indicator`` must therefore be the full
    data indicator, not a training-fold subset.
    """
    _validate_survival_models([model])
    n_causes = len(np.unique(event_indicator)) - 1
    missing_mode = "zero" if _is_neural_model(model) else "remove"

    if isinstance(model, CompetingRisksPredictor):
        configured = getattr(model, "n_causes", None)
        if configured is not None and configured != n_causes:
            raise ValueError(
                f"{type(model).__name__} has n_causes={configured}, but the "
                f"event indicator implies {n_causes} causes. Construct the "
                "model with the matching n_causes."
            )
        prepared = model
    elif n_causes > 1:
        prepared = CauseSpecificPredictor(lambda: deepcopy(model), n_causes)
    else:
        prepared = model

    # Consumed by the fit/predict helpers below. Set on the per-fold copy.
    prepared._pytmle_missing_mode = missing_mode
    return prepared


def _handle_all_missing_columns(input: np.ndarray, mode: str) -> np.ndarray:
    """Handle all-missing columns produced by the E-values benchmark.

    Classical models (e.g. CoxPH) need the singular all-zero column removed;
    neural models need the input width kept, so the column is zeroed instead.
    """
    all_missing = np.isnan(input).all(axis=0)
    if mode == "remove":
        return input[:, ~all_missing]
    if mode == "zero":
        input = input.copy()
        input[:, all_missing] = 0.0
        return input
    raise ValueError(f"Invalid mode. Choose 'remove' or 'zero', got {mode!r}.")


def _fit_survival_model(
    model: SurvivalPredictor,
    X: np.ndarray,
    event_time: np.ndarray,
    event_indicator: np.ndarray,
    *,
    n_epochs: int,
    batch_size: int,
    verbose: bool,
    seed=None,
) -> None:
    """Fit a prepared tausurv predictor, forwarding only supported kwargs."""
    X = _handle_all_missing_columns(
        X, getattr(model, "_pytmle_missing_mode", "remove")
    )
    params = inspect.signature(model.fit).parameters
    kwargs = {}
    if "epochs" in params:
        kwargs["epochs"] = n_epochs
    if "batch_size" in params:
        kwargs["batch_size"] = batch_size
    if "verbose" in params:
        kwargs["verbose"] = bool(verbose)
    if "seed" in params and seed is not None:
        kwargs["seed"] = _seed_int(seed)
    if "device" in params:
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
        if hasattr(model, "to"):
            model.to(device)
        kwargs["device"] = device
    model.fit(X, event_time, event_indicator, **kwargs)


def _predict_survival(model: SurvivalPredictor, X: np.ndarray, jumps: np.ndarray) -> np.ndarray:
    """Return the event-free survival function at ``jumps``."""
    X = _handle_all_missing_columns(
        X, getattr(model, "_pytmle_missing_mode", "remove")
    )
    return model.predict_survival_function(X, times=jumps)


def _predict_cumulative_hazard(model: SurvivalPredictor, X: np.ndarray, jumps: np.ndarray) -> np.ndarray:
    """Return cumulative hazards with shape ``(n, len(jumps), n_causes)``.

    Competing-risks predictors expose per-cause cumulative incidence, from
    which the cause-specific hazard increments follow as
    ``dLambda_k(t) = dF_k(t) / S(t-)``. Single-event models expose the
    cumulative hazard directly.
    """
    X = _handle_all_missing_columns(
        X, getattr(model, "_pytmle_missing_mode", "remove")
    )
    if isinstance(model, CompetingRisksPredictor):
        cif = model.predict_cif(X, times=jumps)  # (n, n_causes, len(jumps))
        surv = np.clip(1.0 - cif.sum(axis=1), 0.0, 1.0)
        lagged_surv = np.concatenate(
            [np.ones((surv.shape[0], 1)), surv[:, :-1]], axis=1
        )
        cif = np.transpose(cif, (0, 2, 1))  # (n, len(jumps), n_causes)
        increments = np.diff(cif, axis=1, prepend=0)
        # Once survival reaches zero the CIF can no longer grow, so the
        # increment is zero and the 0/0 ratio is defined to be zero. This
        # happens with late-time cause-specific Cox fits whose risk set
        # collapses to a single observation.
        lagged_surv = lagged_surv[..., np.newaxis]
        increments = np.divide(
            increments,
            lagged_surv,
            out=np.zeros_like(increments),
            where=lagged_surv > 0.0,
        )
        return np.cumsum(increments, axis=1)
    return model.predict_cumulative_hazard(X, times=jumps)[..., np.newaxis]


def _stratified_kfold(cv_folds: int, seed) -> StratifiedKFold:
    """A stratified splitter whose fold assignment is reproducible.

    With a seed the folds are shuffled and seeded, so a different root seed
    gives a different partition. Without a seed the historical
    ``shuffle=False`` split is kept unchanged.
    """
    if seed is None:
        return StratifiedKFold(n_splits=cv_folds)
    return StratifiedKFold(
        n_splits=cv_folds, shuffle=True, random_state=_seed_int(seed)
    )


def fit_propensity_super_learner(
    X: np.ndarray,
    y: np.ndarray,
    cv_folds: int,
    base_learners: Optional[List],
    return_model: bool,
    verbose: int,
    calibration_method: Optional[Literal["isotonic", "sigmoid"]] = None,
    seed=None,
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """
    Fit a stacking classifier to estimate the propensity scores.

    Parameters
    ----------
    X : np.ndarray
        The feature matrix.
    y : np.ndarray
        The treatment vector.
    cv_folds : int
        The number of cross-validation folds.
    return_model : bool
        Whether to return the fitted model.
    base_learners : List
        The base learners to use in the stacking classifier. If None, will use the default base learners.
    verbose: bool
        If true, will set verbosity to maximum level.
    calibration_method : Optional[Literal["isotonic", "sigmoid"]]
        The calibration method to use. If None, no calibration is performed. Default is None.
    seed : optional
        Seed for the stratified cross-validation splits and, when
        ``base_learners`` is None, the default random forest and gradient
        boosting learners. Default is None, which keeps the historical
        unshuffled splits and unseeded learners.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray, dict]
        The estimated propensity scores, the estimated inverse propensity scores, the fitted model.
    """
    # Spawn up front, before the conditional, so the streams do not depend on
    # whether custom base learners are used. The learner seeds come first so
    # appending the split streams does not change them.
    (
        rf_seed,
        gb_seed,
        outer_cv_seed,
        inner_cv_seed,
        calibration_cv_seed,
    ) = _spawn(seed, 5)
    outer_cv = _stratified_kfold(cv_folds, outer_cv_seed)
    # all-nan columns are removed (relevant for E-value benchmark)
    X = X[:, ~np.isnan(X).all(axis=0)]
    if base_learners is None:
        # defaults
        base_learners = [
            ("rf", RandomForestClassifier(random_state=_seed_int(rf_seed))),
            ("gb", GradientBoostingClassifier(random_state=_seed_int(gb_seed))),
        ]
    else:
        base_learners = [
            (str(i), deepcopy(model)) for i, model in enumerate(base_learners)
        ]
    # ('lr', LogisticRegression(max_iter=200))] # don't use for now because of convergence issues
    super_learner = StackingClassifier(
        estimators=base_learners,
        final_estimator=LogisticRegression(max_iter=1000),
        cv=_stratified_kfold(cv_folds, inner_cv_seed),
        verbose=10 if verbose else 0,
    )

    if calibration_method is not None:
        # Calibrate the super learner if requested (using "inner" cross-validation with same number of folds)
        super_learner = CalibratedClassifierCV(
            super_learner,
            cv=_stratified_kfold(cv_folds, calibration_cv_seed),
            method=calibration_method,
        )

    # Use cross_val_predict to generate out-of-fold predictions
    pred = cross_val_predict(
        super_learner,
        X,
        y,
        cv=outer_cv,
        method="predict_proba",
        verbose=10 if verbose else 0,
        n_jobs=-1,
    )
    if return_model:
        return pred[:, 1], pred[:, 0], {"propensity_model": super_learner}
    return pred[:, 1], pred[:, 0], {}


def abs_risk_integrated_brier_score(
    chf: np.ndarray, counting_processes: np.ndarray, time_grid: np.ndarray
) -> float:
    """
    Compute the integrated Brier score for the absolute risks
    and cause-specific counting processes used as loss in the state learner.

    Parameters
    ----------
    chf : np.ndarray
        The cumulative hazard functions.
    counting_processes : np.ndarray
        The counting processes.
    """
    s = np.exp(-np.sum(chf, axis=-1))
    s_ = np.column_stack([np.ones((s.shape[0], 1)), s[:, :-1]])
    hf = np.diff(chf, axis=1, prepend=0)
    abs_risk = np.cumsum(hf * s_[..., np.newaxis], axis=1)

    # add event-free state (0)
    abs_risk = np.concatenate([s[..., np.newaxis], abs_risk], axis=-1)
    counting_processes = np.concatenate([(~np.sum(counting_processes, axis=-1, dtype=bool)[..., np.newaxis]).astype(int), 
                                         counting_processes], axis=-1)

    brier = (abs_risk - counting_processes) ** 2
    # TODO: Add weights?
    ibs = np.mean(
        np.sum(brier * np.diff(time_grid, prepend=0)[np.newaxis, :, np.newaxis], axis=1)
    )
    return ibs


def fit_state_learner(
    X: np.ndarray,
    trt: np.ndarray,
    event_times: np.ndarray,
    event_indicator: np.ndarray,
    cv_folds: int,
    return_model: bool,
    models: Optional[List[SurvivalPredictor]],
    censoring_models: Optional[List[SurvivalPredictor]],
    max_time: float,
    n_epochs: int = 100,
    batch_size: int = 128,
    precomputed_event_free_survival: Optional[np.ndarray] = None,
    precomputed_censoring_survival: Optional[np.ndarray] = None,
    verbose: int = 2,
    mlflow_logging: bool = False,
    seed=None,
) -> Tuple[
    Optional[np.ndarray],
    Optional[np.ndarray],
    Optional[np.ndarray],
    Optional[np.ndarray],
    Optional[np.ndarray],
    Optional[np.ndarray],
    dict,
    pd.DataFrame,
]:
    """
    Fit a version of the state learner (Munch & Gerds, 2024) to estimate the hazard functions for each event type.
    https://arxiv.org/abs/2405.17259

    Parameters
    ----------
    X : np.ndarray
        The feature matrix.
    trt : np.ndarray
        The treatment vector.
    event_times : np.ndarray
        The event times.
    event_indicator : np.ndarray
        The event indicator.
    target_events : List[int]
        The list of event types.
    cv_folds : int
        The number of cross-validation folds..
    return_model : bool
        Whether to return the fitted model.
    models : Optional[List[SurvivalPredictor]]
        The risk models (also used for censoring if not specified separately).
    censoring_models : Optional[List[SurvivalPredictor]]
        The censoring models.
    max_time :
        The time up to which the hazard functions are evaluated.
    risk_models :
        The risk models
    n_epochs : int
        The number of epochs.
    batch_size : int
        The batch size.
    precomputed_event_free_survival : np.ndarray
        Precomputed event-free survival functions. Default is None.
    precomputed_censoring_survival : np.ndarray
        Precomputed censoring survival functions. Default is None.
    verbose : int
        Verbosity level. 0: Absolutely so logging at all, 1: only warnings, 2: major execution steps, 3: execution steps, 4: everything for debugging. Default is 2.
    mlflow_logging : bool
        Whether to log the results to mlflow. Default is False.
    seed : optional
        Seed for the default model library (DeepHit, random survival forest)
        and for per-fold torch training. Has no effect on user-supplied models.
        Default is None, which leaves them unseeded.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]
        The estimated counterfactual hazard functions for each event type,
        the estimated counterfactual survival functions for each event type,
        the estimated counterfactual censoring survival functions for each event type,
        the fitted models, the label transformer, a dataframe with the losses per model tuple.
    """
    fit_risks_model = precomputed_event_free_survival is None
    fit_censoring_model = precomputed_censoring_survival is None
    # Deterministic streams for the default model library, spawned up front so
    # that a skipped model path cannot shift later streams. User-supplied
    # models are deliberately left untouched. The shared split stream is
    # appended last so the existing streams keep their positions.
    (
        construction_seed,
        risk_fold_seed,
        censoring_fold_seed,
        split_seed,
    ) = _spawn(seed, 4)
    using_default_models = models is None and censoring_models is None
    # A time grid for the integrated Brier scores
    time_grid = np.linspace(0, max_time, 100)
    # If no models are provided, use the default models
    if models is None and censoring_models is None:
        risks_models, censoring_models = get_default_models(
            event_times=event_times,
            event_indicator=event_indicator,
            input_size=X.shape[1] + 1,  # number of covariates + treatment
            verbose=verbose,
            seed=construction_seed,
        )
        if not fit_risks_model:
            risks_models = [None]
        if not fit_censoring_model:
            censoring_models = [None]
    # If models is provided, but not censoring_models: Use the same models for risks and censoring
    elif models is not None and censoring_models is None:
        if len(np.unique(event_indicator)) > 2:
            raise RuntimeError("Pass censoring_models separately if there are more than two event types.")
        if not isinstance(models, list):
            risks_models = [models] if fit_risks_model else [None]
            censoring_models = [models] if fit_censoring_model else [None]
        else:
            risks_models = models if fit_risks_model else [None]
            censoring_models = models if fit_censoring_model else [None]
    # If both models and censoring_models provided, set both separately
    elif models is not None and censoring_models is not None:
        if not isinstance(models, list):
            risks_models = [models] if fit_risks_model else [None]
        else:
            risks_models = models if fit_risks_model else [None]
        if not isinstance(censoring_models, list):
            censoring_models = [censoring_models] if fit_censoring_model else [None]
        else:
            censoring_models = censoring_models if fit_censoring_model else [None]
    # Providing only censoring_models without models is not supported
    else:
        raise ValueError("Also provide 'models' when specifying 'censoring_models'.")


    _validate_survival_models(risks_models)
    _validate_survival_models(censoring_models)

    # One fold-training stream per model. Only the default library is seeded;
    # user-supplied models keep their own random_state/seed.
    if using_default_models:
        risk_model_seeds = _spawn(risk_fold_seed, len(risks_models))
        censoring_model_seeds = _spawn(censoring_fold_seed, len(censoring_models))
    else:
        risk_model_seeds = [None] * len(risks_models)
        censoring_model_seeds = [None] * len(censoring_models)

    loss_list = []
    risk_models_cache_dict = {}
    censoring_models_cache_dict = {}
    best_pairs_dict = {}
    min_loss = np.inf

    # one object for consistent stratified k-fold cross fitting
    skf = _stratified_kfold(cv_folds, split_seed)

    # One common evaluation grid: every tausurv model predicts at these times.
    jumps = np.unique(event_times)

    for risk_idx, risks_model in enumerate(risks_models):
        for cens_idx, censoring_model in enumerate(censoring_models):

            # keep track of the time taken for each model combination
            start_time = time.time()

            # Get the counting processes per event type and stack all cumulative hazards
            grid_mat = np.tile(time_grid, (X.shape[0], 1))
            event_mat = event_times[:, np.newaxis] <= grid_mat
            chfs_list = []
            events_by_cause_list = []

            # cross-fit the risk and censoring models
            try:
                if fit_risks_model:
                    if risks_model in risk_models_cache_dict:
                        # if the risk model has already been fitted, reuse it
                        risks_models_fitted = risk_models_cache_dict[risks_model]
                    else:
                        risks_models_fitted = cross_fit_model(
                            skf=skf,
                            X=X,
                            trt=trt,
                            event_times=event_times,
                            event_indicator=event_indicator,
                            model=risks_model,
                            n_epochs=n_epochs,
                            batch_size=batch_size,
                            verbose=verbose >= 4,
                            seed=risk_model_seeds[risk_idx],
                        )
                        risk_models_cache_dict[risks_model] = risks_models_fitted
                    # get out-of-fold predictions
                    (
                        surv_1_i,
                        surv_0_i,
                        cumhaz_1_i,
                        cumhaz_0_i,
                        cumhaz_f_i,
                    ) = predict_oof(
                        models_per_fold=risks_models_fitted,
                        skf=skf,
                        X=X,
                        trt=trt,
                        event_indicator=event_indicator,
                        jumps=jumps,
                    )
                    causes = np.unique(event_indicator[event_indicator != 0])
                    for c in causes:
                        events_by_cause_list.append(
                            event_mat * (event_indicator == c)[:, np.newaxis]
                        )
                    for i in range(len(events_by_cause_list)):
                        chfs_list.append(cumhaz_f_i[..., i])  # type: ignore
                else:
                    # precomputed event-free survival enters the loss if given
                    events_by_cause_list.append(
                        event_mat * (event_indicator > 0)[:, np.newaxis]
                    )
                    chfs_list.append(-np.log(precomputed_event_free_survival))

                if fit_censoring_model:
                    if censoring_model in censoring_models_cache_dict:
                        # if the censoring model has already been fitted, reuse it
                        censoring_models_fitted = censoring_models_cache_dict[censoring_model]
                    else:
                        censoring_models_fitted = cross_fit_model(
                            skf=skf,
                            X=X,
                            trt=trt,
                            event_times=event_times,
                            event_indicator=event_indicator==0,
                            model=censoring_model,
                            n_epochs=n_epochs,
                            batch_size=batch_size,
                            verbose=verbose >= 4,
                            seed=censoring_model_seeds[cens_idx],
                        )
                        censoring_models_cache_dict[censoring_model] = censoring_models_fitted
                    # get out-of-fold predictions
                    (
                        cens_surv_1_i,
                        cens_surv_0_i,
                        _,
                        _,
                        cens_cumhaz_f_i,
                    ) = predict_oof(
                        models_per_fold=censoring_models_fitted,
                        skf=skf,
                        X=X,
                        trt=trt,
                        event_indicator=event_indicator==0,
                        jumps=jumps,
                    )
                    chfs_list.append(cens_cumhaz_f_i[..., 0])
                else:
                    # precomputed censoring survival enters the loss if given
                    chfs_list.append(-np.log(precomputed_censoring_survival))

                events_by_cause_list.append(
                    event_mat * (event_indicator == 0)[:, np.newaxis]
                )
                try:
                    chfs = np.stack(chfs_list, axis=-1)
                except ValueError:
                    raise ValueError(
                        "The cumulative hazards have different shapes. This could be due to label transformation in one of the models."
                    )
                events_by_cause = np.stack(events_by_cause_list, axis=-1)
                # Get cumulative hazards for the time_grid
                time_grid_indices = np.searchsorted(jumps, time_grid, side="right") - 1
                time_grid_indices = np.clip(time_grid_indices, 0, len(jumps) - 1)
                chfs = chfs[:, time_grid_indices, :]

                # compute the integrated Brier score including absolute risks
                loss = abs_risk_integrated_brier_score(chfs, events_by_cause, time_grid)

                end_time = time.time()

                # Add loss and model info to the list
                loss_list.append(
                    {
                        "risks_model": risks_model.__class__.__name__,
                        "censoring_model": censoring_model.__class__.__name__,
                        "loss": loss,
                        "time": end_time - start_time,
                    }
                )
                # Log to mlflow using a child run for each configuration (like in hyperparameter optimization)
                if mlflow_logging:
                    with mlflow.start_run(
                        nested=True,
                        run_name=f"{risks_model.__class__.__name__},{censoring_model.__class__.__name__}",
                    ):
                        mlflow.log_params(
                            {
                                "risks_model": risks_model.__class__.__name__,
                                "censoring_model": censoring_model.__class__.__name__,
                            }
                        )
                        mlflow.log_metric("loss", loss)

                if verbose >= 3:
                    print(
                        f"({risks_model.__class__.__name__} | {censoring_model.__class__.__name__}): {loss}"
                    )

                if loss < min_loss:
                    min_loss = loss
                    if fit_risks_model:
                        haz_1 = np.diff(cumhaz_1_i, prepend=0, axis=1)
                        haz_0 = np.diff(cumhaz_0_i, prepend=0, axis=1)
                        surv_1 = surv_1_i
                        surv_0 = surv_0_i
                    else:
                        haz_1 = None
                        haz_0 = None
                        surv_1 = None
                        surv_0 = None
                    if fit_censoring_model:
                        cens_surv_1 = cens_surv_1_i
                        cens_surv_0 = cens_surv_0_i
                    else:
                        cens_surv_1 = None
                        cens_surv_0 = None
                    if return_model:
                        if fit_risks_model:
                            best_pairs_dict.update({f"risks_model_{k}": v for k, v in risks_models_fitted.items()})
                        if fit_censoring_model:
                            best_pairs_dict.update({f"censoring_model_{k}": v for k, v in censoring_models_fitted.items()})

            except Exception as e:
                # If one of the model fails, skip it
                if verbose >= 1:
                    warnings.warn(
                        f"({risks_model.__class__.__name__} | {censoring_model.__class__.__name__}) failed: {e}",
                        RuntimeWarning,
                    )
                continue

    if not loss_list:
        raise RuntimeError(
            "All initial-estimate model combinations failed; see warnings above."
        )

    loss_df = pd.DataFrame(loss_list).sort_values(by="loss")
    if return_model:
        return (
            haz_1,
            haz_0,
            surv_1,
            surv_0,
            cens_surv_1,
            cens_surv_0,
            best_pairs_dict,
            loss_df,
        )
    return (
        haz_1,
        haz_0,
        surv_1,
        surv_0,
        cens_surv_1,
        cens_surv_0,
        {},
        loss_df,
    )


def cross_fit_model(
    skf: StratifiedKFold,
    X: np.ndarray,
    trt: np.ndarray,
    event_times: np.ndarray,
    event_indicator: np.ndarray,
    model,
    n_epochs: int,
    batch_size: int,
    verbose: bool,
    seed=None,
):

    models = {}
    splits = list(skf.split(X, trt))
    fold_seeds = _spawn(seed, len(splits))

    for i, (train_indices, _) in enumerate(splits):
        X_train = X[train_indices]
        trt_train = trt[train_indices]
        event_times_train = event_times[train_indices]
        event_indicator_train = event_indicator[train_indices]

        input = np.column_stack((trt_train, X_train)).astype(np.float32)

        # Prepare from the full-data indicator so every fold has the same
        # number of cause-specific models.
        model_i = _prepare_survival_model(deepcopy(model), event_indicator)
        _fit_survival_model(
            model_i,
            input,
            event_times_train.astype(np.float32),
            event_indicator_train.astype(int),
            n_epochs=n_epochs,
            batch_size=batch_size,
            verbose=verbose,
            seed=fold_seeds[i],
        )
        models[f"fold_{i}"] = model_i

    return models


def predict_oof(
    models_per_fold: dict,
    skf: StratifiedKFold,
    X: np.ndarray,
    trt: np.ndarray,
    event_indicator: np.ndarray,
    jumps: np.ndarray,
):
    num_risks = len(np.unique(event_indicator)) - 1  # subtract 1 for censoring

    surv_1 = np.empty((X.shape[0], len(jumps)))
    surv_0 = np.empty((X.shape[0], len(jumps)))
    cumhaz_1 = np.empty((X.shape[0], len(jumps), num_risks))
    cumhaz_0 = np.empty((X.shape[0], len(jumps), num_risks))
    cumhaz_f = np.empty((X.shape[0], len(jumps), num_risks))

    for i, (_, val_indices) in enumerate(skf.split(X, trt)):
        model_i = models_per_fold[f"fold_{i}"]

        X_val = X[val_indices]
        trt_val = trt[val_indices]

        # counterfactual
        X_val_1 = np.column_stack((np.ones_like(trt_val), X_val)).astype(np.float32)
        X_val_0 = np.column_stack((np.zeros_like(trt_val), X_val)).astype(np.float32)
        # factual
        X_val_f = np.column_stack((trt_val, X_val)).astype(np.float32)

        surv_1[val_indices] = _predict_survival(model_i, X_val_1, jumps)
        surv_0[val_indices] = _predict_survival(model_i, X_val_0, jumps)
        cumhaz_1[val_indices] = _predict_cumulative_hazard(model_i, X_val_1, jumps)
        cumhaz_0[val_indices] = _predict_cumulative_hazard(model_i, X_val_0, jumps)
        cumhaz_f[val_indices] = _predict_cumulative_hazard(model_i, X_val_f, jumps)

    return (
        surv_1,
        surv_0,
        cumhaz_1,
        cumhaz_0,
        cumhaz_f,
    )