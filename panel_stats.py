"""Statistical calculations and data summaries used by the notebook."""

import warnings

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import linregress as linear_regression, ttest_rel as paired_t_test
from statsmodels.stats.multitest import multipletests


def stars(p):
    if not np.isfinite(p):
        return ""
    count = sum(p < np.array([.05, .01, .001, .0001]))
    return "*" * count or "n.s."


def paired_greater(first, second=0):
    return stats.wilcoxon(np.asarray(first) - second, alternative="greater", method="exact")


def paired_signed_rank(first, second):
    return stats.wilcoxon(first, second, method="exact")


def welch(first, second):
    return stats.ttest_ind(first, second, equal_var=False)


def mann_whitney_greater(first, second):
    return stats.mannwhitneyu(first, second, alternative="greater")


def condition_tests(data, variable, condition, first, second, test):
    """Compare two conditions separately for each animal."""
    return {
        animal: test(group.loc[group[condition].eq(first), variable],
                     group.loc[group[condition].eq(second), variable])
        for animal, group in data.groupby("animal_id")
    }


def sliding_accuracy_tests(example, times):
    """Compare observed and shuffled decoder accuracy at each requested time."""
    return {
        t: welch(example.loc[example.t0.eq(t) & example.condition.eq("original"), "acc"],
                 example.loc[example.t0.eq(t) & example.condition.eq("shuffled"), "acc"])
        for t in times
    }


def bootstrap_mean_ci(values, rng, samples=1000):
    resamples = rng.choice(np.asarray(values), (samples, len(values)), replace=True)
    return np.percentile(resamples.mean(axis=1), [2.5, 97.5])


def mixed_effect(data, outcome, regressor, group="animal_id"):
    import statsmodels.formula.api as smf
    from statsmodels.tools.sm_exceptions import ConvergenceWarning

    model = smf.mixedlm(f"{outcome} ~ {regressor}", data, groups=group)
    with warnings.catch_warnings(record=True) as diagnostics:
        warnings.simplefilter("always", ConvergenceWarning)
        # Try a derivative-free optimizer if the gradient methods fail near a variance boundary.
        fit = model.fit(reml=True, method=["bfgs", "lbfgs", "cg", "powell"])
    fit.fit_warnings = tuple(dict.fromkeys(str(item.message) for item in diagnostics))
    if not fit.converged:
        raise RuntimeError(f"Mixed model did not converge for {outcome} ~ {regressor}.")
    return fit


def circle_model_error_effect(trials):
    errors = trials.melt(id_vars="animal_id", value_vars=["linear", "angular"],
                         var_name="method", value_name="error")
    return mixed_effect(errors, "error", "C(method, Treatment('linear'))")


def approach_correlations(velocities):
    """Rank speed-group mean velocity at each plotted analysis time point."""
    def correlate(groups):
        present = {speed: values for speed, values in groups.items() if len(values)}
        means = np.array([-np.nanmean(values, axis=0) for values in present.values()])
        ranks = stats.rankdata(means, axis=0).mean(axis=1)
        return np.corrcoef(list(present), ranks)[0, 1]

    observed = correlate(velocities)
    pooled = np.vstack(list(velocities.values()))
    shuffled = []
    for seed in range(100):
        labels = np.random.RandomState(seed).choice(list(velocities), len(pooled))
        shuffled.append(correlate({speed: pooled[labels == speed] for speed in velocities}))
    return observed, np.mean(shuffled)


def roc_curve(is_target, score):
    """Points at every distinct probability threshold, including the origin."""
    from scipy.integrate import trapezoid

    order = np.argsort(-score, kind="stable")
    labels = np.asarray(is_target, dtype=bool)[order]
    last = np.r_[np.flatnonzero(np.diff(score[order]) != 0), len(labels) - 1]
    true_pos = labels.cumsum()[last]
    false_pos = last + 1 - true_pos
    tpr = np.r_[0, true_pos / labels.sum()]
    fpr = np.r_[0, false_pos / (~labels).sum()]
    return fpr, tpr, trapezoid(tpr, fpr)


def clustered_line(x, y, clusters, *, intercept=True, parameters=2):
    """OLS with a finite-sample-corrected cluster covariance and t test."""
    x, y = np.asarray(x), np.asarray(y)
    design = np.column_stack([np.ones(len(x)), x]) if intercept else x[:, None]
    coefficients = np.linalg.lstsq(design, y, rcond=None)[0]
    bread = np.linalg.inv(design.T @ design)
    residuals = y - design @ coefficients
    _, cluster_ids = np.unique(clusters, return_inverse=True)
    scores = np.zeros((cluster_ids.max() + 1, design.shape[1]))
    np.add.at(scores, cluster_ids, residuals[:, None] * design)
    n_groups = len(scores)
    correction = n_groups / (n_groups - 1) * (len(y) - 1) / (len(y) - parameters)
    covariance = correction * bread @ scores.T @ scores @ bread
    slope = coefficients[-1]
    se = np.sqrt(covariance[-1, -1])
    dof = n_groups - 1
    return {
        "slope": slope,
        "intercept": coefficients[0] if intercept else 0,
        "se": se,
        "df": dof,
        "p": 2 * stats.t.sf(abs(slope / se), dof),
        "ci95": stats.t.interval(.95, dof, loc=slope, scale=se),
    }


def prepare_turn_score_raster(time, values):
    """Order trials by peak time, with subthreshold peaks at the end."""
    safe = np.nan_to_num(values, nan=0)
    post_strike = safe[:, time >= 0]
    peaks = post_strike.max(axis=1)
    peak_times = np.argmax(post_strike, axis=1)
    order = np.argsort(np.where(peaks >= .05, peak_times, np.inf), kind="stable")
    return safe[order]


def summarize_turn_scores(payload, condition):
    """Compute smoothed animal and pooled curves, and test the trial score changes."""
    curves = {}
    tests = {}
    for i in range(1, 6):
        animal = f"Animal{i}"
        time = payload[f"{animal}_{condition}_time"]
        scores = pd.DataFrame(payload[f"{animal}_{condition}"], columns=time)
        dt = np.median(np.diff(time))
        rolling = scores.mean(axis=0).rolling(round(1.5 / dt), center=True, min_periods=1).mean()
        curves[animal] = (rolling - rolling.min()) / (rolling.max() - rolling.min())

        before = scores.loc[:, (time >= -2) & (time < 0)].mean(axis=1)
        after = scores.loc[:, (time >= 2) & (time <= 4)].mean(axis=1)
        tests[animal] = stats.ttest_1samp((after - before).dropna(), 0, alternative="greater")

    wide = pd.DataFrame(curves).sort_index()
    width = round(2.5 / np.median(np.diff(wide.index)))
    numerator = wide.pow(2).sum(axis=1).rolling(width, center=True, min_periods=1).sum()
    denominator = wide.sum(axis=1).rolling(width, center=True, min_periods=1).sum()
    return curves, numerator / denominator.replace(0, np.nan), tests


def session_change_statistics(panel_trials):
    """Test session mean changes against zero and summarize them by animal."""
    records = []
    for panel, trials in panel_trials:
        trial_counts = trials.groupby("animal").size()
        session_means = trials.groupby(["animal", "session"]).change.mean()
        for animal, changes in session_means.groupby(level="animal"):
            test = stats.ttest_1samp(changes, 0, alternative="greater")
            records.append({
                "panel": panel,
                "animal": animal,
                "n_sessions": len(changes),
                "n_trials": trial_counts.loc[animal],
                "mean_change": changes.mean(),
                "sem": stats.sem(changes),
                "t": test.statistic,
                "df": len(changes) - 1,
                "p_one_sided": test.pvalue,
            })
    return pd.DataFrame.from_records(records)


def paired_power_test(pre, post):
    """Test for an increase in power across finite pre/post pairs."""
    pre, post = np.ravel(pre), np.ravel(post)
    valid = np.isfinite(pre) & np.isfinite(post)
    return stats.ttest_1samp(post[valid] - pre[valid], 0, alternative="greater")


def pixel_change_regression(trials):
    """Compare power and pixel change within each informative recording."""
    informative = trials.groupby("session").pixel_motion_change_px.transform("std").gt(1e-8)
    trials = trials[informative]
    variables = ["pixel_motion_change_px", "response_db"]
    centered = trials[variables] - trials.groupby("session")[variables].transform("mean")
    n_sessions = trials.session.nunique()
    fit = clustered_line(centered.pixel_motion_change_px, centered.response_db,
                         trials.session, intercept=False, parameters=n_sessions + 1)
    return {**fit, "n_trials": len(trials), "n_sessions": n_sessions}


def exposure_regressions(trials):
    """Fit session means with day clustering and adjust for multiple animals."""
    summaries = {}
    results = {}
    for animal, group in trials.groupby("animal_id"):
        sessions = group.groupby("session").agg(x=("x", "mean"), power=("power", "mean"),
                                               day=("day", "min")).sort_values("x")
        limits = np.array([group.x.min(), group.x.max()])
        fit = clustered_line(sessions.x, sessions.power, sessions.day)
        fit["change"] = fit["slope"] * np.diff(limits).item()
        summaries[animal] = sessions, limits
        results[animal] = fit
    qvalues = multipletests([fit["p"] for fit in results.values()], method="fdr_bh")[1]
    for fit, qvalue in zip(results.values(), qvalues):
        fit["q"] = qvalue
    return summaries, results
