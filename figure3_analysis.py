"""Prepare the data and statistics used to draw Figure 3."""

import gzip
import json

import numpy as np
import pandas as pd
from scipy import stats

from panel_stats import bootstrap_mean_ci, mann_whitney_greater, welch


ANIMALS = ("Animal1", "Animal2", "Animal3")
PHASES = ("pre_circle", "circle_accelerate", "post_circle")
KINEMATIC_DAYS = 18
BOOTSTRAP_SEED = 5
BOOTSTRAP_SAMPLES = 1000


def load_tables(directory):
    with gzip.open(directory / "3_strikes.json.gz", "rt", encoding="utf-8") as stream:
        strikes_export = json.load(stream)
    with gzip.open(directory / "3_trials.json.gz", "rt", encoding="utf-8") as stream:
        trials = pd.DataFrame.from_records(json.load(stream))
    strikes = pd.DataFrame.from_records(strikes_export["strikes"])
    if not strikes.strike_id.is_unique or not trials.trial_id.is_unique:
        raise ValueError("Figure 3 requires one row per strike and one row per panel E trial.")

    dates = pd.to_datetime(strikes["date"], format="%Y-%m-%dT%H:%M:%S.%f")
    first_strike = dates.groupby(strikes.animal_id).min().sort_values()
    if (len(first_strike) != len(ANIMALS) or not first_strike.is_unique
            or strikes.animal_id.isna().any() or set(first_strike.index) != set(trials.animal_id)):
        raise ValueError("Figure 3 requires the same three animals in both exports and distinct first strike times.")
    aliases = dict(zip(first_strike.index, ANIMALS))
    strikes = strikes[["animal_id", "block_id", "movement_type", "miss_distance",
                       "strike_velocity", "prediction_angle"]].assign(
        animal_id=strikes.animal_id.map(aliases),
        block_id=pd.factorize(strikes.block_id, sort=True)[0],
        day=dates.dt.normalize() - dates.min().normalize(),
    )
    trials = trials[["animal_id", "movement_type", "time_to_first_strike"]].assign(
        animal_id=trials.animal_id.map(aliases),
    )
    traces = pd.DataFrame.from_records(strikes_export["panel_b_example_speed"])
    return strikes, trials, traces[["series", "time_s", "value"]]


def miss_comparison(strikes):
    accelerated = strikes.loc[strikes.movement_type.eq("circle_accelerate")].copy()
    endpoints = accelerated.groupby("animal_id").day.agg(["min", "max"])
    first = accelerated.animal_id.map(endpoints["min"])
    last = accelerated.animal_id.map(endpoints["max"])
    two_days = pd.Timedelta(days=2)
    early = accelerated.day.between(first, first + two_days)
    late = accelerated.day.between(last - two_days, last)
    numeric = accelerated.miss_distance.notna()
    if (early & late & numeric).any():
        raise ValueError("Panel D's early and late windows share a measured strike.")
    use = accelerated.loc[numeric & (early | late)].copy()
    use["period"] = np.where(early.loc[use.index], "early", "late")
    lo, hi = endpoints.loc[ANIMALS[0], ["min", "max"]]
    windows = {"early": (lo, lo + two_days), "late": (hi - two_days, hi)}
    return use, windows


def time_points(blocks, metric, calendar=None):
    points = blocks.loc[blocks.animal_id.eq(ANIMALS[0]) & blocks[metric].notna()].copy()
    if calendar is None:
        calendar = pd.TimedeltaIndex(points.day.unique()).sort_values()
    points = points.loc[points.day.isin(calendar)]
    points["observation_day"] = points.day.map({day: i for i, day in enumerate(calendar, 1)})
    return points.sort_values(["observation_day", "block_id"])


def condition_summary(frame, metric, condition, levels, *, bootstrap=True):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    groups = {}
    for animal in ANIMALS:
        by_animal = frame.loc[frame.animal_id.eq(animal)]
        groups[animal] = {}
        for level in levels:
            values = by_animal.loc[by_animal[condition].eq(level), metric].dropna().to_numpy()
            if len(values) < 2:
                raise ValueError(f"Insufficient {metric} observations for {animal}, {level}.")
            mean = values.mean()
            if bootstrap:
                bounds = bootstrap_mean_ci(np.sort(values), rng, samples=BOOTSTRAP_SAMPLES)
            else:
                sem = stats.sem(values)
                bounds = (mean - sem, mean + sem)
            groups[animal][level] = {"mean": mean, "bounds": bounds}
    return groups


def animal_p_values(data, metric, condition, first, second, test):
    results = {}
    for animal in ANIMALS:
        animal_data = data.loc[data.animal_id.eq(animal)]
        first_values = animal_data.loc[animal_data[condition].eq(first), metric]
        second_values = animal_data.loc[animal_data[condition].eq(second), metric]
        results[animal] = test(first_values, second_values).pvalue
    return results


def analyze_figure3(strikes, trials):
    by_block = strikes.groupby("block_id", as_index=False)
    labels = ["animal_id", "movement_type"]
    if by_block[labels].nunique()[labels].gt(1).any().any():
        raise ValueError("A Figure 3 block must have one animal and one movement phase.")
    blocks = by_block.agg(
        animal_id=("animal_id", "first"), movement_type=("movement_type", "first"),
        day=("day", "min"), miss_distance=("miss_distance", "mean"),
        strike_velocity=("strike_velocity", "mean"), prediction_angle=("prediction_angle", "mean"),
    )
    blocks["predictive_angle_deg"] = np.degrees(blocks.prediction_angle)
    days = strikes.loc[strikes.animal_id.eq(ANIMALS[0]) & strikes.strike_velocity.notna(), "day"]
    calendar = pd.TimedeltaIndex(days.unique()).sort_values()[:KINEMATIC_DAYS]
    early_late, windows = miss_comparison(strikes)
    time_series = {
        "C": time_points(blocks, "miss_distance"),
        "F": time_points(blocks, "strike_velocity", calendar),
        "H": time_points(blocks, "predictive_angle_deg", calendar),
    }
    summaries = {
        "D": {
            "groups": condition_summary(early_late, "miss_distance", "period", ["early", "late"]),
            "p_values": animal_p_values(early_late, "miss_distance", "period", "early", "late",
                                       mann_whitney_greater),
        },
        "E": {
            "groups": condition_summary(trials, "time_to_first_strike", "movement_type", PHASES[:2],
                                        bootstrap=False),
            "p_values": animal_p_values(trials, "time_to_first_strike", "movement_type",
                                       "circle_accelerate", "pre_circle", welch),
        },
    }
    for letter, metric in [("G", "strike_velocity"), ("I", "predictive_angle_deg")]:
        values = blocks.dropna(subset=[metric])
        summaries[letter] = {"groups": condition_summary(values, metric, "movement_type", PHASES)}
    return time_series, summaries, windows
