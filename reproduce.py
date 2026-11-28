"""Fit and evaluate the article's two-stage probability forecasts on the documented feature tables."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

H = 24
CLOCK = np.arange(1, H)
ORIGIN_SPOT = [
    "ret", "past24", "vol24", "vol168", "spot_log_turnover_quote", "spot_log_count",
    "hour_sin", "hour_cos", "week_sin", "week_cos",
]
ORIGIN_CURVE = ORIGIN_SPOT + [
    "basis", "next_basis", "slope", "front_days_to_nominal_expiry", "next_days_to_nominal_expiry",
]
ONSET_FIELDS = {"spot": ORIGIN_SPOT, "curve": ORIGIN_CURVE}
SHARED = ORIGIN_SPOT + [
    "spot_short_vol_ratio", "spot_down_share", "spot_recent_low", "spot_drawdown",
    *(f"spot_move_{h}" for h in (3, 6, 12, 24)), "asset_eth", "rank_next",
]
LANDMARK_SPOT = SHARED + [
    "entry_spot_margin", "entry_spot_move1", "entry_spot_move3", "entry_spot_move6",
    "entry_spot_vol6", "entry_spot_vol24", "entry_spot_drawdown24",
]
LANDMARK_MARGIN = LANDMARK_SPOT + ["entry_basis_margin"]
FIELDS = {
    "spot": LANDMARK_SPOT,
    "margin": LANDMARK_MARGIN,
    "full": LANDMARK_MARGIN + [
        "entry_basis_move1", "entry_basis_move3", "entry_basis_move6", "entry_basis_vol24",
        "entry_slope", "entry_slope_change3", "entry_expiry_days",
    ],
}
PAIRS = (("full", "margin"), ("margin", "spot"), ("full", "spot"))
SCORES = ("duration_nll", "duration_rps", "additional_six_brier", "six_brier")
BASE_WEEK = pd.Timestamp("2025-12-29", tz="UTC")


def hazard_model(family):
    if family == "boost":
        return HistGradientBoostingClassifier(max_iter=90, learning_rate=.055, max_leaf_nodes=7,
                                              min_samples_leaf=60, l2_regularization=6.,
                                              early_stopping=False, random_state=11)
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                         LogisticRegression(C=.1, max_iter=600))


def design(x, rows, step, arrival=None):
    columns = [x[rows], (step/H)[:, None], np.log1p(step)[:, None]]
    if arrival is not None:
        columns.extend([(arrival/H)[:, None], (step/(H+1-arrival))[:, None]])
    return np.column_stack(columns)


def risk_set(duration, event):
    count = duration - (~event)
    row = np.repeat(np.arange(len(count)), count)
    start = np.repeat(np.cumsum(count)-count, count)
    step = np.arange(len(row)) - start + 1
    y = event[row] & (step == duration[row])
    return row, step, y


def fit_timing(entered):
    t = entered.arrival.to_numpy(dtype=int)
    rows, step, y = risk_set(t, t < H)
    x = entered[SHARED].to_numpy()
    return hazard_model("logit").fit(design(x, rows, step), y)


def hazards(model, x, steps, arrival=None):
    width = len(steps)
    rows = np.repeat(np.arange(len(x)), width)
    h = model.predict_proba(design(x, rows, np.tile(steps, len(x)),
                             arrival[rows] if arrival is not None else None))[:, 1]
    return h.reshape(len(x), width).clip(1e-10, 1-1e-10)


def arrival_mass(model, features):
    hazard = hazards(model, features, CLOCK)
    surv = np.column_stack([np.ones(len(hazard)), np.cumprod(1-hazard, axis=1)])
    mass = surv * np.column_stack([hazard, np.ones(len(hazard))])
    np.testing.assert_allclose(mass.sum(axis=1), 1., atol=1e-12, rtol=0)
    return mass


def conditional_scores(model, entered, fields):
    t = entered.arrival.to_numpy(dtype=int)
    d = entered.duration.to_numpy(dtype=int)
    seen = entered.exit_observed.to_numpy()
    h = hazards(model, entered[fields].to_numpy(), CLOCK, t)
    stay = np.cumprod(1-h, axis=1)
    sum_stay = (np.log1p(-h) * (CLOCK[None, :] < d[:, None])).sum(axis=1)
    log_exit = np.zeros(len(t))
    log_exit[seen] = np.log(h[np.where(seen)[0], d[seen]-1])
    valid = CLOCK[None, :] <= (H-t[:, None])
    loss = np.square(stay-(d[:, None] > CLOCK[None, :]))
    rps = (loss * valid).sum(axis=1) / np.maximum(valid.sum(axis=1), 1)
    # Confirm exact-exit categories plus the remaining right-censored category form a law.
    start = np.column_stack([np.ones(len(t)), stay[:, :-1]])
    remaining = np.column_stack([np.ones(len(t)), stay])[np.arange(len(t)), H-t]
    np.testing.assert_allclose((start*h*valid).sum(axis=1)+remaining, 1., atol=1e-12, rtol=0)
    return -sum_stay-log_exit, rps, stay[:, 4]


def fit_exit(data, family, fields):
    d = data.duration.to_numpy(dtype=int)
    t = data.arrival.to_numpy(dtype=int)
    row, hour, y = risk_set(d, data.exit_observed.to_numpy())
    return hazard_model(family).fit(design(data[fields].to_numpy(), row, hour, t[row]), y)


def score_duration(model, data, fields):
    nll, rps, six = conditional_scores(model, data, fields)
    t, d = data.arrival.to_numpy(dtype=int), data.duration.to_numpy(dtype=int)
    extra = np.prod(1-hazards(model, data[fields].to_numpy(), np.arange(1, 7), t), axis=1)
    e6, e7 = t <= H-5, t <= H-6
    return dict(duration_nll=nll, duration_rps=rps, six_brier=np.where(e6, (six-(d>=6))**2, np.nan),
                additional_six_brier=np.where(e7, (extra-(d>=7))**2, np.nan),
                six_probability=np.where(e6, six, np.nan), additional_six_probability=np.where(e7, extra, np.nan))


def block_interval(a, b, week):
    loss = pd.DataFrame({"a": a, "b": b, "week": week}).groupby("week")[["a", "b"]].sum().to_numpy()
    idx = np.random.default_rng(11).integers(len(loss), size=(4000, len(loss)))
    xa, xb = loss[idx].sum(axis=1).T
    changes = 1 - xa[xb > 0] / xb[xb > 0]
    lo, hi = np.quantile(changes, [.0125, .9875])
    return dict(skill=1-a.sum()/b.sum(), lo97_5=lo, hi97_5=hi, blocks=len(loss), n=len(a))


def week(clock, days=7):
    return (clock.dt.floor("D")-BASE_WEEK).dt.days.to_numpy() // days


def paired(result, a, b, score, clock, days=7):
    left, right = f"{a}_{score}", f"{b}_{score}"
    matched = result.dropna(subset=[left, right])
    x, y = matched[left].to_numpy(), matched[right].to_numpy()
    assert len(x) and np.isfinite(x).all() and np.isfinite(y).all() and y.sum() > 0
    return dict(fitted_loss=x.mean(), reference_loss=y.mean(), absolute=(y-x).mean(),
                **block_interval(x, y, week(matched[clock], days)))


def grouped(frame, clock):
    yield "pooled", frame
    yield from frame.groupby("part", sort=True)
    yield from frame.groupby("asset", sort=True)
    yield from frame.groupby("rank", sort=True)
    for (part, asset), group in frame.groupby(["part", "asset"]):
        yield f"{part}_{asset}", group
    if clock == "entry_information":
        yield "unique_entry", frame.sort_values("origin").drop_duplicates(["asset", "rank", "entry_bar"])


def duration_report(scored):
    rows = []
    for group, frame in grouped(scored, "entry_information"):
        for a, b in PAIRS:
            for s in SCORES:
                rows.append(dict(group=group, comparison=f"{a}_vs_{b}", score=s, block_days=7,
                                 **paired(frame, a, b, s, "entry_information")))
    for a, b in PAIRS:
        rows.append(dict(group="pooled", comparison=f"{a}_vs_{b}", score="duration_nll", block_days=14,
                         **paired(scored, a, b, "duration_nll", "entry_information", 14)))
    return pd.DataFrame(rows)


def calibration(p, y, model, endpoint, bins):
    valid = np.isfinite(p)
    group = np.minimum(np.searchsorted(bins[1:], p[valid], side="right"), len(bins)-2)
    frame = pd.DataFrame(dict(bin=group, p=p[valid], y=y[valid].astype(int)))
    summary = frame.groupby("bin", as_index=False).agg(n=("y", "size"), observed=("y", "mean"), predicted=("p", "mean"))
    summary["low"], summary["high"] = bins[summary.bin], bins[summary.bin + 1]
    return summary.assign(model=model, endpoint=endpoint)


def fit_onset(data):
    training = data.loc[data.part.eq("train")]
    return {
        (*key, name): make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, C=1))
        .fit(group[columns], group.first24)
        for key, group in training.groupby(["asset", "rank"])
        for name, columns in ONSET_FIELDS.items()
    }


def predict_onset(models, data):
    probabilities = pd.DataFrame(index=data.index, columns=list(ONSET_FIELDS), dtype=float)
    for key, group in data.groupby(["asset", "rank"]):
        for name, columns in ONSET_FIELDS.items():
            probabilities.loc[group.index, name] = models[(*key, name)].predict_proba(group[columns])[:, 1]
    assert probabilities.notna().all().all()
    return probabilities.curve.to_numpy(), probabilities.spot.to_numpy()


def fit_landmark(entered):
    return {
        "timing": fit_timing(entered),
        "exit": {name: fit_exit(entered, "boost", fields) for name, fields in FIELDS.items()},
    }


def score_holdout(data, entered, audit, onset, model, out):
    p1, spot_p1 = predict_onset(onset, data)
    start = data[["origin", "asset", "rank", "part", "first24", "arrival"]].copy()
    y = start.first24.to_numpy()
    clock_mass = arrival_mass(model["timing"], data[SHARED].to_numpy())
    timing = np.zeros(len(start))
    timing[y] = -np.log(clock_mass[np.flatnonzero(y), start.loc[y, "arrival"].to_numpy() - 1])
    start["clock_nll"] = np.where(y, timing, np.nan)
    for name, p in (("curve", p1), ("spot", spot_p1)):
        start[f"{name}_event_probability"] = p
        start[f"{name}_brier"] = (p-y)**2
        start[f"{name}_binary_nll"] = -np.log(np.clip(np.where(y, p, 1-p), 1e-12, 1))
        start[f"{name}_timing_nll"] = start[f"{name}_binary_nll"] + timing
        forecast_cdf = p[:, None] * np.cumsum(clock_mass, axis=1)
        start[f"{name}_arrival_rps"] = ((forecast_cdf - (start.arrival.to_numpy()[:, None] <= np.arange(1, H+1)))**2).mean(axis=1)
    outcomes = entered[["origin", "asset", "rank", "part", "entry_bar", "entry_information",
                        "duration", "arrival", "exit_observed"]].copy()
    for name, fit in model["exit"].items():
        for field, value in score_duration(fit, entered, FIELDS[name]).items():
            outcomes[f"{name}_{field}"] = value
        h = hazards(fit, entered[FIELDS[name]].to_numpy(), np.arange(1, 13), entered.arrival.to_numpy())
        survival = np.cumprod(1-h, axis=1)
        for u in (1, 2, 3, 4, 5, 6, 8, 10, 12):
            eligible = outcomes.arrival.le(H-u)
            outcomes[f"{name}_survive{u}"] = np.where(eligible, survival[:, u-1], np.nan)
        contribution = np.zeros(len(start))
        contribution[y] = outcomes[f"{name}_duration_nll"]
        start[f"{name}_joint_nll"] = start.curve_timing_nll + contribution
    assert np.array_equal(start.index[y], outcomes.index)
    results = duration_report(outcomes)
    initial, joint, counts = [], [], []
    for group, frame in grouped(start, "origin"):
        for s in ("brier", "binary_nll", "timing_nll", "arrival_rps"):
            initial.append(dict(group=group, score=s, **paired(frame, "curve", "spot", s, "origin")))
        for a, b in PAIRS:
            joint.append(dict(group=group, comparison=f"{a}_vs_{b}", score="joint_nll",
                              **paired(frame, a, b, "joint_nll", "origin")))
        counts.append(dict(group=group, origins=len(frame), entries=frame.first24.sum(),
                           mean_curve=frame.curve_event_probability.mean(), mean_spot=frame.spot_event_probability.mean(),
                           entry_rate=frame.first24.mean(), conditional_clock_nll=frame.clock_nll.mean()))
    for group, frame in grouped(outcomes, "entry_information"):
        eligible = frame.arrival.le(H-6)
        for row in counts:
            if row["group"] == group:
                break
        else:
            row = dict(group=group, entries=len(frame))
            counts.append(row)
        row.update(censored=int((~frame.exit_observed).sum()), eligible_six=int(eligible.sum()),
                   events_six=int(frame.loc[eligible, "duration"].ge(7).sum()))
    bins = np.array([0, .05, .10, .15, .20, .30, .40, .55, .75, 1.0])
    calibrations = [calibration(p1, y, "curve", "first24", bins),
                    calibration(spot_p1, y, "spot", "first24", bins)]
    curves = []
    for name in FIELDS:
        calibrations.append(calibration(outcomes[f"{name}_additional_six_probability"].to_numpy(),
                                        outcomes.duration.ge(7).to_numpy(), name, "six_after_entry", bins))
        for u in (1, 2, 3, 4, 5, 6, 8, 10, 12):
            pred = outcomes[f"{name}_survive{u}"].dropna()
            curves.append(dict(model=name, hours=u, n=len(pred), predicted=pred.mean(),
                               observed=outcomes.loc[pred.index, "duration"].gt(u).mean()))
    initial, joint, counts = map(pd.DataFrame, (initial, joint, counts))
    for name, table in (("duration", results), ("onset", initial), ("joint", joint), ("counts", counts),
                        ("fold_audit", audit), ("calibration", pd.concat(calibrations)), ("survival", pd.DataFrame(curves))):
        table.to_csv(out / f"{name}.csv", index=False)
    outcomes.to_parquet(out / "entry_scores.parquet")
    start.to_parquet(out / "origin_scores.parquet")



def score_development(origins, entries, onset, out):
    boundaries = pd.date_range("2025-01-01", "2026-01-01", freq="QS", tz="UTC")
    onset_rows, spell_rows = [], []
    for start, end in zip(boundaries[:-1], boundaries[1:], strict=True):
        training = entries.loc[entries.label_end.le(start)]
        sample = origins.loc[origins.origin.ge(start) & origins.label_end.le(end)]
        current = entries.loc[entries.origin.ge(start) & entries.label_end.le(end)]
        quarter = f"Q{start.quarter}"
        p1, p0 = predict_onset(onset, sample)
        y = sample.first24.to_numpy()
        assert y.sum() == len(current)
        onset_rows.append(dict(quarter=quarter, n=len(sample), entries=int(y.sum()),
                               curve_brier=np.square(p1-y).mean(), spot_brier=np.square(p0-y).mean()))
        row = current[["asset", "rank", "origin", "entry_bar", "entry_information"]].copy()
        row["quarter"] = quarter
        for name, fields in FIELDS.items():
            model = fit_exit(training, "boost", fields)
            for key, value in score_duration(model, current, fields).items():
                row[f"{name}_{key}"] = value
        spell_rows.append(row)
    cp = pd.concat(spell_rows, ignore_index=True)
    groups = [("all", cp), ("unique", cp.sort_values("origin").drop_duplicates(["asset", "rank", "entry_bar"]))]
    groups += list(cp.groupby("quarter"))
    results = []
    for period, group in groups:
        for s in ("duration_nll", "six_brier", "additional_six_brier"):
            for name, reference in (("margin", "spot"), ("full", "margin"), ("full", "spot")):
                x, y = f"{name}_{s}", f"{reference}_{s}"
                matched = group.dropna(subset=[x, y])
                weeks = (matched.entry_information.dt.floor("D") - pd.Timestamp("2024-12-30", tz="UTC")).dt.days // 7
                a, b = matched[x].to_numpy(), matched[y].to_numpy()
                results.append(dict(period=period, score=s, comparison=f"{name}_vs_{reference}",
                                    reference_loss=b.mean(), fitted_loss=a.mean(), absolute=(b-a).mean(),
                                    **block_interval(a, b, weeks.to_numpy())))
    pd.DataFrame(onset_rows).to_csv(out / "development_onset.csv", index=False)
    pd.DataFrame(results).to_csv(out / "development_duration.csv", index=False)


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=root / "data")
    parser.add_argument("--output", type=Path, default=root / "reproduced")
    args = parser.parse_args()
    paths = args.data
    args.output.mkdir(parents=True, exist_ok=True)
    development = pd.read_parquet(paths / "development_origins.parquet")
    entries = pd.read_parquet(paths / "development_entries.parquet")
    holdout = pd.read_parquet(paths / "holdout_origins.parquet")
    held_entries = pd.read_parquet(paths / "holdout_entries.parquet")
    cutoff = pd.Timestamp("2026-01-01", tz="UTC")
    assert development.label_end.max() <= cutoff <= holdout.origin.min()
    assert entries.label_end.max() <= cutoff <= held_entries.origin.min()
    assert development.part.eq("train").sum() == 51194
    assert (len(development), len(entries), len(holdout), len(held_entries)) == (85530, 9233, 28462, 4504)
    held_entries.index = holdout.index[holdout.first24]
    keys = ["origin", "asset", "rank", "arrival"]
    pd.testing.assert_frame_equal(holdout.loc[holdout.first24, keys], held_entries[keys])
    onset = fit_onset(development)
    landmark = fit_landmark(entries)
    audit = pd.read_csv(paths / "holdout_cohorts.csv")
    score_holdout(holdout, held_entries, audit, onset, landmark, args.output)
    score_development(development, entries, onset, args.output)
    print(f"Saved scores and tables to {args.output}")


if __name__ == "__main__":
    main()
