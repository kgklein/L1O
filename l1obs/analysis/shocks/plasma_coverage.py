"""Native sampling support around magnetic arrivals. No shock parameter estimation."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd

from l1obs.fetch.variable_map import PLASMA_PRODUCTS
from .event import positive, utc

QUANTITIES = ("density", "velocity", "temperature")


@dataclass(frozen=True)
class Criteria:
    min_samples: int = 4
    min_fraction: float = .75
    min_span_fraction: float = .65
    max_gap_cadences: float = 3


def fields(frame, quantity):
    return {"density": ["np_cm3"], "velocity": frame.attrs["velocity_components"],
            "temperature": ["tp_k"]}[quantity]


def status(frame, quantity):
    """Disjoint sample categories. Input must be a quality-masked native table."""
    columns = fields(frame, quantity)
    zero = pd.Series(False, index=frame.index)
    missing = frame.get("source_missing", zero)
    rejected = zero.copy()
    caution = frame.get("quality_caution", zero).copy()
    if "source_valid" in frame:
        rejected = frame.source_valid.ne(1) | frame.source_gap.ne(0)
    elif "swp_flags" in frame:
        rejected = frame.swp_flags.isna() | frame.flag_bad_fit.ne(0) | frame.flag_fit_error.ne(0)
        caution = frame[["flag_preliminary_mag", "flag_predictive_ephemeris",
                         "flag_reserved_bits"]].ne(0).any(axis=1)
    else:
        for c in columns:
            rejected |= frame.get(c + "_rejected", zero)
    invalid = ~np.isfinite(frame[columns]).all(axis=1)
    return pd.Series(np.select([missing, rejected, invalid, caution],
                               ["fill", "rejected", "invalid", "caution"], default="good"),
                     index=frame.index)


def windows(arrival, minutes=(2, 5, 10), before_s=30, after_s=30):
    """Offsets from crossing to near edges, bounded below by half the ramp."""
    t = utc(arrival["crossing_time"])
    ramp = arrival.get("ramp_duration_s")
    half = 0 if pd.isna(ramp) else float(ramp) / 2
    for duration in minutes:
        width = pd.Timedelta(minutes=positive(duration, "minutes"))
        for side, seconds in (("upstream", before_s), ("downstream", after_s)):
            offset = pd.Timedelta(seconds=max(half, positive(seconds, "exclusion")))
            start = t - offset - width if side == "upstream" else t + offset
            yield dict(minutes=duration, side=side, start=start, end=start + width)


def measure(frame, quantity, window, crossing, criteria=Criteria()):
    """Return support and dispersion separately. Vector statistics share complete rows."""
    start, end = window["start"], window["end"]
    row = dict(window, quantity=quantity, total=0, valid=0, fraction=None, state="missing_product")
    if frame is None:
        return row, {}
    data = frame.loc[(frame.index >= start) & (frame.index < end)]
    labels = status(data, quantity)
    good = labels.isin(["good", "caution"])
    values = data.loc[good, fields(data, quantity)].copy()
    if quantity == "velocity":
        values["v_mag"] = np.linalg.norm(values, axis=1)
    times = values.index
    n = len(times)
    span = (times[-1] - times[0]).total_seconds() if n else 0
    gaps = np.diff(times.as_unit("ns").asi8) / 1e9
    gap = float(max(gaps)) if len(gaps) else None
    width = (end - start).total_seconds()
    cadence = PLASMA_PRODUCTS[frame.attrs["dataset_id"]].cadence_seconds
    limit = criteria.max_gap_cadences * cadence
    edges = max((times[0] - start).total_seconds(), (end - times[-1]).total_seconds()) if n else width
    fraction = n / len(data) if len(data) else None
    nearest = times[np.argmin(abs(times - crossing))] if n else None
    counts = {k: int(labels.eq(k).sum()) for k in ("fill", "rejected", "invalid", "caution")}
    state = "usable"
    if not n and counts["rejected"]:
        state = "quality_rejected"
    elif n < criteria.min_samples:
        state = "insufficient_samples"
    elif (fraction < criteria.min_fraction or span / width < criteria.min_span_fraction
          or edges > limit or (gap is not None and gap > limit)):
        state = "limited_coverage"
    elif quantity == "velocity" and frame.attrs.get("coordinate_system") != "GSE":
        state = "unverified_frame"
    quality = ("no_epochs" if not len(data) else "mixed" if 0 < n < len(data) else
               "no_valid" if not n else "caution" if counts["caution"] else "good")
    row.update(source_quality=quality, total=len(data), valid=n, fraction=fraction, state=state, **counts,
               first=times[0] if n else None, last=times[-1] if n else None,
               nearest=nearest, nearest_s=(nearest - crossing).total_seconds() if n else None,
               span_s=span, span_fraction=span / width, max_internal_gap_s=gap,
               max_edge_gap_s=edges, cadence_s=cadence, frame=frame.attrs["coordinate_system"],
               origin=frame.attrs["velocity_origin"])
    stats = {}
    for name, series in values.items():
        median = series.median() if n else None
        stats[name] = dict(median=median, mean=series.mean() if n else None,
                           std=series.std() if n > 1 else None,
                           mad=(series - median).abs().median() if n else None)
    return row, stats


def assess(arrivals, frames, minutes=(2, 5, 10), offsets=None, criteria=Criteria()):
    """Evaluate matched durations independently per spacecraft, without accepting proposals."""
    results, rows, preview = {}, [], []
    for arrival in arrivals:
        name = arrival["spacecraft"]
        frame = frames.get(name)
        crossing = arrival.get("crossing_time")
        result = results[name] = dict(arrival=arrival, pairs={}, usable_density_velocity_minutes=[])
        result["product"] = "available" if frame is not None else "missing_product"
        if frame is not None:
            meta = frame.attrs
            spec = PLASMA_PRODUCTS[meta["dataset_id"]]
            axes = ["vx_gse", "vy_gse", "vz_gse"] if spec.frame == "GSE" else [
                "vr_rtn_sun", "vt_rtn_sun", "vn_rtn_sun"]
            if (meta.get("resampled") or not meta.get("native_cadence")
                    or meta["coordinate_system"] != spec.frame or meta["velocity_components"] != axes
                    or meta["velocity_origin"] != spec.origin):
                raise ValueError(f"{name}: incompatible native cadence or velocity metadata")
            result["metadata"] = {k: frame.attrs[k] for k in (
                "dataset_id", "coordinate_system", "velocity_origin", "velocity_components",
                "quality_policy", "temperature_definition", "timestamp_convention", "units")}
        if pd.isna(crossing):
            result["crossing_status"] = "no_crossing"
            continue
        kind = "accepted" if arrival["accepted"] else "provisional_crossing"
        result["crossing_status"] = kind
        for window in windows(arrival, minutes, **(offsets or {}).get(name, {})):
            duration = window["minutes"]
            pair = result["pairs"].setdefault(duration, dict.fromkeys(QUANTITIES, True))
            for q in QUANTITIES:
                row, stats = measure(frame, q, window, utc(crossing), criteria)
                row.update(spacecraft=name, crossing_status=kind, crossing_time=crossing)
                rows.append(row)
                pair[q] &= row["state"] == "usable"
                for field, numbers in stats.items():
                    preview.append(dict(row, field=field, units=frame.attrs["units"][field], **numbers))
        result["usable_density_velocity_minutes"] = [
            d for d, pair in result["pairs"].items() if pair["density"] and pair["velocity"]]
    return results, rows, preview
