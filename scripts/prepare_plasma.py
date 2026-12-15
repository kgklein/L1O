#!/usr/bin/env python3
"""Prepare independent native plasma tables, provenance, availability and diagnostics.

Install L1O first (python -m pip install -e .). A failed mission does not discard
successful products; the command returns 1 and records failures in its manifest.
The magnetic/position manifest is never changed.
"""
from __future__ import annotations

import argparse
from datetime import date
import json
import logging
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from l1obs.fetch.plasma import fetch_plasma_moments, save_plasma_cache, PLASMA_MISSIONS
from l1obs.fetch.variable_map import PLASMA_PRODUCTS
from l1obs.viz.plasma import plot_plasma_comparison

log = logging.getLogger("prepare_plasma")


def summarize(frame):
    """Describe observations without clipping, interpolation, or plausibility repairs."""
    columns = frame.attrs["velocity_components"]
    time = frame.index
    differences = np.diff(time.asi8) / 1e9
    nominal = PLASMA_PRODUCTS[frame.attrs["dataset_id"]].cadence_seconds
    gaps = [{"after": time[i].isoformat(), "before": time[i+1].isoformat(), "seconds": float(delta)}
            for i, delta in enumerate(differences) if delta > 5 * nominal]
    groups = {"density": ["np_cm3"], "velocity": columns, "temperature": ["tp_k"]}
    fractions, valid_gaps, valid_counts, masked_gaps = {}, {}, {}, {}
    for label, fields in groups.items():
        valid = np.isfinite(frame[fields].to_numpy()).all(axis=1)
        fractions[label] = float(valid.mean())
        valid_counts[label] = int(valid.sum())
        valid_times = time[valid]
        valid_gaps[label] = (float(np.max(np.diff(valid_times.asi8)) / 1e9) if len(valid_times) > 1 else None)
        intervals = np.diff(valid_times.asi8) / 1e9
        masked_gaps[label] = [{"after": valid_times[i].isoformat(), "before": valid_times[i+1].isoformat(),
                               "seconds": float(delta)} for i, delta in enumerate(intervals) if delta > 5 * nominal]
    ranges = {}
    for field in ["np_cm3", *columns, "v_mag", "tp_k"]:
        values = frame[field].dropna()
        ranges[field] = {"min": float(values.min()), "median": float(values.median()), "max": float(values.max())} if len(values) else None
    return {"native_samples": len(frame), "first": time[0].isoformat(), "last": time[-1].isoformat(),
            "median_cadence_seconds": float(np.median(differences)) if len(differences) else None,
            "valid_fractions": fractions, "valid_sample_counts": valid_counts,
            "native_time_gaps_gt_5_nominal_cadences": gaps,
            "valid_sample_gaps_gt_5_nominal_cadences": masked_gaps,
            "longest_interval_between_valid_samples_seconds": valid_gaps,
            "ranges": ranges, "quality_rejected_records": frame.attrs["quality_rejected_records"],
            "warnings": frame.attrs["warnings"]}


def prepare_day(day, spacecraft, cachedir, outdir, force=False):
    start = pd.Timestamp(day, tz="UTC")
    end = start + pd.Timedelta(days=1)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    manifest = {"schema": "l1o_native_plasma_v1", "start": start.isoformat(), "end": end.isoformat(),
                "spacecraft": {}}
    frames = {}
    for mission in spacecraft:
        dataset = PLASMA_MISSIONS[mission]
        entry = {"dataset_id": dataset}
        try:
            result = fetch_plasma_moments(mission, start, end, Path(cachedir), force=force)
            path = outdir / f"{mission.lower()}_plasma.parquet"
            save_plasma_cache(result, path)
            frames[mission] = result.df
            entry.update(status="available", path=path.name, metadata=path.with_suffix(".json").name,
                         cadence_seconds=PLASMA_PRODUCTS[dataset].cadence_seconds,
                         units=result.df.attrs["units"], coordinate_system=result.df.attrs["coordinate_system"],
                         velocity_origin=result.df.attrs["velocity_origin"],
                         source_metadata=result.df.attrs["source_metadata"], summary=summarize(result.df))
            if mission == "DSCOVR":
                entry["summary"]["flag_counts"] = {
                    k: int(result.df[k].eq(1).sum()) for k in result.df if k.endswith("_flag")}
                entry["summary"]["fill_records"] = int(result.df.source_missing.sum())
            log.info("%s: %d native samples, %s through %s", mission, len(result.df), result.df.index[0], result.df.index[-1])
        except Exception as exc:
            entry.update(status="unavailable", error=str(exc))
            log.error("%s: %s", mission, exc)
        manifest["spacecraft"][mission] = entry
    # Even partial availability is an explicit, useful reproducible result.
    path = outdir / "plasma_inputs.json"
    temporary = path.with_suffix(".json.part")
    temporary.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)
    return manifest, frames


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", type=date.fromisoformat, default=date(2026, 4, 1))
    parser.add_argument("--spacecraft", nargs="+", choices=list(PLASMA_MISSIONS), default=list(PLASMA_MISSIONS))
    parser.add_argument("--cachedir", type=Path, default=Path("cache"))
    parser.add_argument("--outdir", type=Path)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument("--plot-start", help="UTC ISO timestamp; default DATE 10:45")
    parser.add_argument("--plot-end", help="UTC ISO timestamp; default DATE 12:15")
    parser.add_argument("--crossings", type=Path, help="Optional JSON mapping spacecraft to proposed UTC timestamps, drawn unchanged")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(levelname)s: %(message)s")
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    logging.getLogger("PIL").setLevel(logging.WARNING)
    outdir = args.outdir or args.cachedir / "constellation" / args.date.isoformat()
    manifest, frames = prepare_day(args.date, args.spacecraft, args.cachedir, outdir, args.force)
    if not args.no_plot and frames:
        start = pd.Timestamp(args.plot_start or f"{args.date}T10:45:00Z")
        end = pd.Timestamp(args.plot_end or f"{args.date}T12:15:00Z")
        if start.tz is None:
            start = start.tz_localize("UTC")
        if end.tz is None:
            end = end.tz_localize("UTC")
        if start >= end:
            parser.error("--plot-start must precede --plot-end")
        crossings = json.loads(args.crossings.read_text()) if args.crossings else None
        plot_plasma_comparison(frames, start, end, outdir / "plasma_comparison", crossings)
    print(f"Wrote: {outdir / 'plasma_inputs.json'}")
    return int(any(e["status"] != "available" for e in manifest["spacecraft"].values()))


if __name__ == "__main__":
    sys.exit(main())
