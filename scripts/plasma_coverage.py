"""Read prepared plasma and inspect sampling at each member's own magnetic crossing."""
import argparse
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path

import pandas as pd

from l1obs.analysis.shocks.arrivals import build_arrival_table
from l1obs.analysis.shocks.data import load_event_data
from l1obs.analysis.shocks.event import load_event, spacecraft_key
from l1obs.analysis.shocks.plasma_coverage import Criteria, assess
from l1obs.analysis.shocks.reporting import write_csv, write_json
from l1obs.fetch.magnetic import fetch_magnetic_field
from l1obs.fetch.plasma import PLASMA_MISSIONS, load_plasma_cache
from l1obs.viz.plasma_coverage import plot_coverage


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("event", type=Path)
    parser.add_argument("--spacecraft", nargs="+", type=spacecraft_key, default=["WIND", "DSCOVR", "IMAP"])
    parser.add_argument("--plasma", type=Path)
    parser.add_argument("--mag-cache", type=Path, help="Use mission magnetic fetchers instead of event manifest")
    parser.add_argument("--minutes", type=float, nargs="+", default=[2, 5, 10])
    parser.add_argument("--offsets", type=Path, help="JSON per mission with before_s and after_s")
    parser.add_argument("--relative", action="store_true")
    parser.add_argument("--outdir", type=Path)
    args = parser.parse_args(argv)
    event = load_event(args.event)
    if not set(args.spacecraft) <= set(event.spacecraft) or len(set(args.spacecraft)) != len(args.spacecraft):
        parser.error("Select unique event members")
    event = replace(event, spacecraft=tuple(args.spacecraft))
    output = args.outdir or event.output_dir / "plasma_coverage"
    output.mkdir(parents=True, exist_ok=True)
    path = args.plasma or Path(event.inputs["manifest"]).with_name("plasma_inputs.json")
    manifest = json.loads(path.read_text())
    if manifest.get("schema") != "l1o_native_plasma_v1":
        parser.error("Expected a prepared native plasma manifest")
    inputs = [args.event, path]
    frames, errors, magnetic_sources = {}, {}, {}
    for name in event.spacecraft:
        entry = manifest["spacecraft"].get(name, {})
        if entry.get("status") != "available":
            errors[name] = entry.get("error", "No available manifest entry")
            continue
        table = path.parent / entry["path"]
        if entry["dataset_id"] != PLASMA_MISSIONS.get(name):
            raise ValueError(f"{name}: inconsistent plasma product")
        result = load_plasma_cache(table, entry["dataset_id"])
        if result is None:
            errors[name] = "Missing or corrupt plasma pair"
            continue
        if (pd.Timestamp(result.df.attrs["request_start"]) >= event.end
                or pd.Timestamp(result.df.attrs["request_end"]) <= event.start):
            errors[name] = "Plasma pair outside event"
            continue
        frames[name] = result.df
        inputs.extend([table, table.with_suffix(".json")])
    if args.mag_cache:
        magnetic = {}
        for name in event.spacecraft:
            field = fetch_magnetic_field(name, event.start, event.end, args.mag_cache)
            magnetic[name] = field.df
            magnetic_sources[name] = dict(dataset_id=field.dataset_id,
                pandas_hash_sha256=hashlib.sha256(pd.util.hash_pandas_object(field.df).values.tobytes()).hexdigest())
    else:
        data = load_event_data(event)
        magnetic, magnetic_sources = data.magnetic, data.provenance
        inputs.append(Path(event.inputs["manifest"]))
    arrivals, _ = build_arrival_table(event, magnetic)
    offsets = {}
    if args.offsets:
        offsets = {spacecraft_key(k): v for k, v in json.loads(args.offsets.read_text()).items()}
        inputs.append(args.offsets)
    criteria = Criteria()
    results, rows, preview = assess(arrivals.to_dict("records"), frames, args.minutes, offsets, criteria)
    duration = 5 if 5 in args.minutes else args.minutes[0]
    root = Path(__file__).resolve().parents[1]
    modules = ["scripts/plasma_coverage.py", "l1obs/analysis/shocks/plasma_coverage.py",
               "l1obs/analysis/shocks/arrivals.py", "l1obs/viz/plasma_coverage.py",
               "l1obs/fetch/dscovr.py", "l1obs/fetch/plasma.py", "l1obs/fetch/variable_map.py"]
    summary = dict(event_id=event.event_id, start=event.start, end=event.end, spacecraft=results,
                   unavailable=errors, minutes=args.minutes, offsets=offsets, default_offset_s=30,
                   criteria=asdict(criteria), plotted_minutes=duration, magnetic=magnetic_sources,
                   hashes={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
                   code_sha256={m: hashlib.sha256((root / m).read_bytes()).hexdigest() for m in modules},
                   pandas_version=pd.__version__, windows=rows)
    write_json(output / "coverage_summary.json", summary)
    write_csv(output / "coverage_windows.csv", rows)
    write_csv(output / "plasma_states_preview.csv", preview)
    plot_coverage(event, frames, results, rows, output, duration, args.relative)
    for name, result in results.items():
        print(name, result["crossing_status"], "density + velocity pairs (min)",
              result["usable_density_velocity_minutes"] or "none")


if __name__ == "__main__":
    main()
