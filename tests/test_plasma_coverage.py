import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from l1obs.analysis.shocks.event import Event
from l1obs.analysis.shocks.plasma_coverage import assess, windows, measure
from l1obs.analysis.shocks.reporting import write_json
from l1obs.fetch.variable_map import PLASMA_PRODUCTS
from l1obs.viz.plasma_coverage import plot_coverage

T = pd.Timestamp("2026-04-01 11:20Z")


class CoverageTests(unittest.TestCase):
    def setUp(self):
        self.a = dict(spacecraft="WIND", crossing_time=T.isoformat(), accepted=False, ramp_duration_s=8)
        index = pd.date_range(T - pd.Timedelta(minutes=6), periods=241, freq="3s", name="time")
        self.f = pd.DataFrame(dict(np_cm3=np.where(index < T, 4., 9.), tp_k=50000., vx_gse=-400.,
                                   vy_gse=0., vz_gse=0., v_mag=400., source_valid=1, source_gap=0), index=index)
        spec = PLASMA_PRODUCTS["WI_PM_3DP"]
        self.f.attrs = dict(dataset_id="WI_PM_3DP", native_cadence=True, coordinate_system="GSE",
                            velocity_origin=spec.origin, velocity_components=["vx_gse","vy_gse","vz_gse"],
                            timestamp_convention=spec.timestamp_convention, quality_policy="VALID and GAP",
                            temperature_definition=spec.temperature_definition,
                            units={k: "km/s" for k in self.f} | {"np_cm3":"cm^-3", "tp_k":"K"})
        self.frames = {"WIND": self.f}
        self.up, self.down = windows(self.a, [2])

    def test_ramp_and_asymmetric_offsets(self):
        up, down = windows(dict(self.a, ramp_duration_s=80), [2], 10, 60)
        self.assertEqual(up["end"], T - pd.Timedelta(seconds=40))
        self.assertEqual(down["start"], T + pd.Timedelta(minutes=1))
        self.assertEqual(down["end"], T + pd.Timedelta(minutes=3))

    def test_half_open_statistics_and_invalid_vector(self):
        self.f.loc[self.up["start"], ["np_cm3","source_valid"]] = [500., 0]
        self.f.loc[self.up["end"], "np_cm3"] = 1000
        self.f.loc[self.up["start"] + pd.Timedelta(seconds=3), "vy_gse"] = np.nan
        row, stats = measure(self.f, "density", self.up, T)
        self.assertEqual((row["valid"], row["total"], row["nearest_s"]), (39, 40, -33))
        self.assertEqual(stats["np_cm3"], dict(median=4., mean=4., std=0., mad=0.))
        row, _ = measure(self.f, "velocity", self.up, T)
        self.assertEqual((row["valid"], row["invalid"], row["rejected"]), (38, 1, 1))

    def test_sparse_empty_and_internal_hole(self):
        for frame in [self.f.iloc[:0], self.f.loc[[self.up["start"]]]]:
            row, _ = measure(frame, "density", self.up, T)
            self.assertEqual(row["state"], "insufficient_samples")
            self.assertIsNone(row["max_internal_gap_s"])
        frame = self.f.loc[abs(self.f.index - T + pd.Timedelta(seconds=90)) > pd.Timedelta(seconds=12)]
        row, _ = measure(frame, "velocity", self.up, T)
        self.assertEqual(row["state"], "limited_coverage")
        self.assertEqual(row["max_internal_gap_s"], 30)

    def test_large_quality_gap_straddles_crossing(self):
        self.f.loc[abs(self.f.index - T) < pd.Timedelta(minutes=4), "source_gap"] = 1
        results, rows, preview = assess([self.a], self.frames)
        self.assertFalse(results["WIND"]["usable_density_velocity_minutes"])
        self.assertEqual(rows[0]["state"], "quality_rejected")
        self.assertIsNone(preview[0]["median"])
        self.assertEqual(rows[6]["state"], "limited_coverage")

    def test_manual_provisional_and_missing_file(self):
        manual = dict(self.a, accepted=True, crossing_time=(T + pd.Timedelta(seconds=3)).isoformat())
        snapshot = manual.copy()
        result, rows, _ = assess([manual, dict(self.a, spacecraft="ACE")], self.frames, [2])
        self.assertEqual(result["WIND"]["crossing_status"], "accepted")
        self.assertEqual(result["WIND"]["usable_density_velocity_minutes"], [2])
        self.assertEqual(manual, snapshot)
        self.assertEqual(rows[-1]["state"], "missing_product")
        self.assertEqual(rows[-1]["crossing_status"], "provisional_crossing")
        self.assertEqual(rows[0]["origin"], self.f.attrs["velocity_origin"])
        self.f.attrs["coordinate_system"] = "GSM"
        with self.assertRaisesRegex(ValueError, "velocity metadata"):
            assess([manual], self.frames)

    def test_repeatable_report_and_figures(self):
        event = Event("synthetic", self.f.index[0], self.f.index[-1], ("WIND",), Path("."))
        with TemporaryDirectory() as tmp:
            files = []
            for _ in range(2):
                results, rows, _ = assess([self.a], self.frames, [2])
                write_json(Path(tmp) / "summary.json", dict(results=results, rows=rows))
                plot_coverage(event, self.frames, results, rows, Path(tmp), 2)
                files.append({p.name: p.read_bytes() for p in Path(tmp).iterdir()})
            self.assertEqual(files[0], files[1])
            self.assertEqual(len(json.loads(files[0]["summary.json"])["rows"]), 6)
            self.assertIn("plasma_quality.pdf", files[0])
            self.assertIn("wind_dscovr_plasma.png", files[0])
