import gzip
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import xarray as xr

from l1obs.fetch.dscovr import SPEC, PRODUCT, _normalize
from l1obs.fetch.plasma import fetch_plasma_moments, EV_TO_K

DAY = pd.Timestamp("2026-04-01", tz="UTC")


def fixture(day=DAY, compressed=True):
    filename = f"oe_f3s_dscovr_s{day:%Y%m%d}000000_e{day:%Y%m%d}235959_p20260403000000_pub.nc"
    name = filename + (".gz" if compressed else "")
    entry = dict(product=PRODUCT, satellite="DSCOVR", instrument="FC", id=name,
                 file_link="https://archive.data.noaa.gov/" + name,
                 time_coverage_start=day.isoformat(),
                 time_coverage_end=(day + pd.Timedelta(seconds=86399)).isoformat())
    epochs = day.value // 10**6 + np.array([0, 20000, 60000, 86380000])
    ds = xr.Dataset(coords={"time": ("time", epochs.astype(float), dict(
        units="milliseconds since 1970-01-01T00:00:00Z", calendar="gregorian"))},
        attrs=dict(program="DSCOVR", instrument="Faraday Cup", id=filename,
                   time_coverage_resolution="PT20S", processing_level="Level 2", algorithmVersion="1.5"))
    for k in SPEC.quality:
        ds[k] = ("time", np.full(4, 3 if k == "sample_count" else 0, dtype="i2"))
    for k, value, units in [("proton_density", 5e6, "m^-3"), ("proton_temperature", 7, "eV"),
                            ("proton_speed", 500, "km/s"), ("proton_vx_gse", -400000, "m/s"),
                            ("proton_vy_gse", 30, "km/s"), ("proton_vz_gse", 0, "km/s"),
                            ("proton_vy_gsm", 42, "km/s")]:
        ds[k] = ("time", np.full(4, value, dtype=float),
                 dict(short_name=k, units=units, missing_value=-99999., valid_min=-1e7, valid_max=1e7,
                      _CoordinateSystems="Spase." + k[-3:].upper()))
    return ds, entry


class TestFC(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.entries, self.files = [], {}
        mock = patch("l1obs.fetch.ncei.urlopen", side_effect=self.open)
        self.network = mock.start()
        self.addCleanup(mock.stop)

    def open(self, url, timeout):
        if "/api/v1/files?" in url:
            self.assertIn("prod=f3s_dscovr&sat=DSCOVR", url)
            return io.BytesIO(json.dumps(dict(status=dict(code=200), data=self.entries)).encode())
        return io.BytesIO(self.files[url])

    def add(self, day=DAY, compressed=True):
        ds, entry = fixture(day, compressed)
        path = self.root / "source.nc"
        ds.to_netcdf(path, engine="netcdf4", format="NETCDF3_CLASSIC")
        content = path.read_bytes()
        if compressed:
            content = gzip.compress(content)
        entry["size_bytes"] = len(content)
        self.files[entry["file_link"]] = content
        self.entries.append(entry)
        return entry

    def fetch(self, start=DAY, end=DAY + pd.Timedelta(days=1), force=False):
        return fetch_plasma_moments("DSCOVR", start, end, self.root, force)

    def test_daily_selection_revision_and_units(self):
        e = self.add()
        old = e["id"].replace("p20260403", "p20260402")
        self.entries.extend([dict(e, id=old, file_link="https://example.org/" + old),
                             dict(e, product="fc1_dscovr"), dict(e, instrument="MAG")])
        result = self.fetch()
        df = result.df
        self.assertEqual(result.dataset_id, PRODUCT)
        self.assertEqual(df.attrs["source_metadata"][0]["global_attributes"]["algorithmVersion"], "1.5")
        self.assertEqual(df.attrs["source_metadata"][0]["id"], e["id"])
        self.assertEqual(df.index.name, "time")
        self.assertEqual(df.index.tolist(), [DAY + pd.Timedelta(seconds=s) for s in (0,20,60,86380)])
        self.assertEqual(df.np_cm3[DAY], 5)
        self.assertAlmostEqual(df.tp_k[DAY], 7 * EV_TO_K)
        self.assertEqual(df.vy_gse[DAY], 30)
        self.assertAlmostEqual(df.v_mag[DAY], np.hypot(400, 30))

    def test_half_open_midnight_plain_and_gzip(self):
        self.add()
        tomorrow = DAY + pd.Timedelta(days=1)
        self.add(tomorrow, False)
        df = self.fetch(tomorrow - pd.Timedelta(seconds=21), tomorrow + pd.Timedelta(seconds=20)).df
        self.assertEqual(df.index.tolist(), [tomorrow - pd.Timedelta(seconds=20), tomorrow])
        self.assertEqual(len(df.attrs["source_metadata"]), 2)

    def test_missing_day_and_bad_download(self):
        with self.assertRaisesRegex(RuntimeError, "No daily"):
            self.fetch()
        e = self.add()
        self.files[e["file_link"]] = b"x" * e["size_bytes"]
        with self.assertRaises(OSError):
            self.fetch()
        self.assertFalse(list(self.root.rglob("*.gz")))

    def test_cache_pair_raw_corruption_and_refresh(self):
        e = self.add()
        df = self.fetch().df
        self.network.reset_mock()
        pd.testing.assert_frame_equal(df, self.fetch().df)
        self.network.assert_not_called()
        next(self.root.rglob("*.json")).write_text("{}")
        self.fetch()
        self.assertEqual(self.network.call_count, 1)
        next(self.root.rglob(e["id"])).write_bytes(b"broken")
        self.fetch()
        self.assertEqual(self.network.call_count, 3)
        self.fetch(force=True)
        self.assertEqual(self.network.call_count, 5)

    def test_flags_independent_and_diagnostics(self):
        ds, entry = fixture()
        ds.bad_proton_density_flag[0] = 1
        ds.bad_proton_speed_flag[0] = 1
        ds.bad_proton_vy_gse_flag[1] = 1
        ds.proton_temperature[1] = -99999
        ds.proton_density[2] = 2e7
        ds.reduced_proton_quality_flag[2] = 1
        ds.fill_flag[3] = 1
        df, _, _ = _normalize(ds, entry)
        self.assertTrue(df.np_cm3_rejected.iloc[0] and np.isnan(df.np_cm3.iloc[0]))
        self.assertTrue(df.velocity_complete.iloc[0] and np.isnan(df.v_speed_source.iloc[0]))
        self.assertTrue(np.isnan(df.v_mag.iloc[1]) and np.isnan(df.tp_k.iloc[1]))
        self.assertTrue(df.np_cm3_invalid.iloc[2] and df.quality_caution.iloc[2])
        self.assertTrue(df.velocity_complete.iloc[2])
        self.assertTrue(df.source_missing.iloc[3] and not df.tp_k_rejected.iloc[3])
        self.assertTrue(np.isnan(df.tp_k.iloc[3]))

    def test_errors_cautions_and_flag_fill(self):
        ds, entry = fixture()
        ds.overall_quality[:] = [1, 2, 0, 0]
        ds.proton_peak_unresolved_flag[2] = 1
        ds.bad_proton_temperature_flag[3] = -127
        df, _, _ = _normalize(ds, entry)
        self.assertEqual(df.velocity_complete.tolist(), [True, False, False, True])
        self.assertEqual(df.tp_k.isna().tolist(), [False, True, True, True])

    def test_reject_malformed_and_contradictory_axes(self):
        ds, entry = fixture()
        for name in ("proton_density", "proton_vx_gse", "fill_flag"):
            broken = ds.copy()
            broken[name] = (("time", "axis"), np.ones((4, 3)))
            with self.assertRaisesRegex(ValueError, name):
                _normalize(broken, entry)
        for name, key, value in [("time", "units", "seconds"), ("proton_vx_gse", "_CoordinateSystems", "GSM"),
                                 ("proton_temperature", "units", "unknown")]:
            broken = ds.copy(deep=True)
            broken[name].attrs[key] = value
            with self.assertRaises(ValueError):
                _normalize(broken, entry)
        with self.assertRaises(ValueError):
            _normalize(ds.drop_vars("proton_vy_gse"), entry)
        with self.assertRaises(ValueError):
            _normalize(ds, dict(entry, id="different.nc"))
