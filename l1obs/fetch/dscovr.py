"""SWPC Level 2 Faraday Cup daily averages via the NCEI portal."""
from __future__ import annotations

import gzip
import hashlib
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import xarray as xr

from . import ncei
from .models import FetchResult
from .plasma import _factor, json_metadata, load_plasma_cache, save_plasma_cache, utc_interval
from .variable_map import PLASMA_PRODUCTS

PRODUCT = "f3s_dscovr"
SPEC = PLASMA_PRODUCTS[PRODUCT]
GSE = ["vx_gse", "vy_gse", "vz_gse"]
POLICY = ("FC v1.1: reject fill/zero cycles, overall errors, non-science mode, lost, "
          "unresolved or out-of-range peaks and invalid required flags. Apply bad flags "
          "individually; scalar speed is independent. Retain suspect and reduced quality with caution.")


def _read(path, entry):
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        source = path
        if path.suffix == ".gz":
            source = Path(tmp) / "fc.nc"
            source.write_bytes(gzip.decompress(path.read_bytes()))
        with xr.open_dataset(source, engine="netcdf4", decode_times=False, mask_and_scale=False) as ds:
            return _normalize(ds, entry)


def _normalize(ds, entry):
    attrs = ds.attrs
    if (attrs.get("id") != entry["id"].removesuffix(".gz")
            or attrs.get("instrument") != "Faraday Cup" or attrs.get("program") != "DSCOVR"
            or attrs.get("processing_level") != "Level 2" or not attrs.get("algorithmVersion")
            or attrs.get("time_coverage_resolution") != "PT20S"):
        raise ValueError("Unexpected DSCOVR product, revision or resolution")
    used = SPEC.variables()
    used.update({name: name for name in ds if name.endswith("_flag")})
    for name in used.values():
        if name not in ds or ds[name].dims != ("time",) or ds[name].dtype.kind not in "ifu":
            raise ValueError(f"{name}: expected numeric (time,) variable")
    time = ds.time
    if (time.attrs.get("units") != "milliseconds since 1970-01-01T00:00:00Z"
            or time.attrs.get("calendar") != "gregorian"):
        raise ValueError("Unsupported FC time encoding")
    counts = ncei._values(time)
    if not np.isfinite(counts).all() or np.any(counts != np.floor(counts)):
        raise ValueError("Invalid FC millisecond count")
    index = pd.DatetimeIndex(pd.to_datetime(counts.astype("int64"), unit="ms", utc=True),
                             name="time").as_unit("ns")
    day = ncei._utc(entry["time_coverage_start"])
    if (index.empty or index.hasnans or index.has_duplicates or not index.is_monotonic_increasing
            or index[0] < day or index[-1] >= day + pd.Timedelta(days=1)):
        raise ValueError("Invalid or out-of-day FC timestamps")
    flags = [k for k in used if k.endswith("_flag") or k in ("sample_count", "overall_quality")]
    df = pd.DataFrame({k: ds[k].values.copy() for k in flags}, index=index)
    quality = ncei._values(ds.overall_quality)
    cycles = ncei._values(ds.sample_count)
    df["source_missing"] = (df.fill_flag == 1) | (cycles == 0)
    bad = (~np.isin(quality, [0, 1]) | ~np.isin(cycles, np.arange(1, 76)))
    for k in SPEC.quality:
        if k.endswith("_flag") and not k.startswith("bad_"):
            values = ncei._values(ds[k])
            bad |= ~np.isin(values, [0, 1] if k == "reduced_proton_quality_flag" else [0])
    df["quality_caution"] = (quality == 1) | (df.reduced_proton_quality_flag == 1)
    for key in flags:
        if key.startswith(("low_proton_", "proton_velocity_", "proton_density_convergence",
                           "proton_temperature_convergence", "large_flow_angle", "unexpected_peak",
                           "possible_second", "proton_peak_unbounded", "proton_alpha_confusion",
                           "old_packet", "future_packet")):
            df["quality_caution"] |= df[key] != 0
    conversions = {}
    fields = {"np_cm3": SPEC.density, "tp_k": SPEC.temperature,
              "v_speed_source": "proton_speed", **dict(zip(GSE, SPEC.vector))}
    for field, name in fields.items():
        var = ds[name]
        if not {"valid_min", "valid_max", "missing_value"} <= var.attrs.keys():
            raise ValueError(f"{name}: missing FC validity metadata")
        if field in GSE and (not var.attrs.get("_CoordinateSystems", "").endswith(".GSE")
                             or var.attrs.get("short_name") != name):
            raise ValueError(f"Unverified GSE component {name}")
        kind = {"np_cm3": "density", "tp_k": "temperature"}.get(field, "velocity")
        conversions[name] = _factor(var, kind)
        values = ncei._values(var) * conversions[name]
        rejected = bad | (ncei._values(ds[f"bad_{name}_flag"]) != 0)
        df[field + "_invalid"] = ~np.isfinite(values)
        df[field + "_rejected"] = rejected & ~df.source_missing
        df[field] = np.where(rejected | df.source_missing, np.nan, values)
    df["velocity_complete"] = np.isfinite(df[GSE]).all(axis=1)
    df["v_mag"] = np.linalg.norm(df[GSE], axis=1)
    metadata = json_metadata(dict(global_attributes=attrs, unit_conversion_factors=conversions,
                                  variables={k: ds[k].attrs for k in used.values()}))
    return df, metadata, used


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _daily(entry, directory, force):
    raw = directory / entry["id"]
    check = raw.with_suffix(raw.suffix + ".sha256")
    if not force and raw.exists() and raw.stat().st_size == entry["size_bytes"] and check.exists() and check.read_bytes() == _digest(raw).encode():
        try:
            return _read(raw, entry), _digest(raw)
        except (OSError, ValueError, EOFError):
            pass
    # Validate in staging before replacing a previously good raw file.
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        staged = ncei._download(entry, Path(tmp), True)
        if staged.stat().st_size != entry["size_bytes"]:
            raise ValueError(f"Wrong file size for {raw.name}")
        data = _read(staged, entry)
        digest = _digest(staged)
        pair = Path(tmp) / "digest"
        pair.write_text(digest)
        staged.replace(raw)
        pair.replace(check)
        return data, digest


def _current(directory, source):
    raw = directory / source["id"]
    prefix = source["id"].split("_p", 1)[0]
    return (raw.is_file() and _digest(raw) == source["sha256"]
            and not any(other.name > raw.name for other in directory.glob(prefix + "_p*_pub.nc*")
                        if other.suffix in (".gz", ".nc")))


def fetch_fc(start, end, cache_dir, force=False):
    start, end = utc_interval(start, end)
    directory = cache_dir / "ncei" / PRODUCT
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{PRODUCT}_plasma_v1_{start.value}_{end.value}.parquet"
    cached = None if force else load_plasma_cache(path, PRODUCT)
    if cached is not None:
        meta = cached.df.attrs
        if (meta.get("quality_policy") == POLICY and meta.get("request_start") == start.isoformat()
                and meta.get("request_end") == end.isoformat() and meta.get("source_metadata")
                and all(_current(directory, s)
                        for s in meta["source_metadata"])):
            return cached
    frames, sources = [], []
    for entry in ncei._discover(start, end, product=PRODUCT, satellite="DSCOVR"):
        (frame, info, mapping), digest = _daily(entry, directory, force)
        if frames and used != mapping:
            raise ValueError("Inconsistent FC schema across days")
        used = mapping
        frames.append(frame)
        sources.append(dict(entry, sha256=digest, **info))
    df = pd.concat(frames)
    df = df.loc[(df.index >= start) & (df.index < end)].copy()
    if df.empty:
        raise RuntimeError("No f3s_dscovr samples in requested interval")
    units = dict.fromkeys(df, "dimensionless")
    units.update(np_cm3="cm^-3", tp_k="K", **dict.fromkeys(GSE + ["v_mag", "v_speed_source"], "km/s"))
    rejected = df[[k + "_rejected" for k in ["np_cm3", "tp_k", *GSE]]].any(axis=1)
    warnings = [f"{k} asserted on all populated records" for k in SPEC.quality if k.startswith("bad_")
                and (~df.source_missing).any() and df.loc[~df.source_missing, k].eq(1).all()]
    df.attrs = dict(schema="plasma_v1", dataset_id=PRODUCT, provider="NCEI", native_cadence=True,
                    resampled=False, units=units, coordinate_system="GSE", velocity_origin=SPEC.origin,
                    velocity_components=GSE, v_mag_definition="norm of complete source GSE vector",
                    temperature_definition=SPEC.temperature_definition, time_shift_seconds=0,
                    timestamp_convention=SPEC.timestamp_convention, source_metadata=sources,
                    quality_policy=POLICY, quality_rejected_records=int(rejected.sum()),
                    warnings=warnings, used_vars=used, request_start=start.isoformat(),
                    request_end=end.isoformat(), retrieved_at_utc=pd.Timestamp.now(tz="UTC").isoformat())
    result = FetchResult(df, PRODUCT, used)
    save_plasma_cache(result, path)
    return result
