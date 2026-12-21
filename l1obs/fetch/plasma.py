"""Native proton moments, normalized from CDAWeb and NCEI.

GSE is deliberately unavailable for IMAP. RTN rotation alone cannot turn a
Sun-relative velocity into an Earth-relative shock-frame comparison.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
from cdasws.datarepresentation import DataRepresentation

from .models import FetchResult
from .variable_map import PLASMA_PRODUCTS

log = logging.getLogger(__name__)
EV_TO_K = 1.602176634e-19 / 1.380649e-23  # exact SI e/k_B
PLASMA_MISSIONS = {"WIND": "WI_PM_3DP", "ACE": "AC_H0_SWE",
                  "IMAP": "IMAP_SWAPI_L3A_PROTON-SW", "DSCOVR": "f3s_dscovr"}
IMAP_BITS = {2: "bad_fit", 3: "fit_error", 4: "preliminary_mag", 15: "predictive_ephemeris"}


def utc_interval(start, end):
    def utc(value):
        t = pd.Timestamp(value)
        if pd.isna(t):
            raise ValueError("Plasma interval cannot contain NaT")
        return t.tz_localize("UTC") if t.tz is None else t.tz_convert("UTC")
    start, end = utc(start), utc(end)
    if start >= end:
        raise ValueError("Plasma start must precede end")
    return start, end


def fetch_plasma_moments(spacecraft: str, start: pd.Timestamp, end: pd.Timestamp,
                         cache_dir: Path, force: bool = False) -> FetchResult:
    """Return native proton moments on [start, end), with scientific metadata.

    Naive request times are UTC. ACE tp_k is radial, not isotropic. IMAP's
    vr_rtn_sun/vt_rtn_sun/vn_rtn_sun and v_mag are Sun-relative; GSE is NaN.
    No time shifts, interpolation, or resampling are performed.
    """
    from .cdaweb import fetch_cdaweb_dataset
    name = spacecraft.strip().upper()
    if name not in PLASMA_MISSIONS:
        raise ValueError(f"Native plasma support is limited to WIND, ACE, IMAP, DSCOVR; got {spacecraft!r}")
    dataset = PLASMA_MISSIONS[name]
    if PLASMA_PRODUCTS[dataset].provider == "NCEI":
        from .dscovr import fetch_fc
        return fetch_fc(start, end, Path(cache_dir), force)
    return fetch_cdaweb_dataset(dataset, start, end, Path(cache_dir), force=force)


def json_metadata(value):
    """Lossless ordinary metadata types; encode nonfinite attribute values as null."""
    if isinstance(value, dict):
        return {str(k): json_metadata(v) for k, v in value.items()}
    if isinstance(value, (np.ndarray, list, tuple)):
        return [json_metadata(v) for v in value]
    if isinstance(value, np.generic):
        return json_metadata(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _factor(variable, kind):
    units = str(variable.attrs.get("UNITS", variable.attrs.get("units", ""))).strip().lower()
    units = units.replace(" ", "").replace("³", "^3")
    factors = {
        "density": {"#/cc": 1., "#/cm3": 1., "#/cm^3": 1., "cm^-3": 1., "cm-3": 1.,
                    "1/cm^3": 1., "n/cc": 1., "m^-3": 1e-6, "m-3": 1e-6,
                    "1/m^3": 1e-6, "#/m^3": 1e-6},
        "velocity": {"km/s": 1., "km/sec": 1., "kms^-1": 1., "m/s": 1e-3},
        "temperature": {"k": 1., "kelvin": 1., "degreesk": 1., "ev": EV_TO_K},
    }
    if units not in factors[kind]:
        raise ValueError(f"{variable.name}: missing or unsupported {kind} units {units!r}")
    return factors[kind][units]


def _fetch_plasma(cdas, dataset_id, start, end):
    # Import shared validity masking without constructing a second client.
    from .cdaweb import _mask_invalid
    product = PLASMA_PRODUCTS[dataset_id]
    used = product.variables()
    requested = list(dict.fromkeys(v for k, v in used.items() if k != "time"))
    response = cdas.get_data(dataset_id, requested, start.to_pydatetime(), end.to_pydatetime(),
                             dataRepresentation=DataRepresentation.XARRAY)
    if not isinstance(response, tuple) or len(response) != 2 or not isinstance(response[0], dict):
        raise RuntimeError(f"[{dataset_id}] Expected CDAWeb (status, xarray dataset) response")
    status, data = response
    http = status.get("http", {}).get("status_code")
    service = status.get("cdas", {})
    if http != 200 or data is None or service.get("error"):
        raise RuntimeError(f"[{dataset_id}] No usable plasma product for {start} to {end} "
                           f"(HTTP {http}; {service})")
    try:
        import xarray as xr
        if not isinstance(data, xr.Dataset):
            raise ValueError("response data must be an xarray.Dataset")
        required = [product.time, product.density, product.vector, product.temperature, *product.quality]
        missing = [name for name in required if name not in data]
        if missing:
            raise ValueError(f"Missing required variables: {', '.join(missing)}")
        time = data[product.time]
        # cdasws/cdflib has already decoded CDF_EPOCH/TT2000. Never interpret
        # an undecoded numeric CDF epoch as Unix nanoseconds.
        if time.ndim != 1 or np.issubdtype(time.dtype, np.number):
            raise ValueError("time must be a decoded one-dimensional datetime coordinate")
        index = pd.DatetimeIndex(pd.to_datetime(time.values, utc=True), name="time")
        if len(index) == 0 or index.hasnans or index.has_duplicates or not index.is_monotonic_increasing:
            raise ValueError("time must be nonempty, unique, increasing and without NaT")
        warnings = list(service.get("warning", []))
        arrays, conversions, variable_metadata = {}, {}, {}
        for name in requested:
            if name not in data:
                warnings.append(f"Optional source variable {name} absent")
                continue
            var = data[name]
            vector = name in (product.vector, "proton_sw_velocity_rtn")
            shape = (len(index), 3) if vector else (len(index),)
            if var.shape != shape or var.dims[0] != time.dims[0]:
                raise ValueError(f"{name}: must align with {product.time} and have shape {shape}")
            if var.attrs.get("DEPEND_0", product.time) != product.time:
                raise ValueError(f"{name}: DEPEND_0 does not match {product.time}")
            if vector:
                pointer = var.attrs.get("LABL_PTR_1")
                if pointer and pointer in data:
                    labels = [str(v).strip().upper() for v in data[pointer].values]
                    expected = (["VXGSE_PROTN_S/C", "VYGSE_PROTN_S/C", "VZGSE_PROTN_S/C"]
                                if dataset_id == "WI_PM_3DP" else
                                ["VX (GSE)", "VY (GSE)", "VZ (GSE)"]
                                if dataset_id == "AC_H0_SWE" else
                                ["VP SUN R", "VP SUN T", "VP SUN N"]
                                if name == product.vector else ["VP SC R", "VP SC T", "VP SC N"])
                    if labels != expected:
                        raise ValueError(f"{name}: unexpected component labels {labels}; expected {expected}")
            variable_metadata[name] = {"dimensions": list(var.dims), "attributes": json_metadata(var.attrs)}
            for attr in ("VALIDMIN", "VALIDMAX"):
                if attr not in var.attrs:
                    warnings.append(f"{name} lacks {attr}; no corresponding bound applied")
            values = _mask_invalid(var, dataset_id)
            if name not in product.quality:
                kind = ("density" if name == product.density else "temperature"
                        if name == product.temperature else "velocity")
                factor = _factor(var, kind)
                conversions[name] = factor
                values *= factor
            arrays[name] = values
        df = pd.DataFrame({"np_cm3": arrays[product.density],
                           "vx_gse": np.nan, "vy_gse": np.nan, "vz_gse": np.nan,
                           "v_mag": np.linalg.norm(arrays[product.vector], axis=1),
                           "tp_k": arrays[product.temperature]}, index=index)
        components = ("vx_gse", "vy_gse", "vz_gse") if product.frame == "GSE" else (
            "vr_rtn_sun", "vt_rtn_sun", "vn_rtn_sun")
        for c, values in zip(components, arrays[product.vector].T):
            df[c] = values
        for column, name in product.optional:
            if name not in arrays:
                continue
            if column == "velocity_rtn_sc":
                for c, values in zip(("vr_rtn_sc", "vt_rtn_sc", "vn_rtn_sc"), arrays[name].T):
                    df[c] = values
            else:
                df[column] = arrays[name]
        if dataset_id == "AC_H0_SWE":
            df["tp_radial_k"] = df.tp_k
            bad = np.zeros(len(df), dtype=bool)
            policy = "CDF FILLVAL/VALIDMIN/VALIDMAX; no proton quality flag in this product"
        elif dataset_id == "WI_PM_3DP":
            df["source_valid"] = arrays["VALID"]
            df["source_gap"] = arrays["GAP"]
            bad = (arrays["VALID"] != 1) | (arrays["GAP"] != 0)
            policy = "require VALID=1 and GAP=0; missing flags reject moments"
        else:
            flags = arrays["swp_flags"]
            valid_flags = np.isfinite(flags) & (flags == np.floor(flags)) & (flags >= 0) & (flags <= 65534)
            bits = np.where(valid_flags, flags, 0).astype(np.uint16)
            df["swp_flags"] = np.where(valid_flags, flags, np.nan)
            for bit, meaning in IMAP_BITS.items():
                df[f"flag_{meaning}"] = np.where(valid_flags, ((bits & (1 << bit)) != 0).astype(float), np.nan)
            unknown = bits & (65535 ^ sum(1 << bit for bit in IMAP_BITS))
            df["flag_reserved_bits"] = np.where(valid_flags, unknown, np.nan)
            bad = ~valid_flags | ((bits & ((1 << 2) | (1 << 3))) != 0)
            for bit, meaning in IMAP_BITS.items():
                count = int(((bits & (1 << bit)) != 0).sum())
                if count:
                    warnings.append(f"swp_flags {meaning} (bit {bit}): {count} records")
            if np.any(unknown):
                warnings.append(f"swp_flags reserved bits: {int((unknown != 0).sum())} records retained with caution")
            warnings.append("IMAP GSE velocity unavailable: no validated rotation and velocity-origin correction")
            policy = "reject bits 2/3 or invalid flag; retain bits 4/15 and reserved bits with explicit cautions"
        science = [c for c in df if not c.startswith(("source_", "flag_")) and c != "swp_flags"]
        df.loc[bad, science] = np.nan
        df = df.loc[(df.index >= start) & (df.index < end)].copy()
        if df.empty:
            raise ValueError("no native samples in requested half-open interval")
        units = {c: ("cm^-3" if c == "np_cm3" else "K" if c.startswith("tp_") else "km/s") for c in science}
        units.update({c: "dimensionless" for c in df if c not in units})
        metadata = {
            "schema": "plasma_v1", "dataset_id": dataset_id, "provider": "CDAWeb",
            "native_cadence": True, "resampled": False, "units": units,
            "coordinate_system": product.frame, "velocity_origin": product.origin,
            "velocity_components": list(components), "v_mag_definition": f"norm of complete {product.frame} vector; {product.origin}",
            "temperature_definition": product.temperature_definition,
            "timestamp_convention": product.timestamp_convention,
            "time_attributes": json_metadata(time.attrs), "time_shift_seconds": 0,
            "source_metadata": json_metadata(data.attrs), "variable_metadata": variable_metadata,
            "unit_conversion_factors": conversions, "quality_policy": policy,
            "quality_rejected_records": int(bad[(index >= start) & (index < end)].sum()),
            "warnings": warnings, "used_vars": {k: v for k, v in used.items() if v in data},
            "request_start": start.isoformat(), "request_end": end.isoformat(),
            "retrieved_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        }
        df.attrs = metadata
        for warning in warnings:
            log.warning("[%s] %s", dataset_id, warning)
        return FetchResult(df, dataset_id, metadata["used_vars"])
    except (TypeError, ValueError, IndexError, KeyError, OverflowError) as exc:
        raise RuntimeError(f"[{dataset_id}] Malformed plasma product: {exc}") from exc


def save_plasma_cache(result: FetchResult, path: Path):
    """Atomic individual files; digest detects interrupted/mixed pairs."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = []
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".parquet", delete=False) as f:
            table = Path(f.name)
        temporary.append(table)
        result.df.to_parquet(table)
        metadata = {"schema": "plasma_v1", "dataset_id": result.dataset_id,
                    "used_vars": result.used_vars, "attributes": result.df.attrs,
                    "sha256": hashlib.sha256(table.read_bytes()).hexdigest()}
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, suffix=".json", delete=False) as f:
            sidecar = Path(f.name)
            temporary.append(sidecar)
            json.dump(json_metadata(metadata), f, indent=2, allow_nan=False)
            f.write("\n")
        os.replace(table, path)
        os.replace(sidecar, path.with_suffix(".json"))
    finally:
        for p in temporary:
            p.unlink(missing_ok=True)


def load_plasma_cache(path: Path, dataset_id: str) -> FetchResult | None:
    """Ignore incomplete/corrupt caches and retrieve afresh instead of guessing."""
    if not path.exists() and not path.with_suffix(".json").exists():
        return None
    try:
        metadata = json.loads(path.with_suffix(".json").read_text())
        if (metadata["schema"] != "plasma_v1" or metadata["dataset_id"] != dataset_id
                or metadata["sha256"] != hashlib.sha256(path.read_bytes()).hexdigest()):
            raise ValueError("schema, dataset or SHA256 mismatch")
        df = pd.read_parquet(path)
        if json_metadata(df.attrs) != metadata["attributes"]:
            raise ValueError("Parquet/sidecar provenance mismatch")
        df.attrs = metadata["attributes"]
        if (df.attrs.get("schema") != "plasma_v1" or not isinstance(df.index, pd.DatetimeIndex)
                or str(df.index.tz) != "UTC" or df.index.name != "time"
                or df.empty or df.index.hasnans or df.index.has_duplicates or not df.index.is_monotonic_increasing
                or not {"np_cm3", "vx_gse", "vy_gse", "vz_gse", "v_mag", "tp_k"}.issubset(df.columns)
                or df.attrs.get("dataset_id") != dataset_id
                or df.attrs.get("used_vars") != metadata["used_vars"]):
            raise ValueError("invalid normalized cache schema/index")
        log.info("[%s] plasma cache hit: %s", dataset_id, path.name)
        return FetchResult(df, dataset_id, metadata["used_vars"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        log.warning("[%s] Ignoring incomplete or corrupt plasma cache %s: %s", dataset_id, path, exc)
        return None
