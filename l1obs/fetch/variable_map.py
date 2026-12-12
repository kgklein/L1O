from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MagneticProduct:
    time: str
    vector: str
    magnitude: str
    cadence_seconds: float
    quality: str | None = None

    def variables(self) -> dict[str, str]:
        variables = {"time": self.time, "B_GSE": self.vector, "B_MAG": self.magnitude}
        if self.quality is not None:
            variables["quality"] = self.quality
        return variables


MAGNETIC_PRODUCTS = {
    "WI_H0_MFI": MagneticProduct("Epoch3", "B3GSE", "B3F1", 3),
    "AC_H3_MFI": MagneticProduct("Epoch", "BGSEc", "Magnitude", 1),
    "DSCOVR_H0_MAG": MagneticProduct("Epoch1", "B1GSE", "B1F1", 1, "FLAG1"),
    "IMAP_MAG_L2_NORM-GSE": MagneticProduct("epoch", "b_gse", "magnitude", 0.5, "quality_flags"),
}


@dataclass(frozen=True)
class PlasmaProduct:
    """Audited CDAWeb proton moments; no candidate-name resolution."""

    time: str
    density: str
    vector: str
    temperature: str
    cadence_seconds: float
    frame: str
    origin: str
    temperature_definition: str
    timestamp_convention: str
    quality: tuple[str, ...] = ()
    # (normalized output, archive variable); these are optional on response.
    optional: tuple[tuple[str, str], ...] = ()

    def variables(self) -> dict[str, str]:
        return {"time": self.time, "density": self.density, "velocity": self.vector,
                "temperature": self.temperature,
                **{name: name for name in self.quality}, **dict(self.optional)}


PLASMA_PRODUCTS = {
    "WI_PM_3DP": PlasmaProduct(
        "Epoch", "P_DENS", "P_VELS", "P_TEMP", 3, "GSE",
        "source GSE velocity; no additional velocity-origin correction applied",
        "onboard proton moment temperature; source does not further specify tensor definition",
        "center of spin interval", ("VALID", "GAP")),
    "AC_H0_SWE": PlasmaProduct(
        "Epoch", "Np", "V_GSE", "Tpr", 64, "GSE",
        "source GSE velocity; no additional velocity-origin correction applied",
        "radial (1,1) component of proton temperature tensor; not isotropic",
        "beginning of interval (source Epoch CATDESC); no shift applied",
        optional=(("v_speed_source", "Vp"),)),
    "IMAP_SWAPI_L3A_PROTON-SW": PlasmaProduct(
        "epoch", "proton_sw_density", "proton_sw_velocity_rtn_sun",
        "proton_sw_temperature", 60, "RTN", "Sun",
        "scalar proton temperature from forward-modeled Maxwellian fit",
        "center of window; TT2000 decoded to UTC by cdasws/cdflib", ("swp_flags",),
        (("v_speed_sun_source", "proton_sw_speed_sun"),
         ("v_speed_sc_source", "proton_sw_speed"),
         ("velocity_rtn_sc", "proton_sw_velocity_rtn"))),
}

# Candidate names (ordered by preference). We will pick the first that exists.
# If none exist, we raise an error that prints available variables.

VAR_CANDIDATES = {
    # Magnetic field vector
    "B_RTN": [
        "BRTN", "B_RTN", "B_RTN_GSE", "B_RTN_GSM",  # some datasets
        "B_RTN_VEC", "B_RTN_VECTOR",
    ],
    "B_GSE": [
        "BGSE", "B_GSE", "B_GSE_VEC", "B_GSE_VECTOR",
        "B_x_GSE", "B_y_GSE", "B_z_GSE",
    ],
    # Velocity vector
    "V_GSE": [
        "VGSE", "V_GSE", "V_GSE_VEC", "V_GSE_VECTOR",
        "Vx_GSE", "Vy_GSE", "Vz_GSE",
    ],
    "V_RTN": [
        "VRTN", "V_RTN", "V_RTN_VEC", "V_RTN_VECTOR",
    ],
    # Scalars
    "NP": ["Np", "N_p", "DENSITY", "proton_density", "N_P"],
    "TP": ["Tp", "T_p", "TEMP", "proton_temperature", "T_P"],
}

# Per dataset, what "logical variables" we want.
# Registered magnetic/plasma products use exact specifications above.
# Only out-of-scope legacy plasma datasets retain candidate-based resolution.
DATASET_LOGICAL_VARS = {
    # ACE
    "AC_H3_MFI": ["B_GSE", "B_MAG"],
    "AC_H0_SWE": ["NP", "TP", "V_GSE"],  # often V is in GSE; we'll convert to pseudo-RTN later

    # Wind
    "WI_H0_MFI": ["B_GSE", "B_MAG"],
    "WI_PM_3DP": ["NP", "TP", "V_GSE"],

    # DSCOVR
    "DSCOVR_H0_MAG": ["B_GSE", "B_MAG"],
    "DSCOVR_H1_FC":  ["NP", "TP", "V_GSE"],

    # IMAP
    "IMAP_MAG_L2_NORM-GSE": ["B_GSE", "B_MAG"],

    # SOHO
    "SOHO_CELIAS-PM_30S": ["NP", "TP", "V_GSE"],  # may not have all; we’ll handle gracefully
}
