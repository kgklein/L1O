"""Native plasma diagnostics with separate velocity frames and explicit gaps."""
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

from l1obs.config import SPACECRAFT_COLORS
from l1obs.fetch.plasma import PLASMA_MISSIONS
from l1obs.fetch.variable_map import PLASMA_PRODUCTS


def gap_segments(frame, cadence_seconds, gap_factor=5):
    """Split at missing observation intervals; invalid values remain NaN breaks."""
    boundaries = np.flatnonzero(np.diff(frame.index.asi8) / 1e9 > gap_factor * cadence_seconds) + 1
    return [part for part in np.split(np.arange(len(frame)), boundaries) if len(part)]


def plot_plasma_comparison(frames: dict, start, end, output: Path, crossings: dict | None = None):
    """Save PNG/PDF. Columns separate GSE/source velocities from Sun-relative RTN."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    for mission, frame in frames.items():
        spec = PLASMA_PRODUCTS[PLASMA_MISSIONS[mission]]
        if frame.attrs.get("coordinate_system") != spec.frame or (mission == "IMAP" and frame.attrs.get("velocity_origin") != "Sun"):
            raise ValueError(f"{mission}: diagnostic requires verified {spec.frame} metadata")
    fig, axes = plt.subplots(6, 2, sharex=True, figsize=(15, 14), squeeze=False)
    group = "Wind / ACE / DSCOVR" if "DSCOVR" in frames else "Wind / ACE"
    axes[0, 0].set_title(f"{group}: source GSE velocity (no origin correction)")
    axes[0, 1].set_title("IMAP: Sun-frame RTN velocity — GSE unavailable")
    rows = [["np_cm3", "vx_gse", "vy_gse", "vz_gse", "v_mag", "tp_k"],
            ["np_cm3", "vr_rtn_sun", "vt_rtn_sun", "vn_rtn_sun", "v_mag", "tp_k"]]
    labels = [["Proton density (cm$^{-3}$)", "Vx GSE (km/s)", "Vy GSE (km/s)",
               "Vz GSE (km/s)", "|V GSE| (km/s)", "Tp (K); ACE radial (1,1)"],
              ["Proton density (cm$^{-3}$)", "VR Sun RTN (km/s)", "VT Sun RTN (km/s)",
               "VN Sun RTN (km/s)", "|V Sun RTN| (km/s)", "Scalar fitted Tp (K)"]]
    for mission in PLASMA_MISSIONS:
        if mission == "DSCOVR" and mission not in frames:
            continue
        col = int(mission == "IMAP")
        if mission not in frames:
            axes[0, col].text(0.02, 0.92 if mission != "ACE" else 0.82,
                              f"{mission}: unavailable", transform=axes[0, col].transAxes)
            continue
        frame = frames[mission]
        spec = PLASMA_PRODUCTS[PLASMA_MISSIONS[mission]]
        window = frame.loc[(frame.index >= start) & (frame.index <= end)]
        for row, field in enumerate(rows[col]):
            if mission == "DSCOVR" and not window[field].count():
                axes[row, col].text(.02, .05, "DSCOVR unavailable after screening",
                                    transform=axes[row, col].transAxes, color=SPACECRAFT_COLORS[mission],
                                    bbox=dict(facecolor="white", edgecolor="none", alpha=.9))
            for i, indices in enumerate(gap_segments(window, spec.cadence_seconds, 1.5 if mission == "DSCOVR" else 5)):
                axes[row, col].plot(window.index[indices], window[field].iloc[indices],
                                    color=SPACECRAFT_COLORS[mission], linewidth=0.9,
                                    marker=".", markersize=2,
                                    label=mission + (" (radial T)" if mission == "ACE" and row == 5 else "")
                                    if i == 0 else None)
        if crossings and mission in crossings:
            crossing = pd.Timestamp(crossings[mission])
            if crossing.tz is None:
                crossing = crossing.tz_localize("UTC")
            for ax in axes[:, col]:
                ax.axvline(crossing, color=SPACECRAFT_COLORS[mission], alpha=.5, linestyle=":")
    for col in range(2):
        for row in range(6):
            ax = axes[row, col]
            ax.set_ylabel(labels[col][row])
            ax.set_xlim(start, end)
            ax.grid(alpha=.25)
            if ax.get_legend_handles_labels()[0]:
                ax.legend(loc="best", fontsize=8)
        axes[-1, col].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M", tz=start.tz))
        axes[-1, col].set_xlabel("Time (UTC)")
    fig.suptitle(f"Native proton moments | {start.date()} | frames and origins kept separate\n"
                 "ACE temperature is radial; Wind source moment temperature; IMAP scalar fit. "
                 "Lines break at invalid samples and gaps (>5 cadences, >1.5 for DSCOVR).", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, .95))
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".pdf"):
        fig.savefig(output.with_suffix(suffix), dpi=180)
    plt.close(fig)
