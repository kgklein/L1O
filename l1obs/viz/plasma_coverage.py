"""Point-only coverage diagnostics. The time transformation is confined to plotting."""
from datetime import timezone

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from l1obs.analysis.shocks.plasma_coverage import QUANTITIES, status
from l1obs.config import SPACECRAFT_COLORS

COLORS = {"good": "#097259", "caution": "#bb7300", "rejected": "#c33944",
          "invalid": "#7146ae", "fill": "#80858d"}


def _save(fig, path):
    for ext in (".png", ".pdf"):
        fig.savefig(path.with_suffix(ext), dpi=165, bbox_inches="tight",
                    metadata={"CreationDate": None} if ext == ".pdf" else None)
    plt.close(fig)


def plot_coverage(event, frames, results, rows, output, duration=5, relative=False):
    selected = [r for r in rows if r["minutes"] == duration]

    def decorate(ax, name, transform):
        color = SPACECRAFT_COLORS[name]
        for r in selected:
            if r["spacecraft"] == name and r["quantity"] == "density":
                ax.axvspan(transform(r["start"]), transform(r["end"]), color=color, alpha=.11)
        t = results[name]["arrival"]["crossing_time"]
        if t:
            ax.axvline(transform(pd.Timestamp(t)), color=color, ls="--", lw=1.2)
        ax.grid(axis="x", alpha=.18)

    fig, axes = plt.subplots(len(results), 1, squeeze=False, sharex=True,
                             figsize=(13, 2.3 * len(results) + 1.4), layout="constrained")
    for ax, (name, result) in zip(axes[:, 0], results.items()):
        decorate(ax, name, lambda x: x)
        frame = frames.get(name)
        pair = result["pairs"].get(duration, {})
        availability = "   ".join(f"{q} pair {'yes' if pair.get(q) else 'no'}" for q in QUANTITIES[:2])
        supported = result["usable_density_velocity_minutes"]
        availability += "   •   joint pairs (min) " + (", ".join(f"{d:g}" for d in supported) or "none")
        ax.set_title(f"{name}   •   {result['crossing_status'].replace('_', ' ')}   •   {availability}",
                     color=SPACECRAFT_COLORS[name], loc="left", fontsize=11)
        labels = []
        for y, q in zip([2, 1, 0], QUANTITIES):
            count = [f"{r['valid']}/{r['total']}" for r in selected
                     if r["spacecraft"] == name and r["quantity"] == q]
            labels.append(q.capitalize() + "   " + "   ".join(count))
            if frame is None:
                continue
            data = frame.loc[(frame.index >= event.start) & (frame.index < event.end)]
            states = status(data, q)
            for key, color in COLORS.items():
                times = states.index[states == key]
                ax.plot(times, np.full(len(times), y), "|", color=color, ms=14, mew=1.2)
        if frame is None:
            ax.text(.5, .5, "Missing product", transform=ax.transAxes, ha="center")
        ax.set(yticks=[2, 1, 0], yticklabels=labels, ylim=(-.6, 2.6), xlim=(event.start, event.end))
    axes[-1, 0].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M", tz=timezone.utc))
    axes[-1, 0].set_xlabel(f"UTC on {event.start.date()}   •   Blank intervals have no source epochs")
    axes[0, 0].legend(handles=[Line2D([], [], color=c, lw=5, label=k) for k, c in COLORS.items()],
                      loc="lower right", bbox_to_anchor=(1, 1.18), ncol=5, frameon=False)
    fig.suptitle(f"Native plasma quality    |    {duration:g} min windows    |    Valid / total before and after",
                 ha="left", x=.01)
    _save(fig, output / "plasma_quality")

    if "DSCOVR" in frames:
        data = frames["DSCOVR"]
        data = data.loc[(data.index >= event.start) & (data.index < event.end)]
        fig, axes = plt.subplots(3, 1, sharex=True, figsize=(12, 6), layout="constrained")
        for ax, q, field, label in zip(axes, QUANTITIES, ["np_cm3", "v_mag", "tp_k"],
                                       ["Density (cm$^{-3}$)", "|V| (km/s)", "Tp (K)"]):
            decorate(ax, "DSCOVR", lambda t: t)
            states = status(data, q)
            for key, color in COLORS.items():
                points = data.loc[states == key, field]
                if key in ("good", "caution"):
                    ax.plot(points.index, points, ".", color=color, ms=5)
                else:
                    ax.plot(points.index, np.full(len(points), .1), "|", color=color,
                            transform=ax.get_xaxis_transform())
            if not data[field].count():
                ax.set_yticks([])
                ax.text(.02, .65, "No approved measurements", transform=ax.transAxes)
            ax.set_ylabel(label)
            ax.set_xlim(event.start, event.end)
        axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M", tz=timezone.utc))
        axes[-1].set_xlabel(f"UTC on {event.start.date()}   •   Red ticks indicate rejected epochs. Amber points carry cautions.")
        fig.suptitle("DSCOVR   |   Native 20 s averages   |   " +
                     results["DSCOVR"]["crossing_status"].replace("_", " "))
        _save(fig, output / "dscovr_plasma")
    if not any(k in frames for k in ("WIND", "DSCOVR")):
        return
    fields = ["np_cm3", "v_mag", "vx_gse", "vy_gse", "vz_gse", "tp_k"]
    labels = ["Density (cm$^{-3}$)", "|V| (km/s)", "Vx (km/s)", "Vy (km/s)", "Vz (km/s)", "Tp (K)"]
    for rel in ([False, True] if relative else [False]):
        fig, axes = plt.subplots(6, 1, sharex=True, figsize=(13, 10), layout="constrained")
        for name in ("WIND", "DSCOVR"):
            if name not in frames or name not in results:
                continue
            a = results[name]["arrival"]
            if rel and not a["crossing_time"]:
                continue
            def transform(t):
                return (t - pd.Timestamp(a["crossing_time"])).total_seconds() / 60 if rel else t
            data = frames[name]
            if data.attrs["coordinate_system"] != "GSE":
                raise ValueError("Comparison requires source GSE axes")
            data = data.loc[(data.index >= event.start) & (data.index < event.end)]
            for ax, field, label in zip(axes, fields, labels):
                decorate(ax, name, transform)
                color = SPACECRAFT_COLORS[name]
                ax.plot(transform(data.index), data[field], ".", ms=3 if name == "WIND" else 5,
                        color=color, label=f"{name}  {results[name]['crossing_status'].replace('_',' ')}")
                if not data[field].count():
                    ax.text(.01, 1.04 if name == "WIND" else .85, f"{name}   no approved {label.split()[0]}",
                            color=color, transform=ax.transAxes, fontsize=9, bbox=dict(facecolor="white", edgecolor="none", alpha=.9))
                ax.set_ylabel(label)
        if not rel:
            axes[-1].set_xlim(event.start, event.end)
            axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M", tz=timezone.utc))
        axes[-1].set_xlabel("Minutes from each magnetic crossing (display only)" if rel
                            else f"UTC on {event.start.date()}")
        if axes[0].lines:
            axes[0].legend(loc="lower right", bbox_to_anchor=(1, 1), ncol=2, markerscale=2)
        fig.suptitle(f"Proton moments   |   Source GSE axes, origins unverified   |   Shading shows {duration:g} min windows")
        _save(fig, output / ("wind_dscovr_plasma" + ("_relative" if rel else "")))
