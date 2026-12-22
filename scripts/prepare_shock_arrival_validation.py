#!/usr/bin/env python3
"""Offline review products for 20260401_shock; never accepts arrivals or fits a front.

Run: MPLBACKEND=Agg python scripts/prepare_shock_arrival_validation.py
Uses the existing event loader, detector and plotting infrastructure.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd

from l1obs.analysis.shocks.event import load_event
from l1obs.analysis.shocks.data import load_event_data, native_cadence
from l1obs.analysis.shocks.arrivals import build_arrival_table
from l1obs.analysis.shocks.visualization import plot_inspection, save_figure, _broken_profile

ROOT = Path(__file__).resolve().parents[1]
# Relative to the unshifted archive-label proposal: closed intervals, seconds.
REFERENCES = ((-50, -20, 20, 50), (-45, -15, 15, 45), (-60, -30, 30, 60))


def epoch(t, cadence):
    # Model localization is not a measurement with millisecond precision.
    return t.round('s' if cadence >= 3 else '100ms').isoformat()


def measure(frame, center, refs, cadence):
    t = (frame.index - center).total_seconds().to_numpy()
    b = frame.b_mag.to_numpy(float)
    a, z, c, d = refs
    up = b[(t >= a) & (t <= z) & np.isfinite(b)]
    down = b[(t >= c) & (t <= d) & np.isfinite(b)]
    if min(len(up), len(down)) < 3:
        raise ValueError('Insufficient reference samples')
    u, v = float(np.median(up)), float(np.median(down))
    if v <= u:
        raise ValueError('No positive reference jump')
    # Reject NaNs and missing-sample gaps even where the detector's 3-cadence
    # tolerance would allow them. No resampling or gap interpolation.
    valid = (np.isfinite(b[:-1]) & np.isfinite(b[1:]) &
             (np.diff(t) <= 1.5 * cadence))
    def cross(fraction, near):
        level = u + fraction * (v-u)
        k = np.flatnonzero(valid & (b[:-1] < level) & (b[1:] >= level) &
                           (t[:-1] >= -20) & (t[1:] <= 20))
        if not len(k):
            raise ValueError(f'No supported {fraction:.0%} crossing within +/-20 s')
        times = t[k] + (level-b[k])/(b[k+1]-b[k])*np.diff(t)[k]
        j = np.argmin(abs(times-near))
        return float(times[j]), int(k[j]), len(k)
    t50, k50, count = cross(.5, 0)
    t10, k10, _ = cross(.1, t50)
    t90, k90, _ = cross(.9, t50)
    if not t10 <= t50 <= t90 or not valid[k10:k90+1].all():
        raise ValueError('Nonordered thresholds or interrupted ramp')
    return dict(t10=t10, t50=t50, t90=t90, upstream=u, downstream=v,
                n_up=len(up), n_down=len(down), count50=count,
                before=frame.index[k50].isoformat(), after=frame.index[k50+1].isoformat(),
                spacing=t[k50+1]-t[k50])


def main():
    event = load_event(ROOT / 'examples/events/20260401_shock.json')
    data = load_event_data(event)
    proposals, detections = build_arrival_table(event, data.magnetic)
    out = event.output_dir / 'manual_validation'
    out.mkdir(parents=True, exist_ok=True)
    rows, details = [], {}
    for proposal in proposals.to_dict('records'):
        name = proposal['spacecraft']
        frame = data.magnetic[name]
        cadence = native_cadence(frame)
        offset = proposal['proposal_timestamp_offset_s']
        proposed = pd.Timestamp(proposal['crossing_time'])
        center = proposed - pd.Timedelta(seconds=offset)
        measures = [measure(frame, center, refs, cadence) for refs in REFERENCES]
        m = measures[0]
        sensitivity = max(abs(x['t50']-m['t50']) for x in measures)
        duration = m['t90']-m['t10']
        # Conservative review half-width, NOT a calibrated statistical sigma.
        # Unverified start/center convention: one half-bin allowance. This
        # cannot bound unknown absolute or shared clock errors.
        convention = 0 if name == 'SOLAR-1' else cadence/2
        halfwidth = max(cadence/2, m['spacing']/2, duration/2) + sensitivity + convention
        halfwidth = float(np.ceil(halfwidth) if cadence >= 10 else np.ceil(halfwidth*10)/10)
        delta = m['t50']
        flags = []
        if abs(delta) > max(cadence, halfwidth):
            flags.append('SUBSTANTIAL disagreement (>max(native cadence, review half-width))')
        if any(x['count50'] > 1 for x in measures):
            flags.append('multiple local 50% upcrossings')
        if name == 'ADITYA-L1':
            flags.append('SPECIAL ATTENTION: 10 s averaged ramp; start/center unresolved (+5 s if start); common-front identity needs review')
        if not flags:
            flags.append('locally clear magnitude transition; no substantial proposal disagreement')
        flags.append('absolute clock accuracy unresolved; unaccepted')
        physical = lambda seconds: center + pd.Timedelta(seconds=seconds+offset)
        refs = REFERENCES[0]
        row = dict(spacecraft=name, proposed_time=proposal['crossing_time'],
                   measured_50_time=epoch(physical(m['t50']), cadence),
                   preliminary_uncertainty_s=halfwidth,
                   ramp_duration_s=round(duration, 1),
                   measured_10_time=epoch(physical(m['t10']), cadence),
                   measured_90_time=epoch(physical(m['t90']), cadence),
                   delta_50_minus_proposal_s=round(delta, 2), native_cadence_s=cadence,
                   reference_sensitivity_s=round(sensitivity, 3),
                   bin_convention_allowance_s=convention, timestamp_offset_s=offset,
                   upstream_start=(center+pd.Timedelta(seconds=refs[0])).isoformat(),
                   upstream_end=(center+pd.Timedelta(seconds=refs[1])).isoformat(),
                   downstream_start=(center+pd.Timedelta(seconds=refs[2])).isoformat(),
                   downstream_end=(center+pd.Timedelta(seconds=refs[3])).isoformat(),
                   upstream_median_nt=m['upstream'], downstream_median_nt=m['downstream'],
                   upstream_samples=m['n_up'], downstream_samples=m['n_down'],
                   sample_before_50=m['before'], sample_after_50=m['after'],
                   accepted=False, validation_notes='; '.join(flags))
        rows.append(row)
        details[name] = dict(reference_variants=[dict(intervals_s=r, **x) for r,x in zip(REFERENCES,measures)],
                             timestamp_convention=proposal['timestamp_convention'])
    table = pd.DataFrame(rows)
    table.to_csv(out/'shock_arrival_validation.csv', index=False)
    # Hide detector sigma: the new review half-width is not a 1-sigma interval.
    plot_rows = proposals.copy()
    plot_rows['uncertainty_s'] = None
    fig = plot_inspection(data.magnetic, plot_rows, components=True, relative=True,
                          zoom_s=60,
                          title='2026-04-01 magnetic arrival review — original native sample epochs')
    for ax, row in zip(fig.axes, rows):
        n = row['spacecraft']; p = pd.Timestamp(row['proposed_time'])
        profile = _broken_profile(data.magnetic[n], ('b_mag','bx_gse','by_gse','bz_gse'),
                                  1.5*row['native_cadence_s'])
        for line, column in zip(ax.lines[:4], profile.columns):
            line.set_data((profile.index-p).total_seconds(), profile[column])
        offset = row['timestamp_offset_s']; m = details[n]['reference_variants'][0]
        # Archive-labeled data stay fixed. Threshold markers are on archive labels;
        # SOLAR-1 physical threshold times in CSV add the configured +0.5 s.
        for lo, hi in ((-50-offset, -20-offset), (20-offset, 50-offset)):
            ax.axvspan(lo, hi, color='steelblue', alpha=.10)
        for key in ('t10','t50','t90'):
            ax.axvline(m[key]-offset, color='purple', ls='-' if key=='t50' else ':', lw=.8)
        # Add native samples in the zoom, retaining the existing component styles.
        f = data.magnetic[n]; mask = abs((f.index-p).total_seconds()) <= 60
        ax.plot((f.index[mask]-p).total_seconds(), f.b_mag[mask], 'k.', ms=2)
        local = f.loc[mask, ['bx_gse','by_gse','bz_gse','b_mag']].to_numpy()
        ax.set_ylim(np.nanmin(local)-2, np.nanmax(local)+3)
        ax.text(.99,.04, f"proposal {p.strftime('%H:%M:%S.%f')[:-3]} UTC | cadence {row['native_cadence_s']:g} s",
                transform=ax.transAxes, ha='right', fontsize=8)
    fig.axes[-1].set_xlabel('Seconds from own physical proposal; data retain archive labels (SOLAR-1: labels = center − 0.5 s)')
    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.axes[0].legend(handles[:5], labels[:5], loc='upper right', ncol=5, fontsize=8)
    fig.suptitle('2026-04-01 native magnetic arrival review — no arrivals accepted\n'
                 'Blue: reference intervals; purple solid: 50%, dotted: 10/90%; orange dashed: proposal', fontsize=12)
    save_figure(fig, out/'shock_arrival_validation')
    (out/'validation_details.json').write_text(json.dumps(dict(
        event=str(event.path), provenance=data.provenance, detections=detections,
        measurements=details), indent=2)+'\n')
    print(table[['spacecraft','measured_10_time','measured_50_time','measured_90_time',
                 'preliminary_uncertainty_s','ramp_duration_s','delta_50_minus_proposal_s',
                 'reference_sensitivity_s','validation_notes']].to_string(index=False))


if __name__ == '__main__':
    main()
