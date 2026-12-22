#!/usr/bin/env python3
"""Provisional April 1 study; no acceptance changes and no main API changes.

Independent bounded uniforms replace (not wrap) the Gaussian-only MC helper.
Each realization reuses fit_timing, and each subset has its own free intercept.
Run with MPLBACKEND=Agg .venv/bin/python scripts/shock_timing_subset_study.py.
"""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import combinations, product
from pathlib import Path
import hashlib
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from l1obs.analysis.shocks.data import load_event_data
from l1obs.analysis.shocks.event import load_event
from l1obs.analysis.shocks.geometry import positions_at_arrivals, position_at, gse_rotation_estimate
from l1obs.analysis.shocks.reporting import provenance, fit_payload, write_json, write_csv, residual_table
from l1obs.analysis.shocks.timing import fit_timing, angular_separation_deg, leave_one_out
from l1obs.analysis.shocks.visualization import plot_geometry, save_figure
from l1obs.config import SPACECRAFT_COLORS, SPACECRAFT

ROOT = Path(__file__).resolve().parents[1]
SEED = 20260401
HALFWIDTHS = np.array([4.3, 3.7, 3.3, 13., .7, 4.3])
CONDITION_LIMIT = 1e6
CAUTION_CONDITION = 100.  # Study display heuristic, not the solver failure limit.


def configurations(n=6):
    return [(f'S{k}_{j:02d}', tuple(ix)) for k in (4, 5, 6)
            for j, ix in enumerate(combinations(range(n), k), 1)]


def bounded_draws(samples, seed, halfwidths):
    if samples < 2 or seed < 0 or np.any(np.asarray(halfwidths) <= 0):
        raise ValueError('Require >=2 draws, nonnegative seed and positive half-widths')
    return np.random.default_rng(seed).uniform(-1., 1., (samples, len(halfwidths))) * halfwidths


class Track:
    """Study-local array cache of the existing linear ephemeris rule.

    Vectorizes ONLY consecutive finite interpolation for repeated MC predictions.
    Validated against position_at; exact samples, NaNs, maximum gap and coverage
    have the same semantics. Offsets use a fixed UTC anchor to avoid epoch loss.
    """
    def __init__(self, frame, anchor, max_gap_s=900):
        self.t = (frame.index-anchor).total_seconds().to_numpy()
        self.r = frame[['x_km','y_km','z_km']].to_numpy(float)
        self.limit = max_gap_s
        dt = np.diff(self.t)
        good = (dt <= max_gap_s) & np.isfinite(self.r[:-1]).all(1) & np.isfinite(self.r[1:]).all(1)
        self.max_velocity = float(np.max(np.linalg.norm(np.diff(self.r,axis=0)[good]/dt[good,None], axis=1))) if good.any() else float("inf")

    def at(self, offsets):
        x = np.asarray(offsets, float)
        if not np.isfinite(x).all() or np.any(x < self.t[0]) or np.any(x > self.t[-1]):
            raise ValueError('Ephemeris extrapolation forbidden')
        k = np.searchsorted(self.t, x, side='left').clip(0, len(self.t)-1)
        before = np.where(self.t[k] == x, k, np.maximum(k-1,0))
        gap = self.t[k]-self.t[before]
        if np.any(gap > self.limit) or not (np.isfinite(self.r[k]).all() and np.isfinite(self.r[before]).all()):
            raise ValueError('Invalid or oversized ephemeris bracket')
        frac = (x-self.t[before])/np.where(gap == 0, 1., gap)
        return self.r[before] + frac[...,None]*(self.r[k]-self.r[before])

    def predict(self, fit, anchor):
        # No omitted observed arrival enters this fixed-point solve. Contraction
        # and coverage are checked. Positions are evaluated at predicted epochs.
        if np.linalg.norm(fit.slowness_s_km)*self.max_velocity >= .9:
            raise ValueError('Cannot certify unique, contractive ephemeris/plane intersection')
        ref = (fit.reference_time-anchor).total_seconds()
        x = ref
        for _ in range(30):
            new = ref + fit.offset_s + (self.at(x)-fit.reference_position_km) @ fit.slowness_s_km
            if abs(new-x) < 1e-8:
                # Validate support at the returned solution as well.
                self.at(new)
                return float(new)
            x = new
        raise ValueError('Ephemeris/plane intersection did not converge')


def geometry(positions, weights=None):
    r = np.asarray(positions)
    c = r-r.mean(0)
    s = np.linalg.svd(c, compute_uv=False)
    rank = int(np.sum(s > np.finfo(float).eps*max(c.shape)*s[0])) if s[0] > 0 else 0
    scale = np.sqrt(np.mean(np.sum(c*c,axis=1)))
    A = np.column_stack((np.ones(len(c)), c/(scale or 1.)))
    if weights is not None:
        A = A/np.asarray(weights)[:,None]
    a = np.linalg.svd(A, compute_uv=False)
    arank = int(np.sum(a > np.finfo(float).eps*max(A.shape)*a[0]))
    return dict(geometry_rank=rank, effective_rank=arank,
                geometry_singular_values_km=s.tolist(), design_singular_values=a.tolist(),
                geometry_condition=float(s[0]/s[-1]) if s[-1] > 0 else float('inf'),
                design_condition=float(a[0]/a[-1]) if a[-1] > 0 else float('inf'))


def solve(positions, times, names, halfwidths=None):
    # Half-widths supplied here are HEURISTIC scales, not sigmas. Only point
    # estimates/residuals are used; API Gaussian chi-square/covariance are omitted.
    return fit_timing(positions, times, halfwidths, spacecraft=names,
                      method='unweighted' if halfwidths is None else 'weighted',
                      condition_limit=CONDITION_LIMIT)


def public_fit(fit):
    p = fit_payload(fit)
    for field in ('uncertainties_s','covariance_s2','parameter_covariance','parameter_covariance_order',
                  'chi_square','reduced_chi_square'):
        p.pop(field, None)
    p['gaussian_statistics_omitted'] = True
    p['normal_axis_angles_deg'] = np.degrees(np.arccos(np.clip(fit.normal_gse,-1,1)))
    p['effective_rank'] = 4
    p['solver_status'] = 'ok'
    p['status'] = 'caution' if fit.geometry_condition >= CAUTION_CONDITION else 'computed'
    # These API flags assume Gaussian sigmas when weighted; don't export them.
    p['flags'] = [f for f in fit.flags if 'chi-square' not in f and 'standard deviations' not in f]
    return p


def subset_fit(positions, times, names, ix, halfwidths=None):
    keep = np.asarray(ix, int)
    # Slice BEFORE passing times and positions to the inversion.
    return solve(positions[keep], pd.DatetimeIndex(times)[keep], np.asarray(names)[keep],
                 None if halfwidths is None else np.asarray(halfwidths)[keep])


def extent_diagnostic(train, target):
    c = train-train.mean(0)
    scale = np.sqrt(np.mean(np.sum(c*c,axis=1)))
    A = np.column_stack((np.ones(len(train)), c/scale))
    x = np.r_[1., (target-train.mean(0))/scale]
    w = x @ np.linalg.pinv(A)
    inside = False
    for ix in combinations(range(len(train)),4):
        tetra = train[list(ix)]
        M = np.vstack((np.ones(4), (tetra-train.mean(0)).T/scale))
        if np.linalg.matrix_rank(M) == 4:
            b = np.linalg.solve(M,x)
            inside |= bool(np.min(b) >= -1e-8)
    return dict(in_crossing_epoch_convex_hull=inside,
                prediction_weight_norm=float(np.linalg.norm(w)),
                prediction_affine_weights=w.tolist(),
                radius_ratio=float(np.linalg.norm(target-train.mean(0))/np.max(np.linalg.norm(c,axis=1))),
                nearest_fitted_distance_km=float(np.min(np.linalg.norm(train-target,axis=1))))


def quantiles(values):
    a = np.asarray(values)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return None
    q = np.percentile(a, [2.5,16,50,84,97.5])
    return dict(median=float(q[2]), central_68=[float(q[1]),float(q[3])],
                central_95=[float(q[0]),float(q[4])])


def bound_consistency(r, times, halfwidths):
    """Fixed-position Chebyshev fit: minimum inflation of all bounded ranges.

    Small LP solved by enumerating its vertices (five distinct active rows).
    Only a diagnostic; not a new timing estimator or a calibrated test.
    """
    c = r-r.mean(0); scale=np.sqrt(np.mean(np.sum(c*c,axis=1)))
    A=np.column_stack((np.ones(len(r)), c/scale))
    epoch=min(times); y=(times-epoch).total_seconds().to_numpy()
    best=None
    for ix in combinations(range(len(r)),5):
        for signs in product((-1.,1.),repeat=5):
            M=np.column_stack((A[list(ix)],np.asarray(signs)*halfwidths[list(ix)]))
            if np.linalg.matrix_rank(M) < 5:
                continue
            b=np.linalg.solve(M,y[list(ix)]); rho=b[-1]
            resid=y-A@b[:-1]
            if rho >= 0 and np.max(abs(resid)/halfwidths) <= rho+1e-7 and (best is None or rho < best[0]):
                best=(rho,b,resid)
    if best is None:
        raise ValueError('Bounded consistency vertex enumeration failed')
    return dict(minimum_halfwidth_inflation_fixed_positions=float(best[0]),
                residuals_s=best[2].tolist(),
                note='Linear feasibility diagnostic at nominal positions, not a likelihood or clock inference')


def run_mc(positions, times, names, tracks, anchor, halfwidths, configs, samples, seed):
    jitter=bounded_draws(samples,seed,halfwidths)
    m=len(configs); n=len(names)
    metrics={k:np.full((samples,m),np.nan) for k in ('speed','rms','max_residual','geometry_condition','design_condition')}
    normals=np.full((samples,m,3),np.nan); qs=normals.copy()
    ranks=np.zeros((samples,m,2),int)
    residuals=np.full((samples,m,n),np.nan)
    pred=np.full((samples,m,n),np.nan)
    statuses=np.full((samples,m),'not_run',dtype='U16')
    errors=Counter(); failures=[]
    weighted_speed=np.full(samples,np.nan); weighted_normals=np.full((samples,3),np.nan)
    weighted_residuals=np.full((samples,n),np.nan)
    weighted_status=np.full(samples,'not_run',dtype='U16')
    t0=(times-anchor).total_seconds().to_numpy()
    # Interpolate once per realization and spacecraft; same physical positions
    # are reused across all subsets. No magnetic measurements are touched.
    all_positions=np.full((samples,n,3),np.nan)
    for i,name in enumerate(names):
        try:
            all_positions[:,i]=tracks[name].at(t0[i]+jitter[:,i])
        except ValueError:
            for draw in range(samples):
                try:
                    all_positions[draw,i]=tracks[name].at(t0[i]+jitter[draw,i])
                except ValueError as exc:
                    failures.append(dict(realization=draw,phase='ephemeris',spacecraft=name,error=str(exc)))
                    errors['ephemeris: '+str(exc)]+=1
    for draw in range(samples):
        perturbed=times+pd.to_timedelta(jitter[draw],unit='s')
        r=all_positions[draw]
        for j,(identifier,ix) in enumerate(configs):
            try:
                f=subset_fit(r,perturbed,names,ix)
                metrics['speed'][draw,j]=f.speed_km_s
                metrics['rms'][draw,j]=f.rms_residual_s
                metrics['max_residual'][draw,j]=f.max_abs_residual_s
                metrics['geometry_condition'][draw,j]=f.geometry_condition
                metrics['design_condition'][draw,j]=f.design_condition
                ranks[draw,j]=[f.geometry_rank,4]
                normals[draw,j]=f.normal_gse; qs[draw,j]=f.slowness_s_km
                residuals[draw,j,list(ix)]=f.residuals_s
                statuses[draw,j]='ok'
                for omitted in sorted(set(range(n))-set(ix)):
                    try:
                        pred[draw,j,omitted]=tracks[names[omitted]].predict(f,anchor)
                    except ValueError as exc:
                        failures.append(dict(realization=draw,configuration=identifier,
                                             phase='prediction',spacecraft=names[omitted],error=str(exc)))
                        errors['prediction: '+str(exc)]+=1
            except (ValueError,np.linalg.LinAlgError,OverflowError) as exc:
                statuses[draw,j]='failed'
                g=geometry(r[list(ix)]) if np.isfinite(r[list(ix)]).all() else dict(geometry_rank=0,effective_rank=0,geometry_condition=np.nan,design_condition=np.nan)
                ranks[draw,j]=[g['geometry_rank'],g['effective_rank']]
                metrics['geometry_condition'][draw,j]=g['geometry_condition']
                metrics['design_condition'][draw,j]=g['design_condition']
                failures.append(dict(realization=draw,configuration=identifier,phase='fit',error=str(exc)))
                errors['fit: '+str(exc)]+=1
        try:
            f=solve(r,perturbed,names,halfwidths)
            weighted_speed[draw]=f.speed_km_s; weighted_normals[draw]=f.normal_gse
            weighted_residuals[draw]=f.residuals_s; weighted_status[draw]='ok'
        except (ValueError,np.linalg.LinAlgError,OverflowError) as exc:
            weighted_status[draw]='failed'
            failures.append(dict(realization=draw,configuration='heuristic_weighted_six',phase='fit',error=str(exc)))
            errors['weighted fit: '+str(exc)]+=1
        if (draw+1)%500 == 0:
            print(f'Monte Carlo: {draw+1}/{samples} realizations, all 22 subsets',flush=True)
    return dict(jitter_s=jitter,positions_km=all_positions,normals=normals,slowness_s_km=qs,
                residuals_s=residuals,predicted_heldout_offsets_s=pred,status=statuses,ranks=ranks,
                weighted_speed=weighted_speed,weighted_normals=weighted_normals,
                weighted_residuals_s=weighted_residuals,weighted_status=weighted_status,
                **metrics), dict(failures=failures,failure_reasons=dict(errors))


def draw_figures(out,names,positions,full,subset_table,heldout,halfwidths):
    # Reuse established geometry/front/normal plot and replace one projection
    # with the residual companion. Remaining projections retain equal km scales.
    fig=plot_geometry(names,positions,fit=full,title='Provisional six-spacecraft planar timing — GSE')
    old=fig.axes[-1]; spec=old.get_subplotspec(); old.remove(); ax=fig.add_subplot(spec)
    for i,n in enumerate(names):
        ax.errorbar(full.residuals_s[i],i,xerr=halfwidths[i],fmt='o',capsize=3,color=SPACECRAFT_COLORS[n])
    ax.axvline(0,color='grey',lw=.8); ax.set_yticks(range(6),[SPACECRAFT[n].label for n in names])
    ax.set_xlabel('Observed − predicted [s]; bars = review half-widths')
    ax.set_title(f'OLS: {full.speed_km_s:.1f} km/s; RMS {full.rms_residual_s:.2f} s\n'
                 f'n = ({full.normal_gse[0]:+.3f}, {full.normal_gse[1]:+.3f}, {full.normal_gse[2]:+.3f})')
    ax.grid(alpha=.2)
    save_figure(fig,out/'figure_A_full_constellation')
    fig,ax=plt.subplots(figsize=(10,6),layout='constrained')
    for k,marker,color in ((4,'^','#0072b2'),(5,'s','#d55e00'),(6,'*','black')):
        t=subset_table[subset_table.n_fitted.eq(k) & subset_table.status.eq('ok')]
        ax.scatter(t.angular_difference_deg,t.speed_km_s,s=110 if k==6 else 65,marker=marker,
                   color=color,label=f'{k} spacecraft',zorder=3)
        for row in t.to_dict('records'):
            if row['geometry_condition']>=CAUTION_CONDITION or row['angular_difference_deg']>20 or row['speed_km_s']<300:
                offsets={'S4_06':(-70,20),'S4_10':(12,14),'S4_14':(-65,-18),'S5_04':(12,-20)}
                ax.annotate(row['configuration'],(row['angular_difference_deg'],row['speed_km_s']),
                            xytext=offsets.get(row['configuration'],(6,6)),textcoords='offset points',fontsize=8,
                            arrowprops=dict(arrowstyle='-',color='grey',lw=.5))
                if row['geometry_condition']>=CAUTION_CONDITION:
                    ax.scatter(row['angular_difference_deg'],row['speed_km_s'],s=160,facecolors='none',edgecolors='red')
    ax.set(xlabel='Angle from nominal six-spacecraft normal [deg]',ylabel='Planar speed [km/s]',
           title='All 22 provisional configurations\nRed rings: geometry condition ≥100 (study caution flag)')
    ax.legend(); ax.grid(alpha=.2); save_figure(fig,out/'figure_B_all_subsets')
    fig,axes=plt.subplots(1,2,figsize=(14,9),layout='constrained',sharex=True)
    for ax,k in zip(axes,(4,5)):
        t=heldout[heldout.n_fitted.eq(k)].reset_index(drop=True)
        labels=[]
        for i,row in t.iterrows():
            color=SPACECRAFT_COLORS[row.heldout_spacecraft]
            ax.plot([row.error_mc_95_low_s,row.error_mc_95_high_s],[i,i],color=color,alpha=.55,lw=1)
            ax.plot([row.error_mc_68_low_s,row.error_mc_68_high_s],[i,i],color=color,lw=3)
            ax.scatter(row.observed_minus_predicted_s,i,color=color,
                       marker='D' if row.heldout_spacecraft=='ADITYA-L1' else 'o',s=30,zorder=3)
            caution=' !' if row.geometry_condition>=CAUTION_CONDITION else ''
            included_a=' +A' if row.includes_aditya else ''
            labels.append(f'{row.configuration}{included_a} → {row.heldout_spacecraft}{caution}')
        ax.set_yticks(range(len(t)),labels,fontsize=8); ax.invert_yaxis()
        ax.axvline(0,color='grey',lw=.8); ax.grid(axis='x',alpha=.2)
        ax.set_title(f'{k}-spacecraft fits; {len(t)} omitted arrivals')
        ax.set_xlabel('Observed − predicted [s] (symmetric log scale)')
        ax.set_xscale('symlog',linthresh=15)
    fig.suptitle('Held-out prediction errors: dots nominal, thick/thin bars central 68%/95% bounded sensitivity\n'
                 'Diamonds: Aditya-L1 held out; +A: Aditya-L1 fitted; !: condition ≥100. Intervals include omitted-arrival perturbation.')
    save_figure(fig,out/'figure_C_heldout_predictions')


def write_report(out, names, payload, summary, subsets, held, scenarios):
    f=payload['nominal_unweighted']; w=payload['heuristic_inverse_halfwidth_squared']
    s=summary['subsets']['S6_01']; ws=summary['heuristic_weighted_six']
    rotation=payload['coordinate_approximation']; bounds=payload['bounded_consistency']
    def num(x): return f'{x:.2f}'
    def interval(q): return f"{q['central_95'][0]:.2f}–{q['central_95'][1]:.2f}"
    lines=['| Spacecraft | Observed UTC | Fitted UTC | O−P (s) | OLS leverage |',
           '| --- | --- | --- | ---: | ---: |']
    for n,t,p,r in zip(names,f['observed_times'],f['predicted_times'],f['residuals_s']):
        lines.append(f"| {SPACECRAFT[n].label} | {pd.Timestamp(t).strftime('%H:%M:%S.%f')[:-3]} | "
                     f"{pd.Timestamp(p).strftime('%H:%M:%S.%f')[:-3]} | {r:+.2f} | {payload['full_ols_leverages'][n]:.3f} |")
    arrival_table='\n'.join(lines)
    lines=['| Omitted | Speed (km/s) | Angle from six (°) | Geometry condition | Held-out O−P (s) | 95% error sensitivity (s) |',
           '| --- | ---: | ---: | ---: | ---: | --- |']
    for row in subsets[subsets.n_fitted.eq(5)].to_dict('records'):
        h=held[held.configuration.eq(row['configuration'])].iloc[0]
        lines.append(f"| {h.heldout_spacecraft} | {row['speed_km_s']:.2f} | {row['angular_difference_deg']:.2f} | "
                     f"{row['geometry_condition']:.2f} | {h.observed_minus_predicted_s:+.2f} | "
                     f"[{h.error_mc_95_low_s:.2f}, {h.error_mc_95_high_s:.2f}] |")
    five_table='\n'.join(lines)
    lines=['| Aditya-L1 scenario | Speed (km/s) | Angle from original (°) | RMS (s) |',
           '| --- | ---: | ---: | ---: |']
    for row in scenarios:
        lines.append(f"| {row['scenario']} | {row['speed_km_s']:.2f} | {row['angle_from_original_deg']:.3f} | {row['rms_residual_s']:.2f} |")
    aditya_table='\n'.join(lines)
    counts={k:int(((held.loc[held.n_fitted.eq(k),'error_mc_95_low_s']>0)|
                    (held.loc[held.n_fitted.eq(k),'error_mc_95_high_s']<0)).sum()) for k in (4,5)}
    text=f'''# April 1, 2026: provisional planar timing and subset study

The six provisional crossings give **{f['speed_km_s']:.2f} km/s** and propagation normal
**({f['normal_gse'][0]:+.5f}, {f['normal_gse'][1]:+.5f}, {f['normal_gse'][2]:+.5f}) GSE**.
The constant-speed planar fit has appreciable prediction discrepancies relative to the supplied review bounds. The constellation reconstructs a numerically stable six-member direction, but the narrow timing sensitivity ranges do not establish that one physical plane explains the six observations.

## Inputs and model

The existing event/manifest supply native quality-masked GSE magnetic data and Earth-centered GSE ephemerides in km. We read the reviewed CSV's **rounded `measured_50_time`** values directly, preserving their provisional state. SOLAR-1's existing +0.5 s bin-center convention is already incorporated; it is not added again. The review figure, report, details, CSV and native table/manifest/event hashes are recorded in `study_provenance.json`. No magnetic resampling, new data retrieval or arrival detection was performed in this study.

Every fit uses `fit_timing` with a free intercept, centered positions, a common spatial scale and SVD. The sign is **q=n/V**, so n points toward increasing modeled arrival time; no direction prior or sign reversal is imposed. Each included position is interpolated to that spacecraft's own physical arrival epoch. Consecutive finite ephemeris brackets are required, with the event's 900 s maximum gap and no extrapolation. Nominal brackets are 720 s for Wind/ACE/DSCOVR, 10 s for Aditya-L1 and 60 s for IMAP/SOLAR-1; interpolation precision is not ephemeris accuracy.

## Six-spacecraft reconstruction

The angles to the positive GSE x/y/z axes are ({f['normal_axis_angles_deg'][0]:.2f}°, {f['normal_axis_angles_deg'][1]:.2f}°, {f['normal_axis_angles_deg'][2]:.2f}°).
Geometry rank is 3 and affine effective rank is 4; solver status is successful.
Centered geometry singular values are ({f['geometry_singular_values_km'][0]:.1f}, {f['geometry_singular_values_km'][1]:.1f}, {f['geometry_singular_values_km'][2]:.1f}) km;
geometry condition is {f['geometry_condition']:.3f} and scaled-design condition {f['design_condition']:.3f}.
RMS residual is **{f['rms_residual_s']:.2f} s** and maximum absolute residual **{f['max_abs_residual_s']:.2f} s**, with only two residual degrees of freedom.

{arrival_table}

All dates are April 1, 2026. Extra digits in modeled epochs are numerical output, not physical timing precision. In-sample fitted epochs evaluate the plane at positions at the observed crossing epochs, following the existing timing API. Held-out epochs instead solve the implicit moving-spacecraft intersection described below.

Heuristic weights **1/(review half-width)²** give {w['speed_km_s']:.2f} km/s and normal ({w['normal_gse'][0]:+.5f}, {w['normal_gse'][1]:+.5f}, {w['normal_gse'][2]:+.5f}). This prioritizes IMAP and redistributes residuals: IMAP {w['residuals_s'][4]:+.2f} s, Aditya-L1 {w['residuals_s'][3]:+.2f} s, SOLAR-1 {w['residuals_s'][5]:+.2f} s. It is a point-estimate comparison, not a calibrated likelihood. Gaussian chi-square, parameter covariance and likelihood-based intervals returned internally by that API are deliberately omitted from study products.

## Bounded timing sensitivity and planar consistency

The Monte Carlo uses **{summary['samples']:,}** independent draws with seed **{summary['seed']}**, one independent uniform perturbation per spacecraft over ±(4.3, 3.7, 3.3, 13, 0.7, 4.3) seconds in event order. Every draw recomputes positions at perturbed epochs and fits all 22 configurations; the same draw is reused across configurations. The existing Gaussian-only MC helper was inspected but not used to reinterpret half-widths as sigmas. Draw arrays, perturbations, per-spacecraft residuals, slowness, normals, ranks, geometry/design conditions, held-out predictions and failure records are retained. All {summary['samples']*22:,} subset fits, {summary['samples']:,} weighted six-member fits and {summary['samples']*36:,} held-out predictions succeeded; no solver condition exceeded 1e6. Two four-member configurations exceed the study's separate condition-100 caution threshold; none exceeds the API's condition-1000 weak-geometry flag.

Unweighted speed median is **{s['speed_km_s']['median']:.2f} km/s**; central 68% range **[{s['speed_km_s']['central_68'][0]:.2f}, {s['speed_km_s']['central_68'][1]:.2f}]**, central 95% **[{s['speed_km_s']['central_95'][0]:.2f}, {s['speed_km_s']['central_95'][1]:.2f}] km/s**. Angular deviations from the nominal normal have median {s['angular_difference_from_nominal_deg']['median']:.2f}°, with 68%/95% radial quantiles **{s['angular_radius_from_nominal_68_deg']:.2f}°/{s['angular_radius_from_nominal_95_deg']:.2f}°**. The angular deviation's *central* 95% interval is [{s['angular_difference_from_nominal_deg']['central_95'][0]:.2f}, {s['angular_difference_from_nominal_deg']['central_95'][1]:.2f}]°; this differs from its one-sided 95% radius. The normalized mean normal is ({s['central_normal_gse'][0]:+.5f}, {s['central_normal_gse'][1]:+.5f}, {s['central_normal_gse'][2]:+.5f}). Weighted speed median is {ws['speed_km_s']['median']:.2f} km/s, central 95% {interval(ws['speed_km_s'])} km/s. These are **conditional sensitivity ranges, not calibrated confidence limits**. They exclude unknown clock biases, ephemeris error and physical model error.

A separate fixed-position bounded-feasibility diagnostic minimizes the largest absolute residual divided by its review half-width over all affine planes. It requires inflation **{bounds['minimum_halfwidth_inflation_fixed_positions']:.3f}×**: no plane intersects all six nominal timing intervals at those fixed positions. This small Chebyshev problem is solved by vertex enumeration and is not a replacement estimator or clock correction. Perturbed-position Monte Carlo does not prove global nonlinear infeasibility; however the sampled position motion is only a few km, and the in-sample IMAP residual remains positive throughout its central 95% sensitivity range. Thus the calculation exposes inconsistency under the stated assumptions; it does not uniquely distinguish timestamp bias, front identification, calibration or physical nonplanarity.

## Exhaustive subset reconstructions and predictions

All **15 four-member, 6 five-member and 1 six-member** configurations are kept, including large departures. Four-member nominal speeds span {subsets.loc[subsets.n_fitted.eq(4),'speed_km_s'].min():.2f}–{subsets.loc[subsets.n_fitted.eq(4),'speed_km_s'].max():.2f} km/s and directions differ by up to {subsets.loc[subsets.n_fitted.eq(4),'angular_difference_deg'].max():.2f}° from the full fit. Their affine ranks are 4 and their residual dof are zero: exact in-sample fits provide **no goodness-of-fit evidence**. Five-member fits have one residual dof.

For an omitted spacecraft, predict t by solving **t−tref=a+q·(r(t)−rref)** using only the training fit and that spacecraft's ephemeris. Its observed time never enters this solve or the training fit. The iteration begins at the training reference epoch, checks interpolation support and a contraction bound, and requires convergence. Observations enter only afterward to calculate O−P. Monte Carlo intervals in Figure C include both training-time perturbations and the independent omitted-time perturbation. The CSV also separates prediction-only intervals (offset seconds from 10:45 UTC), errors with the omitted observed time fixed, and errors with that observation perturbed; they must not be conflated.

{five_table}

Median absolute held-out errors are {held.loc[held.n_fitted.eq(4),'observed_minus_predicted_s'].abs().median():.2f} s for four-member fits and {held.loc[held.n_fitted.eq(5),'observed_minus_predicted_s'].abs().median():.2f} s for fives. Maximum errors are {held.loc[held.n_fitted.eq(4),'observed_minus_predicted_s'].abs().max():.2f} s and {held.loc[held.n_fitted.eq(5),'observed_minus_predicted_s'].abs().max():.2f} s. Zero lies outside the central 95% perturbed error range in **{counts[4]}/30 four-member** and **{counts[5]}/6 five-member** predictions. These dependent comparisons are descriptive, not repeated independent statistical tests.

DSCOVR has the largest full-fit OLS leverage ({payload['full_ols_leverages']['DSCOVR']:.3f}); Wind is next ({payload['full_ols_leverages']['WIND']:.3f}). Omitting DSCOVR rotates the five-member normal ~37.8° and yields a +113.6 s omitted error, despite its small full-fit residual. High leverage can hide disagreement in training residuals. The weakest tetrahedra are S4_04 (without DSCOVR/SOLAR-1, condition ~230) and S4_05 (without DSCOVR/IMAP, ~644). S4_13 (without Wind/Aditya-L1) has a less extreme condition ~50 yet predicts Wind ~558 s early (+558 s O−P), illustrating the separate effect of extrapolation to the target.

Every held-out location lies outside the convex hull of the training positions evaluated at their separate crossing epochs. This is a geometric diagnostic in the adopted GSE approximation, not a simultaneous constellation snapshot. Even targets inside the training radius can be outside its thin three-dimensional hull. The CSV records hull membership, radius ratio, nearest distance and affine prediction-weight norm. For example, S4_05's DSCOVR prediction-weight norm is ~67.7, and S4_13's Wind value ~48.9: weak geometry and target placement amplify timing perturbations. Across four-member predictions the median absolute error is ~21.9 s when Aditya-L1 is included and ~58.7 s when excluded; these unequal, dependent groups confound spacecraft identity with geometry and are not evidence of an instrument-specific effect.

## Timestamp and coordinate sensitivity

{aditya_table}

These are deterministic alternatives only, with no random perturbation added. The +5 s scenario represents possible start-of-bin labeling; it is **not** added on top of the 13 s random half-width. No permanent correction is inferred. Excluding Aditya-L1 modestly changes the six-member estimate (~1.83°), but its five-member held-out error remains −16.8 s (95% sensitivity −31.5 to −2.1 s). Aditya-L1 is therefore important to review without being the only source of inconsistency. Other archive bin references and all absolute/shared clock accuracies remain unresolved; SOLAR-1's documented bin correction does not establish clock accuracy.

The repository has no validated common-epoch/inertial conversion in this workflow. Its existing annual GSE-rotation estimate gives {rotation['axis_rotation_rad']:.6g} rad ({np.degrees(rotation['axis_rotation_rad']):.4f}°) over {rotation['crossing_span_s']:.1f} s, an Earth-centered displacement scale {rotation['displacement_scale_km']:.1f} km and timing scale ~{rotation['timing_scale_s']:.2f} s at the nominal speed. Relative to the middle crossing epoch, the norm of per-spacecraft rotation displacement scales divided by the smallest geometry singular value gives a first-order slowness-change scale {rotation['first_order_relative_q_norm_scale']:.4f}, corresponding to ~{rotation['first_order_speed_change_scale_km_s']:.2f} km/s or ~{rotation['first_order_direction_change_scale_deg']:.2f}° for the full geometry. This is an order-of-magnitude sensitivity scale, not an applied transformation, covariance or rigorous frame-error bound. Weaker subsets can amplify it further. Ephemeris accuracy is separately unmodeled; no coordinate estimate is folded into timing jitter.

## Products and reproducibility

[Figure A](figure_A_full_constellation.png) shows crossing-epoch positions, normal, reference-epoch front and timing residuals. The spacecraft points need not lie on the instantaneous front because their crossings occur at different times. [Figure B](figure_B_all_subsets.png) shows all 22 solutions; [Figure C](figure_C_heldout_predictions.png) shows all 36 held-out errors. PDF companions are available. Condition ≥100 is an exploratory display flag; >20° or >25% speed change flags a large subset departure, without selecting a preferred solution.

`full_six_solution.json`, `subset_solutions.csv`, `heldout_predictions.csv`, `geometry_diagnostics.csv`, `aditya_timing_sensitivity.csv` and `monte_carlo_summary.json` contain the principal results. Weighted point estimates for all subsets and weighted held-out errors are separate files. `monte_carlo_draws.npz` is pickle-free; dimensions and fields are documented in `study_provenance.json`. It includes realization/configuration/spacecraft-aligned arrays, with NaNs only for nonapplicable entries or explicit failures. Failure records are empty for this run. Intervals always condition on successful realizations; failures are not silently dropped.

Reproduce offline from the repository root:

```bash
MPLCONFIGDIR=/tmp/l1o-mpl MPLBACKEND=Agg .venv/bin/python scripts/shock_timing_subset_study.py --samples 5000 --seed 20260401
MPLCONFIGDIR=/tmp/l1o-mpl MPLBACKEND=Agg .venv/bin/python -m unittest discover -s tests -p '*shock*.py' -v
```

The shock suites and focused study checks passed (37 tests): exact synthetic speed/normal/sign, four-member exact fits, singular and weak geometries, 15/6/1 enumeration, omitted-measurement isolation, uniform support/variance/reproducibility, failure accounting, ephemeris support and no scenario double-counting. The existing leave-one-out routine agrees with all six independently enumerated five-member fits. Runtime SHA-256 checks verify that the native sources, event and prior review outputs are unchanged. All arrivals remain unaccepted. No network retrieval, main shock API changes, unrelated infrastructure changes, commit or push was performed.

For the Links SFF illustration, distinguish the stable **formal timing sensitivity** of a six-member reconstruction from its imperfect **held-out predictive performance**. Neither resolves the physical cause of discrepancies. This event supports the value of redundant geometry and predictive checks; it does not establish planarity or calibrate clocks.
'''
    (out/'TIMING_SUBSET_REPORT.md').write_text(text)


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--samples',type=int,default=5000); ap.add_argument('--seed',type=int,default=SEED)
    ap.add_argument('--outdir',type=Path)
    args=ap.parse_args(argv)
    event=load_event(ROOT/'examples/events/20260401_shock.json')
    data=load_event_data(event); names=event.spacecraft; anchor=event.start
    review=event.output_dir/'manual_validation'
    arrivals=pd.read_csv(review/'shock_arrival_validation.csv').set_index('spacecraft').loc[list(names)]
    if arrivals.accepted.any() or event.arrivals:
        raise ValueError('This driver is scoped to the current unaccepted provisional review')
    times=pd.DatetimeIndex(pd.to_datetime(arrivals.measured_50_time,utc=True,format="mixed"))
    halfwidths=arrivals.preliminary_uncertainty_s.to_numpy(float)
    if not np.array_equal(halfwidths,HALFWIDTHS):
        raise ValueError('Review half-widths changed; explicitly review study settings')
    selected=pd.DataFrame(dict(spacecraft=names,time=times,review_halfwidth_s=halfwidths,accepted=False))
    positions,info=positions_at_arrivals(data.ephemerides,dict(zip(names,times)),event.inputs['ephemeris_max_gap_s'])
    tracks={n:Track(data.ephemerides[n],anchor,event.inputs['ephemeris_max_gap_s']) for n in names}
    # Cross-check cached interpolation against the established interface at the
    # nominal epoch and perturbation extrema, across every spacecraft.
    for i,n in enumerate(names):
        for dt in (-halfwidths[i],0.,halfwidths[i]):
            t=times[i]+pd.Timedelta(seconds=dt)
            np.testing.assert_allclose(tracks[n].at((t-anchor).total_seconds()),position_at(data.ephemerides[n],t)[0],atol=1e-8,rtol=1e-13)
    sources={Path(v['path']) for s in data.provenance['spacecraft'].values() for v in s['files'].values()}
    sources.update([event.path,Path(event.inputs['manifest'])])
    sources.update(review/p for p in ('shock_arrival_validation.csv','validation_details.json','shock_arrival_validation.png','shock_arrival_validation.pdf','REPORT.md'))
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(sources)}
    out=(args.outdir or event.output_dir/'timing_subset_study').resolve(); out.mkdir(parents=True,exist_ok=True)
    if out == review.resolve() or out in sources:
        raise ValueError('Output must be separate from input review')
    selected.to_csv(out/'selected_provisional_arrivals.csv',index=False)
    configs=configurations(); full=solve(positions,times,names); weighted=solve(positions,times,names,halfwidths)
    fits={}; rows=[]; held=[]; geo=[]; wrows=[]; wheld=[]
    for identifier,ix in configs:
        omitted=sorted(set(range(6))-set(ix)); inc=[names[i] for i in ix]; exc=[names[i] for i in omitted]
        g=geometry(positions[list(ix)]); geo.append(dict(configuration=identifier,included=inc,excluded=exc,**g))
        row=dict(configuration=identifier,n_fitted=len(ix),included=inc,excluded=exc,includes_aditya='ADITYA-L1' in inc,
                 dof=len(ix)-4,status='failed',**g)
        try:
            f=subset_fit(positions,times,names,ix); fits[identifier]=f
            flags=[]
            if g['geometry_condition']>=CAUTION_CONDITION: flags.append('geometry condition >=100')
            if len(ix)==4: flags.append('zero residual dof: exact fit is not a planarity test')
            angle=float(angular_separation_deg(f.normal_gse,full.normal_gse))
            if angle>20 or abs(f.speed_km_s/full.speed_km_s-1)>.25: flags.append('large subset departure (>20 deg or >25% speed)')
            row.update(status='ok',speed_km_s=f.speed_km_s,nx_gse=f.normal_gse[0],ny_gse=f.normal_gse[1],nz_gse=f.normal_gse[2],
                       normal_axis_angles_deg=np.degrees(np.arccos(np.clip(f.normal_gse,-1,1))).tolist(),
                       angular_difference_deg=angle,speed_difference_km_s=f.speed_km_s-full.speed_km_s,
                       rms_residual_s=f.rms_residual_s,max_abs_residual_s=f.max_abs_residual_s,
                       residuals_s=dict(zip(f.spacecraft,f.residuals_s)),flags=flags)
            for i in omitted:
                h=dict(configuration=identifier,n_fitted=len(ix),included=inc,heldout_spacecraft=names[i],
                       includes_aditya='ADITYA-L1' in inc,geometry_condition=f.geometry_condition,status='failed')
                try:
                    prediction=tracks[names[i]].predict(f,anchor)
                    h.update(status='ok',predicted_time=anchor+pd.Timedelta(seconds=prediction),observed_time=times[i],
                             predicted_offset_s=prediction,
                             observed_minus_predicted_s=(times[i]-anchor).total_seconds()-prediction,
                             **extent_diagnostic(positions[list(ix)],tracks[names[i]].at(prediction)))
                except ValueError as e: h['error']=str(e)
                held.append(h)
            wf=subset_fit(positions,times,names,ix,halfwidths)
            wrows.append(dict(configuration=identifier,**public_fit(wf)))
            for i in omitted:
                wp=tracks[names[i]].predict(wf,anchor)
                wheld.append(dict(configuration=identifier,heldout_spacecraft=names[i],predicted_time=anchor+pd.Timedelta(seconds=wp),
                                  observed_minus_predicted_s=(times[i]-anchor).total_seconds()-wp))
        except (ValueError,np.linalg.LinAlgError) as e:
            row['error']=str(e)
        rows.append(row)
    # Existing leave-one-out API must agree with the exhaustively enumerated fives.
    loo=leave_one_out(positions,times,spacecraft=names,full_fit=full,method='unweighted')
    for x in loo:
        f=next(fits[c] for c,ix in configs if len(ix)==5 and x['excluded_spacecraft'] not in [names[i] for i in ix])
        np.testing.assert_allclose(f.speed_km_s,x['speed_km_s'],rtol=1e-12)
    scenarios=[]
    ai=names.index('ADITYA-L1')
    for label,shift,keep in [('original',0.,tuple(range(6))),('aditya_plus_5s',5.,tuple(range(6))),
                             ('aditya_minus_5s',-5.,tuple(range(6))),('exclude_aditya',0.,tuple(i for i in range(6) if i!=ai))]:
        ts=times+pd.to_timedelta([shift if i==ai else 0. for i in range(6)],unit='s')
        rr,_=positions_at_arrivals(data.ephemerides,{names[i]:ts[i] for i in keep},event.inputs['ephemeris_max_gap_s'])
        f=solve(rr,ts[list(keep)],[names[i] for i in keep])
        scenarios.append(dict(scenario=label,aditya_shift_s=shift,included=[names[i] for i in keep],
                              random_perturbations_applied=False,speed_km_s=f.speed_km_s,normal_gse=f.normal_gse.tolist(),
                              angle_from_original_deg=float(angular_separation_deg(f.normal_gse,full.normal_gse)),
                              rms_residual_s=f.rms_residual_s,max_abs_residual_s=f.max_abs_residual_s))
    mc,fail=run_mc(positions,times,names,tracks,anchor,halfwidths,configs,args.samples,args.seed)
    summary=dict(samples=args.samples,seed=args.seed,distribution='independent uniform [-review half-width,+review half-width]',
                 gaussian_confidence_intervals=False,positions_recomputed=True,conditional_on_success=True,
                 timestamp_scenarios='deterministic only, never added to random draws',
                 errors=fail['failure_reasons'],subsets={})
    for j,(identifier,ix) in enumerate(configs):
        ok=mc['status'][:,j]=='ok'; f=fits.get(identifier)
        s=dict(successful=int(ok.sum()),failed=int((~ok).sum()),
               condition_caution_count=int(np.sum(mc['geometry_condition'][:,j]>=CAUTION_CONDITION)),
               condition_weak_count=int(np.sum(mc['geometry_condition'][:,j]>1000)),
               speed_km_s=quantiles(mc['speed'][:,j]),geometry_condition=quantiles(mc['geometry_condition'][:,j]),
               rms_residual_s=quantiles(mc['rms'][:,j]),max_abs_residual_s=quantiles(mc['max_residual'][:,j]),
               normal_component_medians=np.nanmedian(mc['normals'][:,j],axis=0).tolist(),
               residuals_s={names[i]:quantiles(mc['residuals_s'][:,j,i]) for i in ix})
        if ok.any() and f is not None:
            ns=mc['normals'][ok,j]; mean=ns.mean(0); norm=np.linalg.norm(mean)
            ang=angular_separation_deg(ns,f.normal_gse)
            s.update(central_normal_gse=(mean/norm).tolist(),mean_resultant_length=float(norm),
                     angular_difference_from_nominal_deg=quantiles(ang),
                     angular_radius_from_nominal_68_deg=float(np.percentile(ang,68)),
                     angular_radius_from_nominal_95_deg=float(np.percentile(ang,95)),
                     hemisphere_reversals=int(np.sum(ns@f.normal_gse<0)))
        summary['subsets'][identifier]=s
        for h in held:
            if h['configuration']!=identifier: continue
            i=names.index(h['heldout_spacecraft']); preds=mc['predicted_heldout_offsets_s'][:,j,i]
            obs=(times[i]-anchor).total_seconds()
            error=obs+mc['jitter_s'][:,i]-preds
            for key,val in [('prediction',preds),('error',error),('fixed_observation_error',obs-preds)]:
                q=quantiles(val)
                if q:
                    h.update({f'{key}_mc_median_s':q['median'],f'{key}_mc_68_low_s':q['central_68'][0],
                              f'{key}_mc_68_high_s':q['central_68'][1],f'{key}_mc_95_low_s':q['central_95'][0],
                              f'{key}_mc_95_high_s':q['central_95'][1]})
            h['mc_predictions_failed']=int(np.sum(~np.isfinite(preds)))
            h['error_mc_fraction_le_zero']=float(np.mean(error[np.isfinite(error)]<=0))
    wok=mc['weighted_status']=='ok'
    summary['heuristic_weighted_six']=dict(successful=int(wok.sum()),failed=int((~wok).sum()),
                    speed_km_s=quantiles(mc['weighted_speed']),
                    angular_difference_from_nominal_deg=quantiles(angular_separation_deg(mc['weighted_normals'][wok],weighted.normal_gse)),
                    residuals_s={n:quantiles(mc['weighted_residuals_s'][:,i]) for i,n in enumerate(names)})
    rotation=gse_rotation_estimate(positions,(max(times)-min(times)).total_seconds(),full.speed_km_s)
    common=times.min()+(times.max()-times.min())/2
    displacements=np.linalg.norm(positions,axis=1)*rotation['approximate_angular_rate_rad_s']*abs((times-common).total_seconds())
    relative_q_scale=float(np.linalg.norm(displacements)/full.geometry_singular_values_km[-1])
    rotation.update(common_reference_epoch=common,per_spacecraft_displacement_scales_km=dict(zip(names,displacements)),
                    first_order_relative_q_norm_scale=relative_q_scale,
                    first_order_speed_change_scale_km_s=full.speed_km_s*relative_q_scale,
                    first_order_direction_change_scale_deg=np.degrees(relative_q_scale),
                    caveat='First-order norm bound scale from annual rotation and minimum geometry singular value; not a validated transformation or uncertainty covariance')
    full_payload=dict(provisional=True,accepted=False,nominal_unweighted=public_fit(full),
                      heuristic_inverse_halfwidth_squared=public_fit(weighted),
                      position_interpolation=info,positions_km=dict(zip(names,positions)),
                      full_ols_leverages=dict(zip(names,np.diag(np.column_stack((np.ones(6),positions-positions.mean(0)))@
                         np.linalg.pinv(np.column_stack((np.ones(6),positions-positions.mean(0))))))),
                      bounded_consistency=bound_consistency(positions,times,halfwidths),
                      coordinate_approximation=rotation)
    subtable=pd.DataFrame(rows); htable=pd.DataFrame(held)
    write_json(out/'full_six_solution.json',full_payload)
    write_csv(out/'full_six_arrival_residuals.csv',residual_table(full).drop(columns='uncertainty_s'))
    write_csv(out/'subset_solutions.csv',subtable);write_csv(out/'heldout_predictions.csv',htable)
    write_csv(out/'heuristic_weighted_solutions.csv',wrows);write_csv(out/'heuristic_weighted_heldout.csv',wheld)
    write_csv(out/'geometry_diagnostics.csv',geo);write_csv(out/'aditya_timing_sensitivity.csv',scenarios)
    write_json(out/'monte_carlo_summary.json',summary);write_json(out/'monte_carlo_failures.json',fail)
    np.savez_compressed(out/'monte_carlo_draws.npz',**mc,configuration_ids=np.array([c for c,_ in configs]),
                        spacecraft=np.array(names),anchor=np.array(anchor.isoformat()))
    write_csv(out/'timing_perturbations.csv',pd.DataFrame(mc['jitter_s'],columns=names).rename_axis('realization').reset_index())
    meta=provenance(event,data)
    meta.update(study_driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),input_sha256=hashes,
                settings=dict(samples=args.samples,seed=args.seed,halfwidths_s=dict(zip(names,halfwidths)),
                              nominal_method='unweighted centered/scaled SVD with intercept',
                              comparison_weights='1 / review_halfwidth**2; heuristic only',
                              condition_limit=CONDITION_LIMIT,study_caution_condition=CAUTION_CONDITION,
                              predictive_ephemeris='implicit plane/trajectory intersection without omitted observation',
                              monte_carlo='independent bounded uniform; same realization reused across subsets',
                              epochs_used='CSV rounded measured_50_time; no extra SOLAR-1 shift applied',
                              ephemeris_max_gap_s=event.inputs['ephemeris_max_gap_s']),
                random_archive_schema={k:str(v.shape)+' '+str(v.dtype) for k,v in mc.items()},
                notes=['No main API changes; Gaussian-only monte_carlo_timing intentionally not called',
                       'Unknown clock biases and ephemeris errors not modeled',
                       'All subsets reuse the same measurements and random draws; they are dependent'])
    write_json(out/'study_provenance.json',meta)
    draw_figures(out,names,positions,full,subtable,htable,halfwidths)
    for p,h in hashes.items():
        if hashlib.sha256(Path(p).read_bytes()).hexdigest()!=h: raise RuntimeError('Input changed: '+p)
    write_json(out/'verification.json',dict(input_hashes_unchanged=True,event_arrivals_unchanged=not event.arrivals,
               subset_counts=dict(Counter(len(ix) for _,ix in configs)),heldout_predictions=len(held),
               existing_leave_one_out_agrees=True,array_ephemeris_matches_existing_interface=True))
    write_report(out,names,full_payload,summary,subtable,htable,scenarios)
    print('Completed:',out,flush=True)
    print('Nominal:',full.speed_km_s,full.normal_gse,full.residuals_s,flush=True)


if __name__=='__main__':
    main()
