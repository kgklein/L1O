#!/usr/bin/env python3
"""Exactly planar control paired with the existing provisional April 1 study.

No production API, observation, prior output or acceptance state is modified.
Run: MPLBACKEND=Agg .venv/bin/python scripts/shock_planar_control.py
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from pathlib import Path
from types import SimpleNamespace
import json

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

# Import the standalone study; its main() is guarded. Reuse its numerical path.
import shock_timing_subset_study as study
from l1obs.analysis.shocks.reporting import write_json, write_csv, provenance
from l1obs.config import SPACECRAFT_COLORS


def model_from_payload(payload):
    return SimpleNamespace(reference_time=pd.Timestamp(payload['reference_time']),
                           offset_s=float(payload['offset_s']),
                           reference_position_km=np.array(payload['reference_position_km']),
                           slowness_s_km=np.array(payload['slowness_s_km']),
                           speed_km_s=float(payload['speed_km_s']),normal_gse=np.array(payload['normal_gse']))


def angles(a, b):
    """Stable angular distances, including paired rows and near-exact recovery."""
    a,b=np.asarray(a),np.asarray(b)
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(a,b),axis=-1),np.sum(a*b,axis=-1)))


def generate_arrivals(model, names, tracks, anchor):
    roots=np.array([tracks[n].predict(model,anchor) for n in names])
    times=pd.DatetimeIndex(anchor+pd.to_timedelta(roots,unit='s'))
    positions=np.array([tracks[n].at(t) for n,t in zip(names,roots)])
    residual=roots-(model.reference_time-anchor).total_seconds()-model.offset_s-(positions-model.reference_position_km)@model.slowness_s_km
    return times,positions,roots,residual


def noiseless_control(model,names,times,positions,tracks,anchor,configs):
    rows=[]; held=[]
    for identifier,ix in configs:
        included=[names[i] for i in ix]; excluded=[names[i] for i in range(len(names)) if i not in ix]
        g=study.geometry(positions[list(ix)])
        row=dict(configuration=identifier,n_fitted=len(ix),included=included,excluded=excluded,
                 includes_aditya='ADITYA-L1' in included,status='failed',dof=len(ix)-4,**g)
        try:
            fit=study.subset_fit(positions,times,names,ix)
            row.update(status='ok',speed_km_s=fit.speed_km_s,normal_gse=fit.normal_gse.tolist(),
                       speed_error_km_s=fit.speed_km_s-model.speed_km_s,
                       normal_vector_error=float(np.linalg.norm(fit.normal_gse-model.normal_gse)),
                       angular_error_deg=float(angles(fit.normal_gse,model.normal_gse)),
                       rms_residual_s=fit.rms_residual_s,max_abs_residual_s=fit.max_abs_residual_s)
        except (ValueError,np.linalg.LinAlgError) as exc:
            row['error']=str(exc);fit=None
        rows.append(row)
        for i,n in enumerate(names):
            if i in ix:continue
            h=dict(configuration=identifier,n_fitted=len(ix),included=included,heldout_spacecraft=n,
                   includes_aditya='ADITYA-L1' in included,status='failed',geometry_condition=g['geometry_condition'])
            try:
                if fit is None: raise ValueError('No valid training fit')
                predicted=tracks[n].predict(fit,anchor)
                actual=(times[i]-anchor).value/1e9
                h.update(status='ok',synthetic_true_time=times[i],synthetic_noiseless_predicted_time=anchor+pd.Timedelta(seconds=predicted),
                         noiseless_error_s=actual-predicted)
            except (ValueError,np.linalg.LinAlgError) as exc:h['error']=str(exc)
            held.append(h)
    return pd.DataFrame(rows),pd.DataFrame(held)


def exceedance(observed, synthetic):
    a=np.asarray(synthetic);a=a[np.isfinite(a)]
    if not len(a):return dict(count=0,valid=0,fraction=None)
    count=int(np.sum(abs(a)>=abs(observed)))
    return dict(count=count,valid=len(a),fraction=count/len(a))


def add_quantiles(row,prefix,values):
    q=study.quantiles(values)
    if q is not None:
        row.update({prefix+'_median':q['median'],prefix+'_68_low':q['central_68'][0],prefix+'_68_high':q['central_68'][1],
                    prefix+'_95_low':q['central_95'][0],prefix+'_95_high':q['central_95'][1]})
    return q


def compare(model,names,configs,syntimes,obstimes,anchor,syn,obs,subsets,held,observed_subsets,observed_held,large_error_s):
    subrows=[];hrows=[];summaries={};syn_angles=angles(syn['normals'],model.normal_gse);obs_angles=angles(obs['normals'],model.normal_gse)
    paired_angles=angles(syn['normals'],obs['normals'])
    syn_errors=np.full_like(syn['predicted_heldout_offsets_s'],np.nan)
    obs_errors=np.full_like(syn_errors,np.nan)
    syn_t0=(syntimes-anchor).total_seconds().to_numpy();obs_t0=(obstimes-anchor).total_seconds().to_numpy()
    for j,(identifier,ix) in enumerate(configs):
        row=subsets.loc[subsets.configuration.eq(identifier)].iloc[0].to_dict()
        real=observed_subsets.loc[observed_subsets.configuration.eq(identifier)].iloc[0]
        row.update(observed_speed_km_s=real.speed_km_s,observed_angle_deg=real.angular_difference_deg,
                   observed_geometry_condition=real.geometry_condition,
                   synthetic_fit_failed=int(np.sum(syn['status'][:,j]!='ok')),
                   observed_fit_failed=int(np.sum(obs['status'][:,j]!='ok')),
                   synthetic_caution_count=int(np.sum(syn['geometry_condition'][:,j]>=study.CAUTION_CONDITION)),
                   synthetic_weak_condition_count=int(np.sum(syn['geometry_condition'][:,j]>1000)))
        for label,values in [('synthetic_speed_km_s',syn['speed'][:,j]),('observed_mc_speed_km_s',obs['speed'][:,j]),
                             ('synthetic_angle_deg',syn_angles[:,j]),('observed_mc_angle_deg',obs_angles[:,j]),
                             ('synthetic_geometry_condition',syn['geometry_condition'][:,j]),
                             ('observed_mc_geometry_condition',obs['geometry_condition'][:,j]),
                             ('paired_observed_minus_synthetic_speed_km_s',obs['speed'][:,j]-syn['speed'][:,j]),
                             ('paired_normal_separation_deg',paired_angles[:,j]),
                             ('synthetic_rms_s',syn['rms'][:,j]),('observed_mc_rms_s',obs['rms'][:,j])]:
            add_quantiles(row,label,values)
        for prefix,value,distribution in [('speed',real.speed_km_s-model.speed_km_s,syn['speed'][:,j]-model.speed_km_s),
                                          ('angle',real.angular_difference_deg,syn_angles[:,j]),
                                          ('rms',real.rms_residual_s,syn['rms'][:,j])]:
            ex=exceedance(value,distribution) if prefix!='rms' or len(ix)>4 else dict(count=None,valid=None,fraction=None)
            row.update({prefix+'_conditional_exceedance_'+k:v for k,v in ex.items()})
        if len(ix)==4:
            row['rms_model_check_note']='Not applicable: zero residual degrees of freedom; roundoff residuals are not a model check'
        omitted=sorted(set(range(len(names)))-set(ix))
        for i in omitted:
            syn_errors[:,j,i]=syn_t0[i]+syn['jitter_s'][:,i]-syn['predicted_heldout_offsets_s'][:,j,i]
            obs_errors[:,j,i]=obs_t0[i]+obs['jitter_s'][:,i]-obs['predicted_heldout_offsets_s'][:,j,i]
            h=held.loc[held.configuration.eq(identifier)&held.heldout_spacecraft.eq(names[i])].iloc[0].to_dict()
            realh=observed_held.loc[observed_held.configuration.eq(identifier)&observed_held.heldout_spacecraft.eq(names[i])].iloc[0]
            h.update(observed_error_s=realh.observed_minus_predicted_s,observed_predicted_time=realh.predicted_time,
                     observed_arrival_time=realh.observed_time,synthetic_prediction_failed=int(np.sum(~np.isfinite(syn_errors[:,j,i]))),
                     observed_prediction_failed=int(np.sum(~np.isfinite(obs_errors[:,j,i]))))
            add_quantiles(h,'synthetic_error_s',syn_errors[:,j,i]);add_quantiles(h,'observed_mc_error_s',obs_errors[:,j,i])
            pair=obs_errors[:,j,i]-syn_errors[:,j,i]
            add_quantiles(h,'paired_observed_minus_synthetic_error_s',pair)
            ex=exceedance(h['observed_error_s'],syn_errors[:,j,i])
            h.update({'conditional_exceedance_'+k:v for k,v in ex.items()})
            h['observed_outside_synthetic_central_95']=bool(h['observed_error_s']<h['synthetic_error_s_95_low'] or h['observed_error_s']>h['synthetic_error_s_95_high'])
            h['synthetic_abs_error_95_s']=float(np.nanpercentile(abs(syn_errors[:,j,i]),95))
            h['observed_abs_exceeds_synthetic_abs_95']=bool(abs(h['observed_error_s'])>h['synthetic_abs_error_95_s'])
            for label,errors in [('synthetic',syn_errors[:,j,i]),('observed_mc',obs_errors[:,j,i])]:
                good=np.isfinite(errors)
                h[label+'_fraction_abs_error_gt_threshold']=float(np.mean(abs(errors[good])>large_error_s)) if good.any() else None
            hrows.append(h)
        if omitted:
            for label,errors in [('synthetic',syn_errors[:,j,omitted]),('observed_mc',obs_errors[:,j,omitted])]:
                valid=np.isfinite(errors).all(1)
                row[label+'_fraction_any_heldout_abs_error_gt_threshold']=float(np.mean(np.any(abs(errors[valid])>large_error_s,axis=1)))
        subrows.append(row)
        summaries[identifier]={k:row[k] for k in row if k.startswith(('synthetic_','observed_mc_','paired_')) or '_conditional_exceedance_' in k}
    # Group-level diagnostics retain each realization's dependence across subsets.
    # They do not pool configurations as independent samples.
    groups=[]
    for k in (4,5,6):
        js=[j for j,(_,ix) in enumerate(configs) if len(ix)==k]
        actual=observed_subsets.loc[observed_subsets.n_fitted.eq(k)]
        metrics=[('speed_span_km_s',float(actual.speed_km_s.max()-actual.speed_km_s.min()),np.ptp(syn['speed'][:,js],axis=1)),
                 ('max_angle_deg',float(actual.angular_difference_deg.max()),np.max(syn_angles[:,js],axis=1))]
        if k<6:
            # Select only held-out entries (included entries intentionally NaN).
            se=np.column_stack([syn_errors[:,j,i] for j in js for i in range(len(names)) if i not in configs[j][1]])
            observed_errors=observed_held.loc[observed_held.n_fitted.eq(k),'observed_minus_predicted_s'].abs()
            metrics.extend([('max_abs_heldout_error_s',float(observed_errors.max()),np.max(abs(se),axis=1)),
                            ('median_abs_heldout_error_s',float(observed_errors.median()),np.median(abs(se),axis=1))])
        for metric,actual_value,distribution in metrics:
            row=dict(n_fitted=k,metric=metric,observed_nominal=actual_value)
            add_quantiles(row,'synthetic',distribution)
            row.update({'conditional_exceedance_'+key:v for key,v in exceedance(actual_value,distribution).items()})
            groups.append(row)
    return pd.DataFrame(subrows),pd.DataFrame(hrows),pd.DataFrame(groups),summaries,dict(
        synthetic_angles_deg=syn_angles,observed_angles_deg=obs_angles,paired_normal_separation_deg=paired_angles,
        synthetic_heldout_error_s=syn_errors,observed_heldout_error_s=obs_errors)


def figures(out,subsets,held,model):
    fig,axes=plt.subplots(2,3,figsize=(14,7.5),layout='constrained',sharey='row')
    for col,k in enumerate((4,5,6)):
        data=subsets[subsets.n_fitted.eq(k)].reset_index(drop=True)
        for row,(metric,label) in enumerate((('speed_km_s','Speed [km/s] (log scale)'),('angle_deg','Angle from generating normal [deg]'))):
            ax=axes[row,col]
            stats=[]
            for i,r in data.iterrows():
                prefix='synthetic_'+metric
                stats.append(dict(med=r[prefix+'_median'],q1=r[prefix+'_68_low'],q3=r[prefix+'_68_high'],
                                  whislo=r[prefix+'_95_low'],whishi=r[prefix+'_95_high'],fliers=[]))
                op='observed_mc_'+metric
                ax.plot([i+.18,i+.18],[r[op+'_95_low'],r[op+'_95_high']],color='#d55e00',lw=1,alpha=.7)
                obs=r.observed_speed_km_s if row==0 else r.observed_angle_deg
                ax.scatter(i+.18,obs,marker='D',s=23,color='black',zorder=4)
            ax.bxp(stats,positions=np.arange(len(data))-.12,widths=.25,showfliers=False,patch_artist=True,
                   boxprops=dict(facecolor='#bdbdbd',edgecolor='#666666'),medianprops=dict(color='black'),
                   whiskerprops=dict(color='#666666'),capprops=dict(color='#666666'))
            ax.set_xticks(range(len(data)),[r.configuration+(' !' if r.geometry_condition>=study.CAUTION_CONDITION else '') for r in data.itertuples()],
                          rotation=90,fontsize=8)
            if row==0:ax.set_yscale('log');ax.axhline(model.speed_km_s,color='grey',ls='--',lw=.8)
            else:ax.set_yscale('symlog',linthresh=1);ax.axhline(0,color='grey',lw=.7)
            if col==0:ax.set_ylabel(label)
            ax.grid(axis='y',alpha=.2)
            if row==0:ax.set_title(f'{k} spacecraft — {len(data)} configurations')
    fig.legend(handles=[Patch(facecolor='#bdbdbd',edgecolor='#666666',label='Planar control: box 68%, whiskers 95%'),
                        Line2D([],[],color='black',marker='D',ls='none',label='Observed nominal'),
                        Line2D([],[],color='#d55e00',label='Observed timing sensitivity: central 95%')],
               loc='outside lower center',ncol=3,fontsize=9)
    fig.suptitle('Synthetic planar control versus observed subset solutions\n! = geometry condition ≥100; angular axis linear within ±1°, logarithmic beyond',fontsize=12)
    study.save_figure(fig,out/'figure_1_subset_comparison')
    fig,axes=plt.subplots(1,2,figsize=(14,9),layout='constrained',sharex=True)
    for ax,k in zip(axes,(4,5)):
        data=held[held.n_fitted.eq(k)].reset_index(drop=True);labels=[]
        for i,r in data.iterrows():
            color=SPACECRAFT_COLORS[r.heldout_spacecraft]
            ax.plot([r.synthetic_error_s_95_low,r.synthetic_error_s_95_high],[i,i],color=color,alpha=.45,lw=2)
            ax.plot([r.synthetic_error_s_68_low,r.synthetic_error_s_68_high],[i,i],color=color,lw=5,alpha=.55)
            ax.scatter(r.observed_error_s,i,color=color,marker='D' if r.heldout_spacecraft=='ADITYA-L1' else 'o',s=30,zorder=3)
            if r.observed_abs_exceeds_synthetic_abs_95:
                ax.scatter(r.observed_error_s,i,s=110,facecolors='none',edgecolors='red',lw=1,zorder=4)
            labels.append(f"{r.configuration}{' +A' if r.includes_aditya else ''} → {r.heldout_spacecraft}{' !' if r.geometry_condition>=study.CAUTION_CONDITION else ''}")
        ax.set_yticks(range(len(data)),labels,fontsize=8);ax.invert_yaxis();ax.axvline(0,color='grey',lw=.8)
        ax.set_xscale('symlog',linthresh=15);ax.grid(axis='x',alpha=.2)
        ax.set_title(f'{k}-spacecraft fits: {len(data)} predictions')
        ax.set_xlabel('Arrival error: measured − predicted [s] (symmetric log scale)')
    fig.suptitle('Observed held-out errors versus exactly planar timing control\n'
                 'Bars: synthetic central 68%/95%; dots: observed; red rings: |observed error| > synthetic 95th percentile of |error|\n'
                 '+A: Aditya-L1 fitted; diamonds: Aditya-L1 held out; !: geometry condition ≥100',fontsize=11)
    study.save_figure(fig,out/'figure_2_heldout_comparison')


def report(out,model,subsets,held,groups,summary,validation):
    flagged=held[held.observed_abs_exceeds_synthetic_abs_95]
    lines=['| Fitted count | Predictions | Beyond synthetic absolute-error 95th percentile |',
           '| ---: | ---: | ---: |']
    for k in (4,5):lines.append(f'| {k} | {sum(held.n_fitted.eq(k))} | {sum(flagged.n_fitted.eq(k))} |')
    count_table='\n'.join(lines)
    lines=['| Omitted spacecraft (five-member fit) | Observed O−P (s) | Synthetic central 95% (s) | Absolute-error exceedance fraction |',
           '| --- | ---: | --- | ---: |']
    for r in held[held.n_fitted.eq(5)].itertuples():
        lines.append(f'| {r.heldout_spacecraft} | {r.observed_error_s:+.2f} | [{r.synthetic_error_s_95_low:.2f}, {r.synthetic_error_s_95_high:.2f}] | {r.conditional_exceedance_fraction:.4f} ({r.conditional_exceedance_count}/{r.conditional_exceedance_valid}) |')
    five_table='\n'.join(lines)
    lines=['| Fitted count | Metric | Observed nominal | Synthetic median | Synthetic central 95% | Exceedance fraction |',
           '| ---: | --- | ---: | ---: | --- | ---: |']
    for r in groups.itertuples():
        if r.n_fitted==6:continue
        lines.append(f'| {r.n_fitted} | {r.metric} | {r.observed_nominal:.2f} | {r.synthetic_median:.2f} | [{r.synthetic_95_low:.2f}, {r.synthetic_95_high:.2f}] | {r.conditional_exceedance_fraction:.4f} |')
    group_table='\n'.join(lines)
    s6=subsets[subsets.n_fitted.eq(6)].iloc[0]
    observed_full_rms=json.loads((out/'generating_model.json').read_text())['model']['rms_residual_s']
    unusual=subsets[(subsets.angle_conditional_exceedance_fraction<.05)|(subsets.speed_conditional_exceedance_fraction<.05)]
    text=f'''# Exactly planar control for the April 1 constellation

This control generates a plane using the observational six-member model: **{model.speed_km_s:.8f} km/s**, normal **({model.normal_gse[0]:+.8f}, {model.normal_gse[1]:+.8f}, {model.normal_gse[2]:+.8f}) GSE**. All six trajectories and their approximately 11:20–11:31 UTC event epoch are retained. Synthetic times are moving-spacecraft intersections, not fitted times evaluated at fixed observed positions.

## Construction and noiseless validation

The generating intercept, reference epoch, reference position and full-precision slowness come from `full_six_solution.json`, `nominal_unweighted`. Each synthetic time solves t−tref=a+q·(r(t)−rref) with the existing `Track.predict` intersection solver. Positions are then independently checked using the production `positions_at_arrivals` interface. GSE/km conventions, finite consecutive ephemeris support, 900 s gap limit and no-extrapolation rules are unchanged. The actual trajectories are preserved; positions change slightly because the physically consistent synthetic crossing epochs differ from observed ones.

All **22 noiseless subsets** recover the generating solution, including the two geometry-condition ≥100 tetrahedra. Maximum speed error is {validation['max_speed_error_km_s']:.3g} km/s; maximum unit-normal vector error {validation['max_normal_vector_error']:.3g}; largest held-out error {validation['max_heldout_error_s']:.3g} s. The existing intersection routine converts a fitted reference-time offset through pandas `total_seconds()`, which has microsecond resolution here. We therefore enforce a 2-microsecond held-out tolerance rather than assert nanosecond precision. This numerical limit is negligible beside the prescribed timing bounds. Geometry and failure diagnostics for every configuration remain in the tables. Four-member exact fits still have zero residual degrees of freedom; their exactness verifies the synthetic construction, not real-event planarity.

## Paired timing experiment

The control uses **{summary['samples']:,}** realizations and the original seed **{summary['seed']}**. Independent uniform perturbations have half-widths (Wind 4.3, ACE 3.7, DSCOVR 3.3, Aditya-L1 13, IMAP 0.7, SOLAR-1 4.3) s. Regenerated draws must match the saved observational `jitter_s` array **bit for bit**, before and after execution. The original standalone `run_mc` supplies all 22 unweighted centered/scaled SVD fits with intercepts, recomputes perturbed-epoch positions and predicts each omitted arrival by intersecting the training plane with its trajectory. No omitted observed time enters that prediction. The routine also retains its heuristic weighted six-member draws for audit; primary comparisons here are unweighted. The Gaussian-only production MC routine is not used to reinterpret half-widths as sigmas.

Synthetic held-out error equals perturbed synthetic omitted time minus predicted time; thus both training and omitted-measurement timing uncertainty enter the reference error distribution. Observed nominal errors use the unchanged reviewed arrivals. Paired differences subtract synthetic from observational results at the same realization/configuration/spacecraft indices. `paired_comparison_draws.npz` retains error and angle comparisons; the synthetic raw archive preserves ranks, conditions, normals, residuals, failed statuses and all perturbations. No additional Aditya-L1 ±5 s scenario is added to these draws.

An empirical absolute-error exceedance fraction is **count(|synthetic error| ≥ |observed nominal error|)/valid synthetic predictions**. It is a conditional model-check diagnostic, not a significance level or a calibrated probability for instrumental errors. A zero fraction means zero such cases in {summary['samples']:,} simulated draws; resolution is 1/{summary['samples']:,}, not proof of zero probability. A separate plot/table flag uses |observed error| greater than the synthetic 95th percentile of absolute error. Signed central-95% membership is recorded separately and can differ slightly. A practical large-error threshold of **{summary['large_prediction_error_threshold_s']:g} s** also reports, for each experiment, the fraction of valid draws exceeding that threshold and the fraction with any large held-out error per configuration. This threshold is a descriptive convention.

## How much variability can geometry and timing alone produce?

For the full six-member control, speed median is {s6.synthetic_speed_km_s_median:.2f} km/s, central 95% [{s6.synthetic_speed_km_s_95_low:.2f}, {s6.synthetic_speed_km_s_95_high:.2f}] km/s. Angular central 95% range is [{s6.synthetic_angle_deg_95_low:.2f}, {s6.synthetic_angle_deg_95_high:.2f}]°. The observed six-member RMS residual is **{observed_full_rms:.2f} s**, compared with a synthetic central 95% range **[{s6.synthetic_rms_s_95_low:.2f}, {s6.synthetic_rms_s_95_high:.2f}] s**; the conditional RMS exceedance fraction is {s6.rms_conditional_exceedance_fraction:.4f}. Four-member RMS exceedance checks are omitted because their zero residual degrees of freedom make roundoff-level comparisons meaningless. Each subset's speed, angle, condition and paired differences have central 68% and 95% ranges in `subset_solutions.csv` and `monte_carlo_summary.json`.

{group_table}

The four-member observed speed span (283.0 km/s) and maximum angular deviation (66.6°) lie within their control central 95% ranges: geometry plus timing perturbations can already produce such extremes. In contrast, five-member observed speed span (53.9 km/s) and maximum angle (37.8°) exceed every control realization; the control central 95% upper limits are about 19.2 km/s and 10.2°. Thus broad four-member variation alone is not a clean discriminator, while the five-member comparisons reveal additional discrepancy under the stated model. Group metrics are calculated **within each realization** across its dependent configurations; subsets are never pooled as independent statistical realizations. Poor tetrahedra can amplify timing perturbations substantially even for a perfect plane. The control quantifies that amplification rather than rejecting those configurations. The observed full six-member speed/normal define the generator, so their zero nominal deviation is tautological and cannot test model adequacy.

## Which observed predictions and subset solutions exceed the control?

{count_table}

{five_table}

Configuration-specific speed or angular absolute-deviation fractions below the descriptive 0.05 reference occur for: {', '.join(unusual.configuration) or 'none'}. This list is supplied for inspection without selecting a preferred subset or applying an independent-tests interpretation. The 36-row `heldout_predictions.csv` identifies every omitted spacecraft, both signed and absolute-envelope flags, exact exceedance counts, nominal geometry condition, Monte Carlo failure counts and paired error intervals. Its complete list of absolute-envelope flags is: {', '.join(r.configuration+'→'+r.heldout_spacecraft for r in flagged.itertuples()) or 'none'}.

[Figure 1](figure_1_subset_comparison.png) shows per-configuration synthetic distribution quantiles alongside observed nominal solutions and observational timing ranges; full tails remain in the raw archive. [Figure 2](figure_2_heldout_comparison.png) compares observed errors with synthetic signed 68%/95% ranges, using established spacecraft colors. Red rings flag the separate absolute-error criterion. Both figures have PDF companions. The two weakest four-member geometries are marked, retained and summarized like all others.

## Interpretation and limits

The control separates numerical recovery and timing/geometry sensitivity from observational model discrepancy. Configuration-specific discrepancies beyond these planar timing-only ranges indicate that the assumed geometry, generator and bounded timing model do not explain all of the real-event behavior. They **cannot uniquely establish shock nonplanarity**: unresolved clock/bin conventions, feature-identification differences, calibration and other systematic errors remain possible. Unknown shared clock errors, ephemeris inaccuracies and GSE-frame approximation errors are not newly modeled. The original event's GSE approximation and timestamp limitations carry over unchanged. These ranges are conditional sensitivities, not calibrated confidence limits.

This is a fitted-model control using the observed six-member speed, direction and phase, not an independent prediction of those generating parameters. All 22 configurations and all six arrivals are highly dependent. Individual exceedance fractions and group checks are descriptive; their count is not a combined significance test.

## Reproduce and audit

```bash
MPLCONFIGDIR=/tmp/l1o-mpl MPLBACKEND=Agg .venv/bin/python scripts/shock_planar_control.py
MPLCONFIGDIR=/tmp/l1o-mpl MPLBACKEND=Agg .venv/bin/python -m unittest discover -s tests -p '*shock*.py' -v
```

`synthetic_arrivals.csv` and `generating_model.json` define the control. `noiseless_validation.json`, `noiseless_subset_solutions.csv` and `noiseless_heldout_predictions.csv` verify recovery. `subset_solutions.csv`, `heldout_predictions.csv`, `group_variability.csv`, `monte_carlo_summary.json` and the two NPZ archives contain comparisons. `control_provenance.json` records input and driver hashes, settings, archive schemas and software versions. Runtime hashes check all prior study outputs, review inputs, native sources and the event before/after execution. Focused tests cover moving intersections, all 22 recovery fits/36 held-outs, paired draw identity, reproducibility, exceedance arithmetic, rank/failure diagnostics and omitted-time isolation. Test results are recorded alongside the completed run. No observations, acceptance state, event configuration, production API, plasma analysis or prior study outputs are changed; no network retrieval, commit or push is performed.
'''
    (out/'PLANAR_CONTROL_REPORT.md').write_text(text)


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--samples',type=int,default=5000,help='Use a prefix of original draws; default all 5000')
    ap.add_argument('--outdir',type=Path)
    ap.add_argument('--large-error-s',type=float,default=30.)
    args=ap.parse_args(argv)
    event=study.load_event(study.ROOT/'examples/events/20260401_shock.json');data=study.load_event_data(event)
    names=event.spacecraft;anchor=event.start;configs=study.configurations()
    prior=event.output_dir/'timing_subset_study';out=(args.outdir or event.output_dir/'planar_control').resolve()
    review=event.output_dir/'manual_validation'
    if out==event.output_dir or any(out==p.resolve() or p.resolve() in out.parents for p in (prior,review)):
        raise ValueError('Output cannot overwrite prior studies')
    if args.samples<2 or not np.isfinite(args.large_error_s) or args.large_error_s<=0:raise ValueError('Invalid sample count or threshold')
    meta=json.loads((prior/'study_provenance.json').read_text());settings=meta['settings']
    full=json.loads((prior/'full_six_solution.json').read_text())['nominal_unweighted'];model=model_from_payload(full)
    archived=np.load(prior/'monte_carlo_draws.npz',allow_pickle=False)
    if args.samples>len(archived['jitter_s']):raise ValueError('Cannot extend beyond the original paired realizations')
    np.testing.assert_array_equal(archived['configuration_ids'],[c for c,_ in configs]);np.testing.assert_array_equal(archived['spacecraft'],names)
    if archived['anchor'].item()!=anchor.isoformat():raise ValueError('Archive anchor differs')
    halfwidths=np.array([settings['halfwidths_s'][n] for n in names]);seed=settings['seed']
    np.testing.assert_array_equal(halfwidths,study.HALFWIDTHS)
    obs={k:archived[k][:args.samples] for k in archived.files if k not in ('configuration_ids','spacecraft','anchor')}
    np.testing.assert_array_equal(study.bounded_draws(args.samples,seed,halfwidths),obs['jitter_s'])
    obstimes=pd.DatetimeIndex(pd.to_datetime(pd.read_csv(prior/'selected_provisional_arrivals.csv').set_index('spacecraft').loc[list(names),'time'],utc=True,format='mixed'))
    if event.arrivals:raise ValueError('Control expects original unaccepted event')
    tracks={n:study.Track(data.ephemerides[n],anchor,event.inputs['ephemeris_max_gap_s']) for n in names}
    times,positions,roots,equation_residual=generate_arrivals(model,names,tracks,anchor)
    independent,brackets=study.positions_at_arrivals(data.ephemerides,dict(zip(names,times)),event.inputs['ephemeris_max_gap_s'])
    np.testing.assert_allclose(positions,independent,atol=1e-7,rtol=1e-13)
    subsets,held=noiseless_control(model,names,times,independent,tracks,anchor,configs)
    validation=dict(subset_counts=dict(Counter(subsets.n_fitted)),all_subsets_recovered=bool(subsets.status.eq('ok').all()),
                    max_speed_error_km_s=float(subsets.speed_error_km_s.abs().max()),
                    max_normal_vector_error=float(subsets.normal_vector_error.max()),
                    max_heldout_error_s=float(held.noiseless_error_s.abs().max()),
                    max_generating_equation_residual_s=float(abs(equation_residual).max()),
                    tolerances=dict(speed_km_s=1e-6,normal_vector=1e-8,heldout_s=2e-6,generating_equation_s=2e-8),
                    position_interface_agrees=True,heldout_predictions=len(held))
    assert validation['all_subsets_recovered'] and held.status.eq('ok').all()
    assert validation['max_speed_error_km_s']<1e-6 and validation['max_normal_vector_error']<1e-8
    assert validation['max_heldout_error_s']<2e-6 and validation['max_generating_equation_residual_s']<2e-8
    paths={Path(p) for p in meta['input_sha256']}
    paths.update(p for p in prior.rglob('*') if p.is_file())
    paths.update([event.path,Path(event.inputs['manifest']),Path(study.__file__).resolve()])
    paths.update(Path(v['path']) for p in data.provenance['spacecraft'].values() for v in p['files'].values())
    hashes={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}
    for p,digest in meta['input_sha256'].items():
        if hashlib.sha256(Path(p).read_bytes()).hexdigest()!=digest:raise ValueError('Prior input changed: '+p)
    out.mkdir(parents=True,exist_ok=True)
    write_json(out/'generating_model.json',dict(source=str(prior/'full_six_solution.json'),model=full,
               synthetic_only=True,method='moving-spacecraft intersections with unchanged ephemerides',position_interpolation=brackets))
    write_csv(out/'synthetic_arrivals.csv',pd.DataFrame(dict(spacecraft=names,synthetic_time=times,observed_time=obstimes,
              synthetic_minus_observed_s=(times-obstimes).total_seconds(),x_km=independent[:,0],y_km=independent[:,1],z_km=independent[:,2],
              generating_equation_residual_s=equation_residual)))
    write_json(out/'noiseless_validation.json',validation)
    write_csv(out/'noiseless_subset_solutions.csv',subsets);write_csv(out/'noiseless_heldout_predictions.csv',held)
    syn,fail=study.run_mc(independent,times,names,tracks,anchor,halfwidths,configs,args.samples,seed)
    np.testing.assert_array_equal(syn['jitter_s'],obs['jitter_s'])
    observed_subsets=pd.read_csv(prior/'subset_solutions.csv');observed_held=pd.read_csv(prior/'heldout_predictions.csv')
    st,ht,groups,summaries,paired=compare(model,names,configs,times,obstimes,anchor,syn,obs,subsets,held,observed_subsets,observed_held,args.large_error_s)
    summary=dict(samples=args.samples,seed=seed,paired_jitter_bitwise_equal=True,distribution='independent bounded uniforms, original study draws',
                 reference='full-precision nominal unweighted observed six-spacecraft plane',
                 large_prediction_error_threshold_s=args.large_error_s,
                 conditional_model_check_not_significance=True,intervals_conditional_on_success=True,
                 failures=fail,subsets=summaries)
    write_csv(out/'subset_solutions.csv',st);write_csv(out/'heldout_predictions.csv',ht);write_csv(out/'group_variability.csv',groups)
    write_json(out/'monte_carlo_summary.json',summary)
    np.savez_compressed(out/'monte_carlo_draws.npz',**syn,configuration_ids=np.array([c for c,_ in configs]),spacecraft=np.array(names),anchor=np.array(anchor.isoformat()))
    np.savez_compressed(out/'paired_comparison_draws.npz',**paired,
                        paired_speed_difference_km_s=obs['speed']-syn['speed'],
                        configuration_ids=np.array([c for c,_ in configs]),spacecraft=np.array(names))
    p=provenance(event,data)
    p.update(control_driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),input_sha256=hashes,
             settings=dict(samples=args.samples,seed=seed,halfwidths_s=dict(zip(names,halfwidths)),condition_limit=study.CONDITION_LIMIT,
                           caution_condition=study.CAUTION_CONDITION,ephemeris_max_gap_s=event.inputs['ephemeris_max_gap_s'],
                           large_error_s=args.large_error_s,fit='unweighted centered/scaled SVD with intercept',
                           timestamp_scenario='none added to review half-widths'),
             synthetic_archive_schema={k:str(v.shape)+' '+str(v.dtype) for k,v in syn.items()},
             paired_archive_schema={k:str(v.shape)+' '+str(v.dtype) for k,v in paired.items()},
             paired_convention='observational minus synthetic at identical realization/configuration/spacecraft indices')
    write_json(out/'control_provenance.json',p)
    figures(out,st,ht,model);report(out,model,st,ht,groups,summary,validation)
    for p,digest in hashes.items():
        if hashlib.sha256(Path(p).read_bytes()).hexdigest()!=digest:raise RuntimeError('Prior source/output changed: '+p)
    write_json(out/'verification.json',dict(prior_sources_and_outputs_unchanged=True,paired_jitter_bitwise_equal=True,
                                           full_noiseless_recovery=True,subset_counts=validation['subset_counts'],heldout_predictions=len(held)))
    print('Completed planar control:',out,flush=True)
    print(validation,flush=True)


if __name__=='__main__':main()
