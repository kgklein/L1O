#!/usr/bin/env python3
"""Quantitative proposal summary drawn from existing April 1 results only.

No detector, timing inversion, Monte Carlo, or timestamp sensitivity is run.
MPLCONFIGDIR=/tmp/l1o-mpl MPLBACKEND=Agg .venv/bin/python scripts/plot_links_quantitative_summary.py
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, FixedLocator, FixedFormatter
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import pandas as pd

from l1obs.analysis.shocks.event import load_event
from l1obs.analysis.shocks.data import load_event_data, native_cadence
from l1obs.analysis.shocks.geometry import positions_at_arrivals
from l1obs.analysis.shocks.visualization import COMPONENT_STYLES, _broken_profile
from l1obs.analysis.shocks.reporting import write_json, write_csv
from l1obs.config import SPACECRAFT, SPACECRAFT_COLORS

ROOT=Path(__file__).resolve().parents[1]
WIDTH,HEIGHT=7.4,11.8
VIEW=dict(elev=25,azim=-88)


def load_inputs():
    event=load_event(ROOT/'examples/events/20260401_shock.json');data=load_event_data(event)
    obs=event.output_dir/'timing_subset_study';review=event.output_dir/'manual_validation';control=event.output_dir/'planar_control'
    full=json.loads((obs/'full_six_solution.json').read_text())
    subsets=pd.read_csv(obs/'subset_solutions.csv');held=pd.read_csv(obs/'heldout_predictions.csv')
    arrivals=pd.read_csv(review/'shock_arrival_validation.csv').set_index('spacecraft').loc[list(event.spacecraft)]
    details=json.loads((review/'validation_details.json').read_text())
    residuals=pd.read_csv(obs/'full_six_arrival_residuals.csv').set_index('spacecraft').loc[list(event.spacecraft)]
    mc=json.loads((obs/'monte_carlo_summary.json').read_text())
    groups=pd.read_csv(control/'group_variability.csv')
    control_summary=json.loads((control/'monte_carlo_summary.json').read_text())
    settings=json.loads((obs/'study_provenance.json').read_text())['settings']
    names=event.spacecraft
    times=pd.DatetimeIndex(pd.to_datetime(arrivals.measured_50_time,utc=True,format='mixed'))
    saved=full['nominal_unweighted']
    np.testing.assert_array_equal(times,pd.DatetimeIndex(pd.to_datetime(saved['observed_times'],utc=True,format='mixed')))
    np.testing.assert_array_equal(times,pd.DatetimeIndex(pd.to_datetime(residuals.observed_time,utc=True,format='mixed')))
    np.testing.assert_allclose(residuals.residual_s,saved['residuals_s'],atol=1e-12)
    positions=np.array([full['positions_km'][n] for n in names])
    checked,brackets=positions_at_arrivals(data.ephemerides,dict(zip(names,times)),event.inputs['ephemeris_max_gap_s'])
    np.testing.assert_allclose(positions,checked,rtol=1e-13,atol=1e-7)
    if event.arrivals or arrivals.accepted.any():raise ValueError('Expected the existing provisional arrivals')
    if Counter(subsets.n_fitted)!={4:15,5:6,6:1} or Counter(held.n_fitted)!={4:30,5:6}:raise ValueError('Wrong subset/prediction counts')
    selected=[subsets[subsets.n_fitted.eq(6)].iloc[0]]
    for omitted in ('ADITYA-L1','DSCOVR'):
        rows=subsets[subsets.n_fitted.eq(5)&subsets.excluded.map(lambda s:json.loads(s)==[omitted])]
        if len(rows)!=1:raise ValueError('Ambiguous subset')
        selected.append(rows.iloc[0])
    reference=pd.Timestamp(saved['reference_time']);centroid=positions.mean(0)
    offsets=(times-reference).total_seconds().to_numpy()
    models=[]
    for row in selected:
        included=json.loads(row.included);ix=[names.index(n) for n in included]
        n=row[['nx_gse','ny_gse','nz_gse']].to_numpy(float);q=n/row.speed_km_s
        # Recover only the phase of an ALREADY FIT unweighted centered model.
        # Its intercept is mean(y), since centered position columns sum to zero.
        # This algebra renders the saved fit; it does not solve a new inversion.
        rref=positions[ix].mean(0);intercept=float(offsets[ix].mean())
        predicted=intercept+(positions[ix]-rref)@q
        saved_residuals=json.loads(row.residuals_s)
        np.testing.assert_allclose(offsets[ix]-predicted,[saved_residuals[name] for name in included],atol=1e-8)
        center=rref-centroid-intercept*row.speed_km_s*n
        if len(ix)==6:
            np.testing.assert_allclose(n,saved['normal_gse'],atol=1e-13)
            np.testing.assert_allclose(intercept,saved['offset_s'],atol=1e-12)
            np.testing.assert_allclose(rref,saved['reference_position_km'],atol=1e-7)
        angle=float(np.degrees(np.arctan2(np.linalg.norm(np.cross(n,saved['normal_gse'])),n@np.array(saved['normal_gse']))))
        np.testing.assert_allclose(angle,row.angular_difference_deg,atol=1e-10)
        models.append(dict(configuration=row.configuration,included=included,excluded=json.loads(row.excluded),normal=n,
                           slowness_s_km=q,speed_km_s=row.speed_km_s,angular_difference_deg=row.angular_difference_deg,
                           reference_position_km=rref,intercept_s_at_common_reference=intercept,
                           plane_center_relative_km=center,phase_residual_check_max_s=float(np.max(abs(offsets[ix]-predicted-np.array([saved_residuals[name] for name in included]))))))
    for name,row in arrivals.iterrows():
        if pd.Timestamp(row.proposed_time)!=pd.Timestamp(details['detections'][name]['candidates'][0]['crossing_time']):raise ValueError('Arrival proposal mismatch')
        np.testing.assert_allclose(native_cadence(data.magnetic[name]),row.native_cadence_s,atol=1e-9)
    for k in (4,5):
        row=groups[groups.n_fitted.eq(k)&groups.metric.eq('max_angle_deg')].iloc[0]
        np.testing.assert_allclose(row.observed_nominal,subsets[subsets.n_fitted.eq(k)].angular_difference_deg.max(),atol=1e-12)
    paths=[obs/'TIMING_SUBSET_REPORT.md',control/'PLANAR_CONTROL_REPORT.md',obs/'full_six_solution.json',
           obs/'subset_solutions.csv',obs/'heldout_predictions.csv',obs/'full_six_arrival_residuals.csv',
           obs/'monte_carlo_summary.json',obs/'study_provenance.json',review/'shock_arrival_validation.csv',
           review/'validation_details.json',review/'shock_arrival_validation.png',review/'REPORT.md',
           control/'group_variability.csv',control/'monte_carlo_summary.json']
    return dict(event=event,data=data,arrivals=arrivals,details=details,full=saved,subsets=subsets,held=held,
                positions=positions,centroid=centroid,models=models,reference=reference,brackets=brackets,
                condition_caution=settings['study_caution_condition'],mc=mc,control_summary=control_summary,paths=paths)


def figure_text(fig,x,y,text,**kw):
    return fig.text(x/WIDTH,y/HEIGHT,text,**kw)


def magnetic_panels(fig,x):
    names=x['event'].spacecraft
    figure_text(fig,.48,11.48,'April 1, 2026: arrivals, reconstruction and predictive skill',fontsize=11.6,weight='semibold')
    figure_text(fig,.48,11.16,'A  Native magnetic crossings used for timing review',fontsize=10,weight='bold')
    figure_text(fig,.48,10.96,'Provisional physical arrivals tᵢ are annotated; native GSE measurements retain their archive epochs.',fontsize=7.8,color='.3')
    handles=[Line2D([],[],color='black',lw=.8,label='|B|')]
    handles += [Line2D([],[],color=c,ls=ls,lw=.7,label=label) for c,ls,label in COMPONENT_STYLES]
    handles += [Line2D([],[],color='#e69f00',ls='--',lw=.8,label='proposal'),
                Line2D([],[],color='purple',lw=.7,label='50% ramp'),Line2D([],[],color='purple',ls=':',lw=.7,label='10 / 90%')]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.55,10.83/HEIGHT),ncol=7,frameon=False,
               fontsize=7.2,handlelength=1.6,columnspacing=1.2,handletextpad=.4,borderpad=0)
    audits=[];axes=[]
    for i,name in enumerate(names):
        bottom=10.15-i*.525
        ax=fig.add_axes([1.15/WIDTH,bottom/HEIGHT,5.98/WIDTH,.40/HEIGHT],sharex=axes[0] if axes else None);axes.append(ax)
        row=x['arrivals'].loc[name];proposed=pd.Timestamp(row.proposed_time);selected=pd.Timestamp(row.measured_50_time)
        f=x['data'].magnetic[name];cadence=row.native_cadence_s;offset=row.timestamp_offset_s
        margin=pd.Timedelta(seconds=60+2*cadence)
        view=f.loc[proposed-margin:proposed+margin]
        profile=_broken_profile(view,('b_mag','bx_gse','by_gse','bz_gse'),1.5*cadence)
        t=(profile.index-proposed).total_seconds()
        ax.plot(t,profile.b_mag,color='black',lw=.8)
        for column,(c,ls,label) in zip(('bx_gse','by_gse','bz_gse'),COMPONENT_STYLES):ax.plot(t,profile[column],color=c,ls=ls,lw=.55)
        mask=abs((f.index-proposed).total_seconds())<=60
        ax.plot((f.index[mask]-proposed).total_seconds(),f.b_mag[mask],color='black',marker='.',ls='none',ms=1.1)
        ax.axvline(0,color='#e69f00',ls='--',lw=.7)
        m=x['details']['measurements'][name]['reference_variants'][0]
        for a,b in ((-50-offset,-20-offset),(20-offset,50-offset)):ax.axvspan(a,b,color='steelblue',alpha=.065,zorder=0)
        thresholds={key:m[key]-offset for key in ('t10','t50','t90')}
        for key,tau in thresholds.items():ax.axvline(tau,color='purple',ls='-' if key=='t50' else ':',lw=.65)
        local=f.loc[mask,['b_mag','bx_gse','by_gse','bz_gse']].to_numpy()
        ax.set_ylim(np.nanmin(local)-2,np.nanmax(local)+3)
        ax.set_xlim(-60,60);ax.set_xticks([-60,-30,0,30,60]);ax.yaxis.set_major_locator(MaxNLocator(nbins=2))
        ax.grid(axis='x',alpha=.12,lw=.45);ax.tick_params(labelsize=6.9,length=2,pad=2)
        ax.tick_params(axis='x',labelbottom=i==5,bottom=i==5)
        for side in ('top','right'):ax.spines[side].set_visible(False)
        for side in ('left','bottom'):ax.spines[side].set_color('.7');ax.spines[side].set_linewidth(.4)
        figure_text(fig,.47,bottom+.23,SPACECRAFT[name].label,color=SPACECRAFT_COLORS[name],fontsize=8,weight='bold',ha='left')
        figure_text(fig,.47,bottom+.08,f'{cadence:g} s',color='.4',fontsize=6.9)
        time=selected.strftime('%H:%M:%S') if cadence>=3 else selected.strftime('%H:%M:%S.%f')[:-5]
        ax.text(.99,1.04,f'tᵢ {time} UTC  ·  ±{row.preliminary_uncertainty_s:g} s',transform=ax.transAxes,
                ha='right',va='bottom',fontsize=7,clip_on=False,bbox=dict(facecolor='white',alpha=.88,pad=.5,edgecolor='none'))
        # Assert plot samples are original native records; only plotting gap NaNs
        # may be added. No magnetic alignment/interpolation/resampling is done.
        pd.testing.assert_frame_equal(profile.loc[view.index,list(profile.columns)],view[list(profile.columns)],check_freq=False,check_flags=False)
        audits.append(dict(spacecraft=name,proposed_time=row.proposed_time,selected_physical_time=row.measured_50_time,
                           cadence_s=cadence,native_zoom_samples=int(mask.sum()),threshold_plot_offsets_s=thresholds,
                           archive_timestamp_offset_s=offset,samples_unchanged=True))
    figure_text(fig,.17,9.05,'B [nT]',rotation=90,fontsize=8,ha='center',va='center')
    figure_text(fig,4.14,7.27,'Seconds from each automatic proposal (display only; native epochs unchanged)',fontsize=8,ha='center')
    return audits


def geometry_panels(fig,x):
    figure_text(fig,.48,7.01,'B  Planar timing reconstructions in GSE',fontsize=9.6,weight='bold')
    ref=x['reference'].strftime('%H:%M:%S.%f')[:-5]
    figure_text(fig,.48,6.82,f'Fronts at {ref} UTC; points at their own crossing epochs. Coordinates: 10⁵ km.',fontsize=7.1,color='.3')
    r=(x['positions']-x['centroid'])/1e5
    extent=float(np.max(abs(r)))*1.35
    axes=[];plane_checks=[]
    labels=['B1  All six','B2  Without Aditya-L1','B3  Without DSCOVR']
    for j,(model,title) in enumerate(zip(x['models'],labels)):
        left=.32+j*1.55
        ax=fig.add_axes([left/WIDTH,5.30/HEIGHT,1.48/WIDTH,1.38/HEIGHT],projection='3d',computed_zorder=False)
        ax.set_proj_type('ortho');ax.view_init(**VIEW);axes.append(ax)
        center=model['plane_center_relative_km']/1e5;n=model['normal']
        helper=np.eye(3)[np.argmin(abs(n))];u=np.cross(n,helper);u/=np.linalg.norm(u);v=np.cross(n,u)
        grid=np.array([[-1,-1],[1,-1],[1,1],[-1,1]])*.60*extent
        # Same finite rectangular plane + normal-arrow convention as
        # l1obs.analysis.shocks.visualization.plot_geometry (not an ellipse).
        vertices=center+grid[:,0,None]*u+grid[:,1,None]*v
        equation_error=(vertices-center)@n
        np.testing.assert_allclose(equation_error,0.,atol=1e-12)
        np.testing.assert_allclose(np.cross(u,v),n,atol=1e-13)
        ax.add_collection3d(Poly3DCollection([vertices],facecolor='#8397a7',alpha=.20,edgecolor='#596d7d',lw=.6,zorder=1))
        for step in (-.3,0,.3):
            segment=center+step*extent*u+np.array([-.60,.60])[:,None]*extent*v
            ax.plot(*segment.T,color='#596d7d',alpha=.3,lw=.35,zorder=2)
        ax.quiver(*center,*n,length=.6*extent,normalize=True,color='black',linewidth=1.1,arrow_length_ratio=.13,zorder=6)
        for name,point in zip(x['event'].spacecraft,r):
            omitted=name in model['excluded']
            ax.scatter(*point,s=13,facecolor='white' if omitted else SPACECRAFT_COLORS[name],
                       edgecolor=SPACECRAFT_COLORS[name],lw=.65,depthshade=False,zorder=7)
        for setter in (ax.set_xlim,ax.set_ylim,ax.set_zlim):setter(-extent,extent)
        ax.set_box_aspect((1,1,1),zoom=.95)
        for axis in (ax.xaxis,ax.yaxis,ax.zaxis):
            axis.set_ticks([-4,4]);axis.set_pane_color((1,1,1,0));axis.line.set_color('.65')
            axis._axinfo['grid']['color']=(.85,.85,.85,.55);axis._axinfo['grid']['linewidth']=.35
        ax.tick_params(labelsize=6.7,pad=-2,length=1)
        ax.set_xlabel('Δx',fontsize=7,labelpad=-9);ax.set_ylabel('Δy',fontsize=7,labelpad=-9);ax.set_zlabel('Δz',fontsize=7,labelpad=-9)
        figure_text(fig,left+.74,6.65,title,fontsize=7.4,weight='bold',ha='center')
        figure_text(fig,left+.74,5.09,f"{model['speed_km_s']:.1f} km/s  ·  Δθ {model['angular_difference_deg']:.2f}°",fontsize=7.3,ha='center')
        plane_checks.append(dict(configuration=model['configuration'],maximum_plane_normal_error=float(np.max(abs(equation_error))),
                                 physical_axis_limits_1e5_km=[-extent,extent],view=VIEW,
                                 common_front_utc=x['reference'],excluded_points_hollow=model['excluded']))
    handles=[Line2D([],[],marker='o',ls='none',ms=3.5,color=SPACECRAFT_COLORS[n],label=SPACECRAFT[n].label) for n in x['event'].spacecraft]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(2.60/WIDTH,5.04/HEIGHT),ncol=3,
               fontsize=7.1,frameon=False,handletextpad=.25,columnspacing=.75,borderpad=0,labelspacing=.25)
    figure_text(fig,2.60,4.65,'Hollow markers denote omitted spacecraft; all three views share axes and scale.',fontsize=6.8,color='.35',ha='center')
    return axes,plane_checks


def spread_panel(fig,x):
    figure_text(fig,5.12,7.01,'C  All 22 provisional fits',fontsize=9.3,weight='bold')
    ax=fig.add_axes([5.35/WIDTH,5.18/HEIGHT,1.78/WIDTH,1.48/HEIGHT])
    rows=x['subsets']
    for k,marker in ((4,'^'),(5,'s'),(6,'*')):
        for row in rows[rows.n_fitted.eq(k)].itertuples():
            col='.55' if k==4 else SPACECRAFT_COLORS[json.loads(row.excluded)[0]] if k==5 else 'black'
            ax.scatter(row.angular_difference_deg,row.speed_km_s,marker=marker,color=col,
                       s=55 if k==6 else 19,zorder=4 if k==6 else 3,edgecolor='white',lw=.2)
            if row.geometry_condition>=x['condition_caution']:
                ax.scatter(row.angular_difference_deg,row.speed_km_s,s=45,facecolors='none',edgecolors='.55',lw=.55,zorder=2)
    for model,label,where,col in [(x['models'][1],'−Aditya-L1',(18,437),SPACECRAFT_COLORS['ADITYA-L1']),
                                  (x['models'][2],'−DSCOVR',(42,338),SPACECRAFT_COLORS['DSCOVR'])]:
        ax.scatter(model['angular_difference_deg'],model['speed_km_s'],s=55,facecolors='none',edgecolors=col,lw=.8,zorder=5)
        ax.annotate(label,(model['angular_difference_deg'],model['speed_km_s']),xytext=where,textcoords='data',
                    fontsize=7,color=col,arrowprops=dict(arrowstyle='-',lw=.45,color=col),ha='left')
    ax.set_xlim(-3,73);ax.set_ylim(120,455);ax.set_xticks([0,30,60]);ax.set_yticks([150,300,450])
    ax.set_xlabel('Angle from full normal [deg]',fontsize=7.6,labelpad=2);ax.set_ylabel('Speed [km/s]',fontsize=7.6,labelpad=2)
    ax.tick_params(labelsize=7,length=2,pad=2);ax.grid(alpha=.13,lw=.4)
    for side in ('top','right'):ax.spines[side].set_visible(False)
    handles=[Line2D([],[],ls='none',marker=m,color=c,ms=4,label=label) for m,c,label in [('^','.55','4'),('s','.3','5'),('*','black','6 spacecraft')]]
    ax.legend(handles=handles,loc='lower left',fontsize=6.9,ncol=1,frameon=False,handletextpad=.3,labelspacing=.15,borderpad=.15)
    maxima=[rows[rows.n_fitted.eq(k)].angular_difference_deg.max() for k in (4,5)]
    figure_text(fig,6.24,4.79,'5-fit color: omitted spacecraft',fontsize=7,ha='center',color='.3')
    figure_text(fig,6.24,4.65,f'Max Δθ: 4 fits {maxima[0]:.1f}°; 5 fits {maxima[1]:.1f}°',fontsize=7,ha='center',color='.3')
    return ax


def prediction_panels(fig,x):
    figure_text(fig,.48,4.43,'D  Leave-one/two-out timing prediction errors',fontsize=10,weight='bold')
    figure_text(fig,.48,4.23,'Dots: nominal observed − predicted. Thick/thin bars: central 68%/95% bounded timing sensitivity.',fontsize=7.6,color='.3')
    axes=[]
    for k,left,width in ((4,1.50,2.42),(5,5.18,1.95)):
        table=x['held'][x['held'].n_fitted.eq(k)].reset_index(drop=True)
        ax=fig.add_axes([left/WIDTH,.65/HEIGHT,width/WIDTH,3.31/HEIGHT]);axes.append(ax)
        for i,row in enumerate(table.itertuples()):
            c=SPACECRAFT_COLORS[row.heldout_spacecraft]
            ax.plot([row.error_mc_95_low_s,row.error_mc_95_high_s],[i,i],color=c,lw=.8,alpha=.55,solid_capstyle='butt')
            ax.plot([row.error_mc_68_low_s,row.error_mc_68_high_s],[i,i],color=c,lw=2.4,alpha=.85,solid_capstyle='butt')
            ax.scatter(row.observed_minus_predicted_s,i,color=c,s=11,
                       marker='D' if row.heldout_spacecraft=='ADITYA-L1' else 'o',zorder=4)
        labels=[f"{r.configuration}{' +A' if r.includes_aditya else ''} → {r.heldout_spacecraft}{' !' if r.geometry_condition>=x['condition_caution'] else ''}" for r in table.itertuples()]
        ax.set_yticks(range(len(table)),labels,fontsize=7.05 if k==4 else 7.4);ax.invert_yaxis()
        ax.set_ylim(len(table)-.5,-.5);ax.set_xscale('symlog',linthresh=15);ax.set_xlim(-1100,1100)
        ticks=[-1000,-100,-10,0,10,100,1000]
        ax.xaxis.set_major_locator(FixedLocator(ticks));ax.xaxis.set_major_formatter(FixedFormatter(['−1000','−100','−10','0','10','100','1000']))
        ax.tick_params(axis='x',labelsize=6.8,length=2,pad=2);ax.tick_params(axis='y',length=0,pad=3)
        ax.axvline(0,color='.65',lw=.7,zorder=0);ax.grid(axis='x',color='.9',lw=.4)
        ax.set_title(f'{k}-spacecraft fits · {len(table)} omitted arrivals',fontsize=8.2,pad=6,loc='left')
        for side in ('top','right','left'):ax.spines[side].set_visible(False)
        ax.spines['bottom'].set_color('.65')
        ax.set_xlabel('Observed − predicted [s] (symlog)',fontsize=7.5,labelpad=3)
    figure_text(fig,.48,.24,f"+A: Aditya-L1 fitted; ◆: Aditya-L1 held out; !: geometry condition ≥{x['condition_caution']:g}. Ranges are not confidence limits.",fontsize=7.3,color='.3')
    five=x['held'][x['held'].n_fitted.eq(5)]
    worst=five.iloc[five.observed_minus_predicted_s.abs().argmax()]
    figure_text(fig,.48,.07,f"Six-spacecraft RMS: {x['full']['rms_residual_s']:.2f} s. Largest five-member held-out error: {worst.observed_minus_predicted_s:+.1f} s ({worst.heldout_spacecraft}).",fontsize=7.3,color='.3')
    return axes


def validate_layout(fig):
    fig.canvas.draw();renderer=fig.canvas.get_renderer()
    texts=list(fig.texts)
    for ax in fig.axes:
        texts += [ax.xaxis.label,ax.yaxis.label,ax.title]
        if hasattr(ax,'zaxis'):texts.append(ax.zaxis.label)
    texts=[t for t in texts if t.get_text()]
    boxes=[t.get_window_extent(renderer) for t in texts]
    clashes=[(texts[i].get_text(),texts[j].get_text()) for i,a in enumerate(boxes) for j,b in enumerate(boxes) if j>i and a.overlaps(b)]
    clipped=[t.get_text() for t,b in zip(texts,boxes) if not fig.bbox.contains(b.x0,b.y0) or not fig.bbox.contains(b.x1,b.y1)]
    arrival_clashes=sum(t.get_window_extent(renderer).overlaps(other.bbox) for ax in fig.axes[:6] for t in ax.texts for other in fig.axes[:6])
    row_clashes=[]
    for ax in fig.axes[-2:]:
        labels=[t.get_window_extent(renderer) for t in ax.get_yticklabels()]
        row_clashes.append(sum(a.overlaps(b) for i,a in enumerate(labels) for b in labels[i+1:]))
    if clashes or clipped or arrival_clashes or any(row_clashes):
        raise ValueError(f'Layout conflict: {clashes}, clipped {clipped}, arrival {arrival_clashes}, rows {row_clashes}')
    return dict(title_axis_note_overlaps=clashes,clipped_titles_axes_notes=clipped,
                arrival_annotations_over_measured_traces=arrival_clashes,prediction_row_label_collisions=row_clashes)


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--outdir',type=Path);args=ap.parse_args(argv)
    x=load_inputs();out=(args.outdir or x['event'].output_dir/'links_quantitative_summary').resolve()
    old=[x['event'].output_dir/p for p in ('manual_validation','timing_subset_study','planar_control','links_proposal_visualization')]
    if any(out==p.resolve() or p.resolve() in out.parents for p in old):raise ValueError('Output would overwrite a previous product')
    paths=set(x['paths']);paths.update([x['event'].path,Path(x['event'].inputs['manifest']),ROOT/'l1obs/config.py'])
    paths.update(Path(v['path']) for p in x['data'].provenance['spacecraft'].values() for v in p['files'].values())
    for directory in old:paths.update(p for p in directory.rglob('*') if p.is_file())
    hashes={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}
    out.mkdir(parents=True,exist_ok=True)
    mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.linewidth':.5,'pdf.fonttype':42,
                         'ps.fonttype':42,'svg.fonttype':'none','savefig.dpi':600,'axes.unicode_minus':True})
    fig=plt.figure(figsize=(WIDTH,HEIGHT),facecolor='white')
    a=magnetic_panels(fig,x);g,geometry_checks=geometry_panels(fig,x);scatter=spread_panel(fig,x);held_axes=prediction_panels(fig,x)
    # Quantitative validation of shared geometry display ranges, independent of
    # numerical model fitting (none is performed by this script).
    for ax in g[1:]:
        np.testing.assert_allclose(ax.get_xlim(),g[0].get_xlim());np.testing.assert_allclose(ax.get_ylim(),g[0].get_ylim())
        np.testing.assert_allclose(ax.get_zlim(),g[0].get_zlim());np.testing.assert_allclose(ax.get_box_aspect(),g[0].get_box_aspect())
        assert ax.elev==g[0].elev and ax.azim==g[0].azim
    layout_checks=validate_layout(fig)
    for ext in ('pdf','svg','png'):fig.savefig(out/f'links_quantitative_summary.{ext}',dpi=600,facecolor='white')
    fig.savefig(out/'links_quantitative_summary_preview.png',dpi=150,facecolor='white')
    plt.close(fig)
    write_csv(out/'configuration_key.csv',x['subsets'][['configuration','n_fitted','included','excluded','geometry_condition','speed_km_s','angular_difference_deg']])
    write_json(out/'geometry_rendering.json',dict(front_reference_utc=x['reference'],coordinate_system='GSE',
              position_units='km',display_units='1e5 km',display_origin_km=x['centroid'],
              positions_at_own_arrivals_km=dict(zip(x['event'].spacecraft,x['positions'])),
              position_interpolation=x['brackets'],models=x['models']))
    caption=f'''# Quantitative April 1, 2026 shock-timing summary

**From native magnetic crossings to omitted-spacecraft predictions.** **A**, six native-cadence GSE records retain their archive epochs. Offsets are relative to automatic proposals (orange dashed); purple markers show saved local 10%, 50% and 90% magnitude-ramp crossings, and blue bands identify reference intervals. Annotated physical arrivals tᵢ and conservative review half-widths are the timing inputs. **B1–B3**, rectangular planar fronts and propagation normals for all six spacecraft and five-member fits excluding Aditya-L1 or DSCOVR. Fronts are evaluated at {x['reference'].strftime('%H:%M:%S.%f')[:-5]} UTC with identical orthographic views, axis limits and centroid-relative GSE coordinates. Points lie at their individual crossing epochs, not necessarily on the instantaneous front; omitted spacecraft are hollow. **C**, normal separations and speeds for all 15 four-, six five- and one six-member configurations. Five-member colors identify the omitted spacecraft; subtle rings flag geometry condition ≥{x['condition_caution']:g}. **D**, all 30 two-omission predictions from four-member fits and six leave-one-out predictions from five-member fits. Dots are nominal observed-minus-predicted times; thick/thin bars are the observational study's central 68%/95% bounded timing-sensitivity ranges, including omitted-arrival uncertainty. Diamonds denote Aditya-L1 held out; +A denotes it included; ! marks conditioning cautions. The error axis is linear within ±15 s and logarithmic beyond. IDs map to `configuration_key.csv`. Four-member exact fits have zero residual degrees of freedom and are not planarity tests. All reconstructions condition on the adopted planar model and provisional arrivals. These dependent sensitivity ranges are not calibrated confidence intervals; discrepancies do not uniquely establish nonplanarity or clock errors.

Figure: `links_quantitative_summary.pdf/.svg/.png` · {WIDTH:g} × {HEIGHT:g} in · PNG 600 dpi. PDF fonts are embedded; SVG text and geometry remain vector graphics.

```bash
MPLCONFIGDIR=/tmp/l1o-mpl MPLBACKEND=Agg .venv/bin/python scripts/plot_links_quantitative_summary.py
```

SOLAR-1's existing +0.5 s bin-center convention is already included in tᵢ; magnetic sample timestamps and archive-label ramp markers are not shifted. No detector, timing inversion, Monte Carlo or timing-systematics experiment is run. The displayed subset phase/intercepts are algebraically evaluated from the saved unweighted centered fits: a = mean(t−tref) and rref = mean(r) over the included spacecraft. Their saved residuals are checked to ensure identical fitted planes. Original input and previous-result hashes are retained in `figure_validation.json` and verified unchanged. Plane patch extents and arrow lengths are display choices, not estimates of shock extent or normal-vector magnitude. No commit or push is performed.
'''
    (out/'CAPTION.md').write_text(caption)
    (out/'REPRODUCE.md').write_text('```bash\nMPLCONFIGDIR=/tmp/l1o-mpl MPLBACKEND=Agg .venv/bin/python scripts/plot_links_quantitative_summary.py\n```\n')
    for path,digest in hashes.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=digest:raise RuntimeError('Input/previous product changed: '+path)
    write_json(out/'figure_validation.json',dict(original_sources_and_results_unchanged=True,input_sha256=hashes,
              plotting_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              figure_size_inches=[WIDTH,HEIGHT],png_dpi=600,no_inversions=True,no_new_monte_carlo=True,
              print_layout_checks=layout_checks,native_panel_checks=a,geometry_checks=geometry_checks,scatter_points=len(x['subsets']),
              heldout_counts=dict(Counter(x['held'].n_fitted)),spacecraft_colors=SPACECRAFT_COLORS,
              interpretation='Observational bounded timing sensitivity in D; no synthetic error bars substituted'))
    print('Quantitative summary exported:',out)


# Command-line entry is below the horizontal layout helper.


def export_horizontal(width=10.5, height=6.2):
    """Reflow the existing vector artists into nested GridSpec regions.

    Only axes/text placement changes; the plotting functions and data are shared
    verbatim with the portrait export. Portrait files are never written here.
    """
    from matplotlib.gridspec import GridSpec
    x=load_inputs()
    mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42,'svg.fonttype':'none'})
    fig=plt.figure(figsize=(WIDTH,HEIGHT),facecolor='white')
    magnetic_panels(fig,x);geometry_panels(fig,x);spread_panel(fig,x);prediction_panels(fig,x)
    originals=[(ax,ax.get_position().frozen()) for ax in fig.axes]
    signatures=[[(np.asarray(l.get_xdata()).copy(),np.asarray(l.get_ydata()).copy()) for l in ax.lines] for ax in fig.axes]
    fig.set_size_inches(width,height)
    outer=GridSpec(1,2,figure=fig,left=.025,right=.985,bottom=.055,top=.90,width_ratios=[45,55],wspace=.12)
    left=outer[0].subgridspec(2,1,height_ratios=[64,36],hspace=.17)
    lower=left[1].subgridspec(1,2,width_ratios=[70,30],wspace=.12)
    targets=[left[0].get_position(fig),lower[0].get_position(fig),lower[1].get_position(fig),outer[1].get_position(fig)]
    # Source regions in the original figure's physical-inch coordinates.
    sources=[(.10,7.20,7.20,11.28),(.25,4.57,5.00,7.12),(5.02,4.57,7.30,7.12),(.25,.0,7.30,4.55)]
    def transform(px,py,group):
        a,b,c,d=sources[group];t=targets[group]
        return t.x0+(px-a)/(c-a)*t.width,t.y0+(py-b)/(d-b)*t.height
    def group_axis(i):return 0 if i<6 else 1 if i<9 else 2 if i==9 else 3
    for i,(ax,b) in enumerate(originals):
        group=group_axis(i)
        lo=transform(b.x0*WIDTH,b.y0*HEIGHT,group);hi=transform(b.x1*WIDTH,b.y1*HEIGHT,group)
        ax.set_position([lo[0],lo[1],hi[0]-lo[0],hi[1]-lo[1]])
    for t in fig.texts:
        px,py=np.array(t.get_position())*[WIDTH,HEIGHT]
        if py>11.3:t.set_position((.025,.965));continue
        group=0 if py>7.15 else (3 if py<4.56 else (1 if px<5.02 else 2))
        t.set_position(transform(px,py,group))
    # Shared legends follow their respective regions, without rasterization.
    for legend,point,group in zip(fig.legends,[(4.07,10.83),(2.60,5.04)],[0,1]):
        legend.set_bbox_to_anchor(transform(*point,group),transform=fig.transFigure)
        legend.set(ncols=7 if group==0 else 3)
        for text in legend.get_texts():text.set_fontsize(6.3)
    # Adapt text to the available columns, retaining the quantitative labels.
    for t in fig.texts:
        text=t.get_text()
        if text.startswith('April 1'):continue
        if text.startswith('A  '):t.set_fontsize(8)
        elif text.startswith('B  '):t.set_text('B  Planar timing geometry');t.set_fontsize(8)
        elif text.startswith('C  '):t.set_text('C  All 22 fits');t.set_fontsize(8)
        elif text.startswith('D  '):t.set_fontsize(9)
        elif text.startswith('Provisional physical'):t.set_text('Native GSE; annotated physical arrivals used in timing fits.');t.set_fontsize(7)
        elif text.startswith('Fronts at'):t.set_text('GSE, 10⁵ km; fronts at 11:19:38.6 UTC');t.set_fontsize(6.5)
        elif text.startswith('B2'):t.set_text('B2  −Aditya-L1');t.set_fontsize(6.8)
        elif text.startswith('B3'):t.set_text('B3  −DSCOVR');t.set_fontsize(6.8)
        elif 'km/s  ·  Δθ' in text:t.set_text(text.replace('  ·  ','\n'));t.set_fontsize(6.3)
        elif text.startswith('Hollow markers'):t.set_text('Hollow: omitted spacecraft');t.set_fontsize(6.3);t.set_position((.15,.065))
        elif text.startswith('Dots:'):t.set_text('Nominal errors and central 68%/95% bounded timing sensitivity.');t.set_fontsize(7)
        elif text.startswith('+A:'):t.set_text('+A: Aditya-L1 fitted; ◆: held out; !: condition ≥100.\nSensitivity ranges are not confidence limits.');t.set_fontsize(6.8)
        elif text.startswith('Six-spacecraft RMS'):t.set_fontsize(6.8);t.set_position((t.get_position()[0],.035))
        else:t.set_fontsize(min(t.get_fontsize(),6.7))
    for ax in fig.axes[:6]:
        ax.tick_params(labelsize=6)
        for t in ax.texts:t.set_fontsize(6.3)
    # Shorten repeated axis prose; physical data and scales stay unchanged.
    for t in fig.texts:
        if t.get_text().startswith('Seconds from each'):t.set_text('Seconds from own automatic proposal (native epochs unchanged)');t.set_fontsize(6.7)
    for ax in fig.axes[6:9]:ax.tick_params(labelsize=5.8)
    fig.axes[9].set_xlabel('Angle from full normal [deg]',fontsize=6.3)
    fig.axes[9].set_ylabel('Speed [km/s]',fontsize=6.3)
    fig.axes[9].tick_params(labelsize=6)
    for t in fig.axes[9].texts:t.set_fontsize(6)
    for ax in fig.axes[-2:]:
        ax.set_title(ax.get_title().replace('-spacecraft fits · ',' fits · '),fontsize=7.5,loc='left')
        ax.set_xlabel('Observed − predicted [s] (symlog)',fontsize=6.8)
    # Final spacing adjustments for the compact lower-left region.
    for t in fig.texts:
        text=t.get_text();tx,ty=t.get_position()
        if text in [SPACECRAFT[n].label for n in x['event'].spacecraft] and ty>.40:
            t.set_position((tx-.013,ty))
        if 'km/s\n' in text:t.set_position((tx,.108));t.set_fontsize(6.3)
        if text.startswith('Hollow:'):t.set_position((.15,.026))
        if text.startswith('5-fit color:'):t.set_visible(False)
        if text.startswith('Max Δθ:'):t.set_position((tx,.044));t.set_fontsize(6)
    for ax in fig.axes[6:9]:
        ax.set_xlabel('');ax.set_ylabel('');ax.set_zlabel('')
    fig.axes[9].set_xlabel('Angle [deg]',fontsize=6.3)
    fig.axes[9].set_ylabel('Speed [km/s]',fontsize=6.3)
    # The shared component legend stays clear of the first arrival annotation.
    fig.legends[0].set_bbox_to_anchor((.25,.845),transform=fig.transFigure)
    for ax,old in zip(fig.axes,signatures):
        for line,(a,b) in zip(ax.lines,old):
            np.testing.assert_array_equal(line.get_xdata(),a);np.testing.assert_array_equal(line.get_ydata(),b)
    out=x['event'].output_dir/'links_quantitative_summary'
    for ext in ('pdf','svg','png'):fig.savefig(out/f'links_quantitative_summary_horizontal.{ext}',dpi=600)
    fig.savefig(out/'links_quantitative_summary_horizontal_preview.png',dpi=150)
    plt.close(fig)
    write_json(out/'horizontal_layout_validation.json',dict(size_inches=[width,height],layout='nested GridSpec 45:55; left 64:36; lower left 70:30',all_plot_line_data_unchanged=True,scatter_configurations=22,heldout_predictions=36))


if __name__=='__main__':
    import sys
    if '--horizontal' in sys.argv:
        parser=argparse.ArgumentParser()
        parser.add_argument('--horizontal',action='store_true')
        parser.add_argument('--width',type=float,default=10.5)
        parser.add_argument('--height',type=float,default=6.2)
        options=parser.parse_args()
        export_horizontal(options.width,options.height)
    else:
        main()
