#!/usr/bin/env python3
"""Links proposal figure from saved results; no inversions or new sensitivity runs.

MPLCONFIGDIR=/tmp/l1o-mpl MPLBACKEND=Agg .venv/bin/python scripts/plot_links_shock_figure.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import pandas as pd

from l1obs.analysis.shocks.event import load_event
from l1obs.analysis.shocks.data import load_event_data
from l1obs.analysis.shocks.geometry import positions_at_arrivals
from l1obs.analysis.shocks.reporting import write_json, write_csv
from l1obs.config import SPACECRAFT, SPACECRAFT_COLORS

ROOT=Path(__file__).resolve().parents[1]
WIDTH,HEIGHT=7.4,5.0
PLANE_COLOURS=('#263c55','#548b91','#b58235')
PLANE_STYLES=('-', (0,(5,2)), (0,(5,2,1,2)))


def load_inputs():
    event=load_event(ROOT/'examples/events/20260401_shock.json')
    data=load_event_data(event)
    base=event.output_dir;obs=base/'timing_subset_study';control=base/'planar_control'
    full_payload=json.loads((obs/'full_six_solution.json').read_text());full=full_payload['nominal_unweighted']
    subsets=pd.read_csv(obs/'subset_solutions.csv')
    held_obs=pd.read_csv(obs/'heldout_predictions.csv')
    held_control=pd.read_csv(control/'heldout_predictions.csv')
    group=pd.read_csv(control/'group_variability.csv')
    mc=json.loads((obs/'monte_carlo_summary.json').read_text())
    generator=json.loads((control/'generating_model.json').read_text())
    np.testing.assert_allclose(generator['model']['normal_gse'],full['normal_gse'],atol=1e-14)
    if generator['model']['speed_km_s']!=full['speed_km_s']:raise ValueError('Different control generator')
    models=[dict(label='All six spacecraft',configuration='S6_01',normal=np.array(full['normal_gse']),
                 speed=full['speed_km_s'],angle=0.)]
    for omitted,label in [('ADITYA-L1','Without Aditya-L1'),('DSCOVR','Without DSCOVR')]:
        selected=subsets[subsets.n_fitted.eq(5)&subsets.excluded.map(lambda x:json.loads(x)==[omitted])]
        if len(selected)!=1:raise ValueError('Cannot uniquely select omission '+omitted)
        row=selected.iloc[0];n=row[['nx_gse','ny_gse','nz_gse']].to_numpy(float)
        angle=np.degrees(np.arctan2(np.linalg.norm(np.cross(n,models[0]['normal'])),np.dot(n,models[0]['normal'])))
        np.testing.assert_allclose(angle,row.angular_difference_deg,atol=1e-10)
        models.append(dict(label=label,configuration=row.configuration,normal=n,speed=row.speed_km_s,angle=row.angular_difference_deg))
    panel_b=held_control[held_control.n_fitted.eq(5)].set_index('heldout_spacecraft').loc[list(event.spacecraft)].reset_index()
    for row in panel_b.itertuples():
        r=held_obs[held_obs.configuration.eq(row.configuration)&held_obs.heldout_spacecraft.eq(row.heldout_spacecraft)]
        np.testing.assert_allclose(r.observed_minus_predicted_s.iloc[0],row.observed_error_s,atol=1e-12)
        if bool(abs(row.observed_error_s)>row.synthetic_abs_error_95_s)!=row.observed_abs_exceeds_synthetic_abs_95:
            raise ValueError('Absolute-error flag mismatch')
    if len(panel_b)!=6 or panel_b.observed_abs_exceeds_synthetic_abs_95.sum()!=5:raise ValueError('Unexpected held-out rows')
    panel_c=group[group.metric.eq('max_angle_deg')&group.n_fitted.isin([4,5])].sort_values('n_fitted')
    for row in panel_c.itertuples():
        np.testing.assert_allclose(row.observed_nominal,subsets[subsets.n_fitted.eq(row.n_fitted)].angular_difference_deg.max(),atol=1e-12)
    snapshot=pd.Timestamp(full_payload['coordinate_approximation']['common_reference_epoch'])
    positions,brackets=positions_at_arrivals(data.ephemerides,{n:snapshot for n in event.spacecraft},event.inputs['ephemeris_max_gap_s'])
    for info in brackets.values():
        if info['frame']!='GSE' or info['units']!='km':raise ValueError('Snapshot metadata mismatch')
    for m in models:np.testing.assert_allclose(np.linalg.norm(m['normal']),1.,atol=1e-13)
    return dict(event=event,data=data,models=models,positions=positions,snapshot=snapshot,brackets=brackets,
                panel_b=panel_b,panel_c=panel_c,subsets=subsets,
                timing_radius=mc['subsets']['S6_01']['angular_radius_from_nominal_95_deg'],
                source_paths=[obs/'TIMING_SUBSET_REPORT.md',control/'PLANAR_CONTROL_REPORT.md',
                              obs/'full_six_solution.json',obs/'subset_solutions.csv',obs/'heldout_predictions.csv',
                              obs/'monte_carlo_summary.json',control/'subset_solutions.csv',control/'heldout_predictions.csv',
                              control/'group_variability.csv',control/'monte_carlo_summary.json',control/'generating_model.json'])


def colour(value,gray=False):
    rgb=np.array(mpl.colors.to_rgb(value))
    if gray:rgb[:]=np.dot(rgb,[.299,.587,.114])
    return tuple(rgb)


def plane_points(n,radius=3.7):
    # Pure rendering geometry: no front phase or intercept is used.
    helper=np.eye(3)[np.argmin(abs(n))]
    u=np.cross(n,helper);u/=np.linalg.norm(u);v=np.cross(n,u)
    theta=np.linspace(0,2*np.pi,129)
    perimeter=radius*(np.cos(theta)[:,None]*u+np.sin(theta)[:,None]*v)
    np.testing.assert_allclose(perimeter@n,0.,atol=1e-13)
    np.testing.assert_allclose(np.cross(u,v),n,atol=1e-13)
    return perimeter,u,v


def label_spacecraft(fig,ax,names,xyz,gray):
    """Greedy display-coordinate label placement with leader lines.

    Candidate offsets affect text only; spacecraft positions are never moved.
    """
    fig.canvas.draw();renderer=fig.canvas.get_renderer();placed=[]
    projected={n:proj3d.proj_transform(*r,ax.get_proj())[:2] for n,r in zip(names,xyz)}
    pixels=np.array([ax.transData.transform(projected[n]) for n in names])
    candidates=[(8,7),(8,-8),(-8,7),(-8,-8),(12,18),(-12,18),(12,-18),(-12,-18),
                (10,28),(-10,28),(10,-28),(-10,-28),(24,4),(-24,4)]
    order=sorted(names,key=lambda n:np.min(np.linalg.norm(pixels-pixels[list(names).index(n)],axis=1)+np.eye(len(names))[list(names).index(n)]*1e9))
    for name in order:
        options=[]
        for dx,dy in candidates:
            text=ax.annotate(SPACECRAFT[name].label,projected[name],xycoords='data',xytext=(dx,dy),
                             textcoords='offset points',ha='left' if dx>0 else 'right',va='bottom' if dy>0 else 'top',
                             fontsize=8,color=colour(SPACECRAFT_COLORS[name],gray),zorder=30,
                             bbox=dict(facecolor='white',edgecolor='none',alpha=.88,pad=.3),
                             arrowprops=dict(arrowstyle='-',color='.55',lw=.45,shrinkA=2,shrinkB=3))
            box=text.get_window_extent(renderer).expanded(1.05,1.12)
            overlap=sum(box.overlaps(b) for b in placed)
            collisions=sum(box.contains(*p) for p in pixels)
            safe=fig.bbox.contains(box.x0,box.y0) and fig.bbox.contains(box.x1,box.y1)
            score=1000*overlap+300*collisions+10000*(not safe)+np.hypot(dx,dy)
            options.append((score,(dx,dy),box));text.remove()
        _,(dx,dy),_=min(options,key=lambda x:x[0])
        text=ax.annotate(SPACECRAFT[name].label,projected[name],xycoords='data',xytext=(dx,dy),textcoords='offset points',
                         ha='left' if dx>0 else 'right',va='bottom' if dy>0 else 'top',fontsize=8,
                         color=colour(SPACECRAFT_COLORS[name],gray),zorder=30,
                         bbox=dict(facecolor='white',edgecolor='none',alpha=.9,pad=.3),
                         arrowprops=dict(arrowstyle='-',color='.55',lw=.45,shrinkA=2,shrinkB=3))
        placed.append(text.get_window_extent(renderer).expanded(1.05,1.12))
    return placed


def main_figure(inputs,arrows_only=False,gray=False):
    models=inputs['models'];names=inputs['event'].spacecraft
    fig=plt.figure(figsize=(WIDTH,HEIGHT),facecolor='white')
    fig.text(.035,.956,'Spacecraft selection changes the reconstruction',fontsize=12,weight='semibold')
    fig.text(.035,.916,'April 1, 2026  ·  provisional shock timing at L1',fontsize=9,color='.35')
    fig.text(.035,.855,'A  Competing planar reconstructions',fontsize=9.5,weight='bold')
    fig.text(.035,.820,'Shared pivot: orientation comparison only',fontsize=8,color='.3')
    fig.text(.035,.790,f"Common GSE snapshot: {inputs['snapshot'].strftime('%H:%M:%S.%f')[:-5]} UTC",fontsize=7.8,color='.4')
    ax=fig.add_axes([-.025,.285,.64,.54],projection='3d',computed_zorder=False)
    ax.set_proj_type('ortho');ax.view_init(elev=25,azim=-88)
    centered=(inputs['positions']-inputs['positions'].mean(0))/1e5
    for j in (2,1,0):
        m=models[j];n=m['normal'];c=colour(PLANE_COLOURS[j],gray)
        rim,u,v=plane_points(n)
        if not arrows_only or j==0:
            alpha=(.16,.07,.11)[j]
            ax.add_collection3d(Poly3DCollection([rim],facecolors=[c],edgecolors='none',alpha=alpha,zorder=1+j*.1))
            ax.plot(*rim.T,color=c,lw=(1.25,1.,1.)[j],ls=PLANE_STYLES[j],zorder=3)
            # Thin rendering guides differentiate the reference plane in grayscale.
            if j==0:
                for fraction in (-.5,0,.5):
                    length=3.7*np.sqrt(1-fraction*fraction)
                    line=np.array([3.7*fraction*u-length*v,3.7*fraction*u+length*v])
                    ax.plot(*line.T,color=c,lw=.35,alpha=.45,zorder=2)
        length=3.2 if j!=1 else 3.45
        ax.quiver(0,0,0,*n,length=length,normalize=True,color=c,linewidth=1.9 if j==0 else 1.2,
                  linestyles=PLANE_STYLES[j],arrow_length_ratio=.12,zorder=7)
    ax.scatter(0,0,0,color='.45',s=9,marker='+',lw=.7,zorder=8)
    for name,r in zip(names,centered):
        ax.scatter(*r,color=colour(SPACECRAFT_COLORS[name],gray),s=26,edgecolor='white',lw=.45,depthshade=False,zorder=12)
    limit=max(3.2,float(np.max(abs(centered)))+.3)
    ticks=[-3,0,3]
    for setter in (ax.set_xlim,ax.set_ylim,ax.set_zlim):setter(-limit,limit)
    ax.set_box_aspect((1,1,1),zoom=1.1)
    for axis in (ax.xaxis,ax.yaxis,ax.zaxis):
        axis.set_ticks(ticks);axis.set_pane_color((1,1,1,0));axis._axinfo['grid']['color']=(.85,.85,.85,.5)
        axis._axinfo['grid']['linewidth']=.4;axis.line.set_color('.7')
    ax.tick_params(labelsize=7,pad=0,length=2)
    ax.set_xlabel('Δx GSE',fontsize=8,labelpad=-5);ax.set_ylabel('Δy GSE',fontsize=8,labelpad=-5);ax.set_zlabel('Δz GSE',fontsize=8,labelpad=-6)
    fig.text(.045,.223,'Centroid-relative positions [10⁵ km] · equal axis scales',fontsize=7.3,color='.4')
    boxes=label_spacecraft(fig,ax,names,centered,gray)
    # Compact reconstruction key doubles as a direct numerical comparison.
    for j,m in enumerate(models):
        y=.176-j*.038;c=colour(PLANE_COLOURS[j],gray)
        fig.add_artist(Line2D([.042,.090],[y+.003,y+.003],transform=fig.transFigure,color=c,lw=1.9 if j==0 else 1.3,ls=PLANE_STYLES[j]))
        angle='reference' if j==0 else f"Δθ = {m['angle']:.1f}°"
        fig.text(.103,y,f"{m['label']}  ·  {m['speed']:.1f} km/s  ·  {angle}",fontsize=7.7,weight='semibold' if j==0 else 'normal')
    fig.text(.042,.052,f"Six-spacecraft formal timing sensitivity: {inputs['timing_radius']:.1f}° (95% angular radius)",fontsize=7.5,color='.35')
    fig.text(.625,.855,'B  Held-out arrival predictions',fontsize=9.5,weight='bold')
    b=fig.add_axes([.718,.54,.257,.25]);table=inputs['panel_b']
    for i,row in enumerate(table.itertuples()):
        c=colour(SPACECRAFT_COLORS[row.heldout_spacecraft],gray)
        b.plot([row.synthetic_error_s_95_low,row.synthetic_error_s_95_high],[i,i],color=c,lw=5,alpha=.25,solid_capstyle='butt')
        b.scatter(row.observed_error_s,i,color=c,s=20,zorder=4)
        if row.observed_abs_exceeds_synthetic_abs_95:b.scatter(row.observed_error_s,i,s=58,facecolors='none',edgecolors=c,lw=.8,zorder=5)
        if row.heldout_spacecraft=='DSCOVR':b.annotate(f'{row.observed_error_s:+.1f} s',(row.observed_error_s,i),xytext=(-3,9),textcoords='offset points',ha='center',fontsize=7.5,color=c)
    b.set_yticks(range(6),[SPACECRAFT[n].label for n in table.heldout_spacecraft],fontsize=8)
    b.set_ylim(5.65,-.65);b.set_xlim(-40,145);b.set_xticks([-30,0,60,120]);b.axvline(0,color='.65',lw=.7,zorder=0)
    b.set_xlabel('Observed − predicted arrival [s]',fontsize=8,labelpad=4)
    b.tick_params(axis='x',labelsize=7.5,length=2);b.tick_params(axis='y',length=0,pad=5)
    for spine in ('top','right','left'):b.spines[spine].set_visible(False)
    b.spines['bottom'].set_color('.7')
    fig.text(.625,.429,'Band: planar control, central 95%',fontsize=7.6,color='.35')
    fig.text(.625,.399,'Ring: beyond control |error|₉₅',fontsize=7.6,color='.35')
    fig.text(.625,.355,'C  Sensitivity to geometry',fontsize=9.5,weight='bold')
    cax=fig.add_axes([.718,.18,.257,.14]);table_c=inputs['panel_c']
    for i,row in enumerate(table_c.itertuples()):
        y=1-i
        cax.plot([row.synthetic_95_low,row.synthetic_95_high],[y,y],color='.8',lw=8,solid_capstyle='butt')
        cax.scatter(row.observed_nominal,y,color='.1',marker='D',s=25,zorder=4)
        cax.annotate(f'{row.observed_nominal:.1f}°',(row.observed_nominal,y),xytext=(0,8),textcoords='offset points',ha='center',fontsize=8)
    cax.set_yticks([1,0],['4 spacecraft','5 spacecraft'],fontsize=8)
    cax.set_ylim(-.6,1.8);cax.set_xlim(0,90);cax.set_xticks([0,30,60,90]);cax.set_xlabel('Maximum angular departure [deg]',fontsize=8,labelpad=4)
    cax.tick_params(axis='x',labelsize=7.5,length=2);cax.tick_params(axis='y',length=0,pad=5)
    for spine in ('top','right','left'):cax.spines[spine].set_visible(False)
    cax.spines['bottom'].set_color('.7')
    fig.text(.625,.076,'Gray: planar control 95%  ◆ observed',fontsize=7.5,color='.35')
    fig.text(.035,.018,'Conditional reconstructions and sensitivity ranges; discrepancies do not uniquely establish nonplanarity.',fontsize=7.4,color='.35')
    return fig,boxes


def supplementary(inputs):
    # Read already-fitted unit normals; no inversion or new uncertainty model.
    fig=plt.figure(figsize=(6.2,4.2),facecolor='white')
    ax=fig.add_axes([.0,.04,.64,.85],projection='3d');ax.set_proj_type('ortho');ax.view_init(elev=20,azim=-110)
    t=np.linspace(0,2*np.pi,120)
    for xyz in ((np.cos(t),np.sin(t),np.zeros_like(t)),(np.cos(t),np.zeros_like(t),np.sin(t)),(np.zeros_like(t),np.cos(t),np.sin(t))):
        ax.plot(*xyz,color='.87',lw=.5)
    for k,marker,co in ((4,'^','#777777'),(5,'s','#b58235'),(6,'*','#263c55')):
        table=inputs['subsets'][inputs['subsets'].n_fitted.eq(k)]
        n=table[['nx_gse','ny_gse','nz_gse']].to_numpy()
        ax.scatter(*n.T,color=co,marker=marker,s=65 if k==6 else 24,depthshade=False,label=f'{k} spacecraft')
    for j,m in enumerate(inputs['models']):
        ax.quiver(0,0,0,*m['normal'],color=PLANE_COLOURS[j],linewidth=1.2,arrow_length_ratio=.1)
    for setter in (ax.set_xlim,ax.set_ylim,ax.set_zlim):setter(-1,1)
    ax.set_box_aspect((1,1,1));ax.set_xlabel('nₓ GSE',fontsize=8);ax.set_ylabel('nᵧ GSE',fontsize=8);ax.set_zlabel(r'$n_z$ GSE',fontsize=8)
    ax.set_xticks([-1,0,1]);ax.set_yticks([-1,0,1]);ax.set_zticks([-1,0,1]);ax.tick_params(labelsize=7)
    ax.grid(False)
    for axis in (ax.xaxis,ax.yaxis,ax.zaxis):
        axis.set_pane_color((1,1,1,0));axis.line.set_color('.7')
    fig.legend(*ax.get_legend_handles_labels(),loc='upper left',bbox_to_anchor=(.015,.92),
               ncol=3,fontsize=8,frameon=False)
    right=fig.add_axes([.68,.18,.29,.62])
    for k,marker,co in ((4,'^','#777777'),(5,'s','#b58235'),(6,'*','#263c55')):
        table=inputs['subsets'][inputs['subsets'].n_fitted.eq(k)]
        right.scatter(table.angular_difference_deg,np.arange(len(table)),s=20,color=co,marker=marker,label=f'{k}')
    right.set(xlabel='Angle from full normal [deg]',ylabel='Subset index within group',xlim=(-2,72));right.tick_params(labelsize=7)
    right.set_xlabel('Angle from full normal [deg]',fontsize=8);right.set_ylabel('Index within group',fontsize=8)
    for spine in ('top','right'):right.spines[spine].set_visible(False)
    fig.suptitle('All 22 provisional propagation normals',fontsize=11,weight='semibold')
    return fig


def export(fig,out,stem,formats=('pdf','svg','png'),dpi=600):
    for ext in formats:fig.savefig(out/f'{stem}.{ext}',dpi=dpi,facecolor='white')
    # Preserve exact proposal dimensions; no tight-bbox resizing.
    np.testing.assert_allclose(fig.get_size_inches(),[WIDTH,HEIGHT] if stem.startswith('links_shock') else [6.2,4.2])


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--outdir',type=Path);args=ap.parse_args(argv)
    inputs=load_inputs();out=(args.outdir or inputs['event'].output_dir/'links_proposal_visualization').resolve()
    forbidden=[inputs['event'].output_dir/p for p in ('timing_subset_study','planar_control','manual_validation')]
    if any(out==p.resolve() or p.resolve() in out.parents for p in forbidden):raise ValueError('Cannot overwrite analysis products')
    paths=set(inputs['source_paths']);paths.update([inputs['event'].path,Path(inputs['event'].inputs['manifest']),ROOT/'l1obs/config.py'])
    paths.update(Path(v['path']) for p in inputs['data'].provenance['spacecraft'].values() for v in p['files'].values())
    # Protect all previous analysis products, not just the values shown here.
    for directory in forbidden:paths.update(p for p in directory.rglob('*') if p.is_file())
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}
    out.mkdir(parents=True,exist_ok=True)
    mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.linewidth':.6,'pdf.fonttype':42,
                         'ps.fonttype':42,'svg.fonttype':'none','savefig.dpi':600,'axes.unicode_minus':True})
    label_validation=[]
    for simple,stem in ((False,'links_shock_planes'),(True,'links_shock_normals')):
        fig,boxes=main_figure(inputs,arrows_only=simple)
        fig.canvas.draw();renderer=fig.canvas.get_renderer()
        texts=list(fig.texts)+[label for axis in fig.axes for label in (axis.xaxis.label,axis.yaxis.label) if label.get_text()]+[fig.axes[0].zaxis.label]
        tb=[t.get_window_extent(renderer) for t in texts]
        intersections=[(texts[i].get_text(),texts[j].get_text()) for i,a in enumerate(tb) for j,b in enumerate(tb) if j>i and a.overlaps(b)]
        clipped=[t.get_text() for t,b in zip(texts,tb) if not fig.bbox.contains(b.x0,b.y0) or not fig.bbox.contains(b.x1,b.y1)]
        if intersections or clipped:raise ValueError(f'Print-layout conflict: {intersections}; clipped: {clipped}')
        label_validation.append(dict(version=stem,spacecraft_label_overlaps=sum(a.overlaps(b) for i,a in enumerate(boxes) for b in boxes[i+1:]),
                                     title_axis_note_overlaps=intersections,clipped_titles_axes_notes=clipped))
        export(fig,out,stem);fig.savefig(out/f'{stem}_preview.png',dpi=150);plt.close(fig)
    fig,_=main_figure(inputs,gray=True);export(fig,out,'links_shock_grayscale',formats=('png',),dpi=300);plt.close(fig)
    fig=supplementary(inputs);export(fig,out,'all_22_normal_directions');plt.close(fig)
    snapshot=pd.DataFrame(inputs['positions'],columns=['x_gse_km','y_gse_km','z_gse_km']);snapshot.insert(0,'spacecraft',inputs['event'].spacecraft)
    snapshot['snapshot_utc']=inputs['snapshot'].isoformat();write_csv(out/'snapshot_positions.csv',snapshot)
    caption=f'''# Links SFF proposal figure

**Competing shock reconstructions and held-out predictions, April 1, 2026.** (A) Provisional timing solutions use all six spacecraft ({inputs['models'][0]['speed']:.1f} km/s), five without Aditya-L1 ({inputs['models'][1]['angle']:.1f}° from the reference), or five without DSCOVR ({inputs['models'][2]['angle']:.1f}°). Planes share an **artificial centroid pivot for orientation comparison**, not three physical fronts at one UTC epoch. Positions are a common GSE snapshot at {inputs['snapshot'].strftime('%H:%M:%S.%f')[:-5]} UTC; projection is orthographic with equal spatial scales. (B) Five-spacecraft held-out errors are compared with the fitted-model planar control's central 95% signed timing-error ranges. Rings identify observations exceeding corresponding 95th-percentile absolute-error thresholds (five of six). (C) Maximum angular departures across four- and five-spacecraft subsets are compared with control central 95% ranges. Four-member spread is compatible with the broad control; five-member spread exceeds it. Formal timing precision does not guarantee held-out predictive accuracy. These dependent, conditional sensitivity ranges are not calibrated confidence limits and do not uniquely establish nonplanarity or clock errors. Plane patches and arrow lengths are illustrative.

Primary: `links_shock_planes.pdf/.svg/.png` (7.4 × 5.0 in; PNG 600 dpi).
Alternative: `links_shock_normals.pdf/.svg/.png` uses only the reference plane and the same three arrows.
Grayscale proof: `links_shock_grayscale.png`; supplementary: `all_22_normal_directions.pdf/.svg/.png`.

```bash
MPLCONFIGDIR=/tmp/l1o-mpl MPLBACKEND=Agg .venv/bin/python scripts/plot_links_shock_figure.py
```

Values come from observational `timing_subset_study/` tables; synthetic intervals and thresholds come from `planar_control/`. No fitting, Monte Carlo, timing-systematics check or physical-front phase evaluation is performed. The common-epoch position interpolation uses the existing bounded ephemeris interface. Native source files, event, and prior analysis outputs are unchanged. No commit or push is made.
'''
    (out/'CAPTION.md').write_text(caption)
    (out/'REPRODUCE.md').write_text('```bash\nMPLCONFIGDIR=/tmp/l1o-mpl MPLBACKEND=Agg .venv/bin/python scripts/plot_links_shock_figure.py\n```\n')
    for p,digest in hashes.items():
        if hashlib.sha256(Path(p).read_bytes()).hexdigest()!=digest:raise RuntimeError('Input/analysis output changed: '+p)
    write_json(out/'figure_validation.json',dict(inputs_unchanged=True,no_inversions_called=True,no_sensitivity_runs=True,
               input_sha256=hashes,plotting_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               snapshot_utc=inputs['snapshot'],snapshot_interpolation=inputs['brackets'],pivot_gse_km=inputs['positions'].mean(0),
               models=inputs['models'],panel_b=inputs['panel_b'].to_dict('records'),panel_c=inputs['panel_c'].to_dict('records'),
               plane_equation='n dot (r - common snapshot centroid) = 0; orientation comparison only',
               camera=dict(projection='orthographic',elevation_deg=25,azimuth_deg=-88,physical_axis_scaling='equal'),
               plane_boundary_styles=['solid','dashed','dash-dot'],proposal_size_inches=[WIDTH,HEIGHT],png_dpi=600,
               label_validation=label_validation))
    print('Proposal figure exported:',out)
    print(label_validation)


if __name__=='__main__':main()
