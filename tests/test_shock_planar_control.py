"""Focused checks of the standalone moving-trajectory planar control."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

SCRIPTS=Path(__file__).resolve().parents[1]/'scripts'
spec=importlib.util.spec_from_file_location('control',SCRIPTS/'shock_planar_control.py')
control=importlib.util.module_from_spec(spec)
with patch.object(sys,'path',[str(SCRIPTS),*sys.path]):spec.loader.exec_module(control)
s=control.study
R=np.array([[0,0,0],[80000,0,0],[0,70000,0],[0,0,60000],[-70000,10000,10000],[20000,-50000,-30000]],float)+[1500000,0,0]
N=np.array([-.9,.3,.1]);N/=np.linalg.norm(N)
NAMES=('WIND','ACE','DSCOVR','ADITYA-L1','IMAP','SOLAR-1')
T0=pd.Timestamp('2026-04-01T00:00Z')


def fixture(singular=False):
    r=R.copy()
    if singular:r[:,2]=0
    model=SimpleNamespace(reference_time=T0,offset_s=200.,reference_position_km=r.mean(0),
                          slowness_s_km=N/500,speed_km_s=500.,normal_gse=N)
    tracks={}
    for i,(name,position) in enumerate(zip(NAMES,r)):
        v=np.array([.01*i,.02*(i+1),-.01*i]) if not singular else np.zeros(3)
        frame=pd.DataFrame([position-500*v,position+1500*v],index=T0+pd.to_timedelta([-500,1500],unit='s'),
                           columns=['x_km','y_km','z_km'])
        tracks[name]=s.Track(frame,T0,3000)
    return model,tracks


class PlanarControlTests(unittest.TestCase):
    def test_moving_intersections_exact_recovery_all_subsets(self):
        model,tracks=fixture()
        times,r,roots,resid=control.generate_arrivals(model,NAMES,tracks,T0)
        self.assertLess(max(abs(resid)),1e-8)
        self.assertGreater(max(abs(roots-(200+(R-R.mean(0))@N/500))),.001)
        rows,held=control.noiseless_control(model,NAMES,times,r,tracks,T0,s.configurations())
        self.assertEqual(rows.n_fitted.value_counts().to_dict(),{4:15,5:6,6:1})
        self.assertEqual(len(held),36)
        self.assertTrue(rows.status.eq('ok').all());self.assertTrue(held.status.eq('ok').all())
        self.assertLess(rows.speed_error_km_s.abs().max(),1e-6)
        self.assertLess(rows.normal_vector_error.max(),1e-8)
        self.assertLess(held.noiseless_error_s.abs().max(),2e-6)
        self.assertTrue(rows.geometry_rank.eq(3).all());self.assertTrue(rows.effective_rank.eq(4).all())
        for row in held.itertuples():self.assertNotIn(row.heldout_spacecraft,row.included)

    def test_same_seed_draws_and_reproducible_control(self):
        model,tracks=fixture();times,r,_,_=control.generate_arrivals(model,NAMES,tracks,T0)
        configs=s.configurations()
        a,fail=s.run_mc(r,times,NAMES,tracks,T0,s.HALFWIDTHS,configs,4,s.SEED)
        b,_=s.run_mc(r,times,NAMES,tracks,T0,s.HALFWIDTHS,configs,4,s.SEED)
        np.testing.assert_array_equal(a['jitter_s'],s.bounded_draws(4,s.SEED,s.HALFWIDTHS))
        for key in a:np.testing.assert_array_equal(a[key],b[key])
        self.assertFalse(fail['failures'])
        self.assertTrue(np.all(abs(a['jitter_s'])<=s.HALFWIDTHS))
        # Verify perturbed positions are new trajectory samples, not fixed r.
        self.assertGreater(np.max(abs(a['positions_km']-r[None,:,:])),0.)

    def test_exceedance_counts_finite_denominators_and_paired_angles(self):
        self.assertEqual(control.exceedance(-3.,np.array([-4.,-3.,0.,2.,np.nan])),dict(count=2,valid=4,fraction=.5))
        self.assertEqual(control.exceedance(10.,np.array([1.,2.])),dict(count=0,valid=2,fraction=0.))
        self.assertIsNone(control.exceedance(1.,[np.nan])['fraction'])
        a=np.array([[1.,0,0],[0.,1,0]]);b=np.array([[0.,1,0],[0.,1,0]])
        np.testing.assert_allclose(control.angles(a,b),[90.,0.])

    def test_prediction_does_not_use_omitted_time(self):
        model,tracks=fixture();times,r,_,_=control.generate_arrivals(model,NAMES,tracks,T0)
        ix=(0,1,2,3);f=s.subset_fit(r,times,NAMES,ix)
        changed=times+pd.to_timedelta([0,0,0,0,1000,-1000],unit='s')
        rr=r.copy();rr[4:]+=1e7
        other=s.subset_fit(rr,changed,NAMES,ix)
        for i in (4,5):self.assertEqual(tracks[NAMES[i]].predict(f,T0),tracks[NAMES[i]].predict(other,T0))

    def test_singular_subsets_remain_in_tables(self):
        model,tracks=fixture(singular=True);times,r,_,_=control.generate_arrivals(model,NAMES,tracks,T0)
        rows,held=control.noiseless_control(model,NAMES,times,r,tracks,T0,s.configurations())
        self.assertEqual(len(rows),22);self.assertEqual(len(held),36)
        self.assertTrue(rows.status.eq('failed').all());self.assertTrue(held.status.eq('failed').all())
        self.assertTrue(rows.geometry_rank.eq(2).all())

    def test_compare_pairs_and_fractions_are_per_realization(self):
        model,tracks=fixture();times,r,_,_=control.generate_arrivals(model,NAMES,tracks,T0)
        configs=s.configurations();sub,held=control.noiseless_control(model,NAMES,times,r,tracks,T0,configs)
        mc,_=s.run_mc(r,times,NAMES,tracks,T0,s.HALFWIDTHS,configs,4,s.SEED)
        osub=sub.assign(angular_difference_deg=0.)
        oh=held.assign(observed_minus_predicted_s=held.noiseless_error_s,predicted_time=held.synthetic_noiseless_predicted_time,observed_time=held.synthetic_true_time)
        st,ht,groups,_,paired=control.compare(model,NAMES,configs,times,times,T0,mc,mc,sub,held,osub,oh,5.)
        np.testing.assert_allclose(st.paired_observed_minus_synthetic_speed_km_s_median,0.)
        np.testing.assert_allclose(ht.paired_observed_minus_synthetic_error_s_median,0.)
        self.assertEqual(len(ht),36)
        self.assertTrue(st.loc[st.n_fitted.eq(4),'rms_conditional_exceedance_fraction'].isna().all())
        errors=paired['synthetic_heldout_error_s'][:,0,[4,5]]
        expected=np.mean(np.any(abs(errors)>5.,axis=1))
        self.assertEqual(st.iloc[0].synthetic_fraction_any_heldout_abs_error_gt_threshold,expected)
        row=ht.iloc[0];i=NAMES.index(row.heldout_spacecraft)
        # Definition includes independent omitted-measurement perturbation.
        expected=(times[i]-T0).value/1e9+mc['jitter_s'][:,i]-mc['predicted_heldout_offsets_s'][:,0,i]
        np.testing.assert_allclose(paired['synthetic_heldout_error_s'][:,0,i],expected,atol=1e-9)


if __name__=='__main__':unittest.main()
