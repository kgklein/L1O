"""Focused checks for the standalone provisional bounded timing study."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from l1obs.analysis.shocks.geometry import position_at

spec = importlib.util.spec_from_file_location('study',Path(__file__).resolve().parents[1]/'scripts/shock_timing_subset_study.py')
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)
NAMES=('WIND','ACE','DSCOVR','ADITYA-L1','IMAP','SOLAR-1')
R=np.array([[0,0,0],[80000,0,0],[0,70000,0],[0,0,60000],[-70000,10000,10000],[20000,-50000,-30000]],float)+[1500000,0,0]
N=np.array([-.9,.3,.1]); N/=np.linalg.norm(N)
T0=pd.Timestamp('2026-04-01T00:00Z')
T=T0+pd.to_timedelta(200+(R-R.mean(0))@N/500.,unit='s')


def tracks():
    frames={n:pd.DataFrame([r,r],index=[T0-pd.Timedelta(seconds=500),T0+pd.Timedelta(seconds=800)],
                           columns=['x_km','y_km','z_km']) for n,r in zip(NAMES,R)}
    return {n:study.Track(f,T0,2000) for n,f in frames.items()}


class StudyTests(unittest.TestCase):
    def test_enumeration_and_heldout_count(self):
        configs=study.configurations()
        self.assertEqual([sum(len(ix)==k for _,ix in configs) for k in (4,5,6)],[15,6,1])
        self.assertEqual(sum(6-len(ix) for _,ix in configs),36)
        for _,ix in configs:
            omitted=set(range(6))-set(ix)
            self.assertFalse(set(ix)&omitted)
            self.assertEqual(len(omitted),6-len(ix))

    def test_exact_recovery_units_sign_rank_and_four_fit(self):
        f=study.solve(R,T,NAMES)
        self.assertAlmostEqual(f.speed_km_s,500.,places=7)
        np.testing.assert_allclose(f.normal_gse,N,atol=1e-10)
        np.testing.assert_allclose(f.slowness_s_km,N/500,atol=1e-12)
        self.assertEqual(study.geometry(R)['effective_rank'],4)
        f4=study.subset_fit(R,T,NAMES,(0,1,2,3))
        self.assertEqual(f4.dof,0)
        self.assertLess(f4.max_abs_residual_s,1e-8)
        self.assertAlmostEqual(f4.speed_km_s,500.,places=7)
        singular=R.copy();singular[:,2]=0
        self.assertEqual(study.geometry(singular)['geometry_rank'],2)
        with self.assertRaisesRegex(ValueError,'Rank-deficient'):
            study.solve(singular,T,NAMES)
        weak=R.copy();weak[:,2]*=1e-4
        self.assertGreater(study.geometry(weak)['geometry_condition'],1000)
        self.assertEqual(study.geometry(weak)['effective_rank'],4)

    def test_no_omitted_arrivals_in_fit_or_prediction(self):
        ix=(0,1,2,3)
        first=study.subset_fit(R,T,NAMES,ix)
        changed=T+pd.to_timedelta([0,0,0,0,5000,-5000],unit='s')
        second=study.subset_fit(R,changed,NAMES,ix)
        np.testing.assert_array_equal(first.slowness_s_km,second.slowness_s_km)
        self.assertEqual(first.offset_s,second.offset_s)
        tr=tracks()
        for omitted in (4,5):
            prediction=tr[NAMES[omitted]].predict(first,T0)
            self.assertAlmostEqual(prediction,(T[omitted]-T0).total_seconds(),delta=1e-6)
            self.assertEqual(prediction,tr[NAMES[omitted]].predict(second,T0))

    def test_bounded_reproducibility_and_no_scenario_double_count(self):
        half=np.array([4.3,3.7,3.3,13,.7,4.3])
        draws=study.bounded_draws(10000,20260401,half)
        np.testing.assert_array_equal(draws,study.bounded_draws(10000,20260401,half))
        self.assertTrue(np.all(abs(draws)<=half))
        np.testing.assert_allclose(draws.std(0),half/np.sqrt(3),rtol=.025)
        self.assertLess(abs(draws[:,3].mean()),.3)  # not shifted by a +5 s scenario
        self.assertGreater(draws[:,3].min(),-13)
        self.assertLess(draws[:,3].max(),13)
        self.assertGreater(draws[:,3].min(),-13.01)
        a,_=study.run_mc(R,T,NAMES,tracks(),T0,half,study.configurations(),3,17)
        b,_=study.run_mc(R,T,NAMES,tracks(),T0,half,study.configurations(),3,17)
        for k in a:
            np.testing.assert_array_equal(a[k],b[k])
        np.testing.assert_array_equal(a['jitter_s'],study.bounded_draws(3,17,half))

    def test_track_matches_existing_and_rejects_gaps_nan_extrapolation(self):
        f=pd.DataFrame([[0,0,0],[10,20,30],[20,40,60]],index=T0+pd.to_timedelta([0,10,30],unit='s'),
                       columns=['x_km','y_km','z_km'])
        tr=study.Track(f,T0,15)
        for t in (0,3.5,10,30):
            np.testing.assert_allclose(tr.at(t),position_at(f,T0+pd.Timedelta(seconds=t),15)[0])
        for t in (-1,20,31):
            with self.assertRaises(ValueError):tr.at(t)
        f.iloc[1,0]=np.nan;tr=study.Track(f,T0,15)
        with self.assertRaises(ValueError):tr.at(5)
        with self.assertRaises(ValueError):tr.at(10)

    def test_mc_singular_and_ephemeris_failures_are_recorded(self):
        bad=R.copy(); bad[:,2]=0
        tf={n:study.Track(pd.DataFrame([r,r],index=[T0-pd.Timedelta(seconds=500),T0+pd.Timedelta(seconds=800)],
                         columns=['x_km','y_km','z_km']),T0,2000) for n,r in zip(NAMES,bad)}
        mc,fail=study.run_mc(bad,T,NAMES,tf,T0,np.ones(6),[('singular',(0,1,2,3,4,5))],2,8)
        self.assertTrue(np.all(mc['status']=='failed'))
        self.assertTrue(np.all(mc['ranks'][:,:,0]==2))
        self.assertTrue(fail['failures'])
        # An unsupported observed-time bracket is accounted for, not filled.
        tf=tracks()
        tf['WIND']=study.Track(pd.DataFrame([R[0],R[0]],index=[T0,T0+pd.Timedelta(seconds=10)],
                              columns=['x_km','y_km','z_km']),T0,900)
        mc,fail=study.run_mc(R,T,NAMES,tf,T0,np.ones(6),[('unsupported',(0,1,2,3))],2,8)
        self.assertTrue(np.all(mc['status']=='failed'))
        self.assertTrue(any(x['phase']=='ephemeris' for x in fail['failures']))

    def test_feasibility_and_hull(self):
        feasibility=study.bound_consistency(R,T,np.ones(6))
        self.assertLess(feasibility['minimum_halfwidth_inflation_fixed_positions'],1e-6)
        d=study.extent_diagnostic(R[:4],R[:4].mean(0))
        self.assertTrue(d['in_crossing_epoch_convex_hull'])
        d=study.extent_diagnostic(R[:4],R[0]+[1e6,1e6,1e6])
        self.assertFalse(d['in_crossing_epoch_convex_hull'])


if __name__=='__main__':
    unittest.main()
