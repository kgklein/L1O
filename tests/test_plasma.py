"""Offline CDAWeb plasma fixtures; no observational validation claimed here."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import xarray as xr
from cdasws.datarepresentation import DataRepresentation

from l1obs.fetch.cdaweb import _cache_path, _resolve_vars, fetch_cdaweb_dataset
from l1obs.fetch.plasma import fetch_plasma_moments, EV_TO_K, PLASMA_MISSIONS
from l1obs.fetch.variable_map import PLASMA_PRODUCTS
from scripts.prepare_plasma import prepare_day, main, summarize
from l1obs.viz.plasma import gap_segments, plot_plasma_comparison


class PlasmaTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.cache = Path(self.temp.name)
        self.start = pd.Timestamp('2026-04-01T10:45:00Z')
        self.end = self.start + pd.Timedelta(minutes=15)
        self.client_type = self.enterContext(patch('l1obs.fetch.cdaweb.CdasWs')) if hasattr(self, 'enterContext') else None
        if self.client_type is None:  # Python 3.10
            patcher = patch('l1obs.fetch.cdaweb.CdasWs')
            self.client_type = patcher.start()
            self.addCleanup(patcher.stop)
        self.client = self.client_type.return_value
        patcher = patch('socket.create_connection', side_effect=AssertionError('network forbidden'))
        patcher.start()
        self.addCleanup(patcher.stop)

    def fixture(self, mission='WIND', n=4):
        spec = PLASMA_PRODUCTS[PLASMA_MISSIONS[mission]]
        times = pd.date_range(self.start, periods=n, freq=pd.Timedelta(seconds=spec.cadence_seconds)).tz_localize(None)
        def var(values, unit, bounds, vector=False):
            return xr.DataArray(np.asarray(values, dtype=np.float32), dims=(spec.time, 'component') if vector else (spec.time,),
                                attrs={'UNITS': unit, 'FILLVAL': np.float32(-1e31),
                                       'VALIDMIN': bounds[0], 'VALIDMAX': bounds[1], 'DEPEND_0': spec.time})
        d = {spec.density: var([5]*n, '#/cm3' if mission=='WIND' else '#/cc' if mission=='ACE' else '#/cm^3', (0, 1000)),
             spec.temperature: var([10 if mission=='WIND' else 100000]*n, 'eV' if mission=='WIND' else 'Kelvin', (0, 1e6)),
             spec.vector: var([[-400, 20, -10] if mission!='IMAP' else [400, 20, -10]]*n, 'km/sec', (-4000, 4000), True)}
        for flag in spec.quality:
            d[flag] = var([1 if flag=='VALID' else 0]*n, 'dimensionless', (0, 65534) if flag=='swp_flags' else (0, 1))
        for column, name in spec.optional:
            d[name] = var([[390, 1, 2]]*n if column=='velocity_rtn_sc' else [410]*n, 'km/s', (-4000, 4000), column=='velocity_rtn_sc')
        return xr.Dataset(d, coords={spec.time: times}, attrs={'Data_version': ['002.0059' if mission=='IMAP' else '11'],
                                                              'CDAWEB_PARENTS': [f'{PLASMA_MISSIONS[mission]}_test']})

    def fetch(self, mission='WIND', data=None, force=True):
        self.client.get_data.return_value = ({'http': {'status_code': 200}, 'cdas': {'error': [], 'warning': []}},
                                             self.fixture(mission) if data is None else data)
        return fetch_plasma_moments(mission, self.start, self.end, self.cache, force=force)

    def test_exact_mappings_and_xarray_request(self):
        expected = {'WIND': ('Epoch', 'P_DENS', 'P_VELS', 'P_TEMP'),
                    'ACE': ('Epoch', 'Np', 'V_GSE', 'Tpr'),
                    'IMAP': ('epoch', 'proton_sw_density', 'proton_sw_velocity_rtn_sun', 'proton_sw_temperature')}
        for mission, names in expected.items():
            with self.subTest(mission=mission):
                dataset = PLASMA_MISSIONS[mission]
                spec = PLASMA_PRODUCTS[dataset]
                self.assertEqual((spec.time, spec.density, spec.vector, spec.temperature), names)
                self.assertEqual(_resolve_vars(self.client, dataset), spec.variables())
                result = self.fetch(mission)
                requested = [v for k,v in spec.variables().items() if k!='time']
                self.client.get_data.assert_called_with(dataset, requested, self.start.to_pydatetime(),
                                                      self.end.to_pydatetime(), dataRepresentation=DataRepresentation.XARRAY)
                self.assertEqual(result.dataset_id, dataset)
                self.assertEqual(result.used_vars, spec.variables())
        self.client.get_variables.assert_not_called()

    def test_native_index_component_order_and_no_interpolation(self):
        for mission in ("WIND", "ACE", "IMAP"):
            with self.subTest(mission=mission):
                d = self.fixture(mission)
                spec = PLASMA_PRODUCTS[PLASMA_MISSIONS[mission]]
                d = d.isel({spec.time: [0,1,3]})
                result = self.fetch(mission, d)
                self.assertEqual(len(result.df), 3)
                expected = pd.DatetimeIndex(pd.to_datetime(d[spec.time].values, utc=True),name='time')
                pd.testing.assert_index_equal(result.df.index, expected)
                np.testing.assert_array_equal(result.df[result.df.attrs['velocity_components']].iloc[0],
                                               [400 if mission=='IMAP' else -400,20,-10])
                self.assertFalse(result.df.attrs['resampled'])
                self.assertEqual(result.df.attrs['time_shift_seconds'], 0)

    def test_timezone_requests_decoded_epoch_and_half_open_end(self):
        d = self.fixture()
        epoch = pd.DatetimeIndex(d.Epoch.values).tz_localize('UTC').tz_convert('America/Los_Angeles')
        d = d.assign_coords(Epoch=epoch.tolist())
        self.client.get_data.return_value = ({'http':{'status_code':200}},d)
        result = fetch_plasma_moments('wind', self.start.tz_convert('America/Los_Angeles'), self.start+pd.Timedelta(seconds=6),self.cache)
        self.assertEqual(result.df.index.tolist(), [self.start,self.start+pd.Timedelta(seconds=3)])
        self.assertEqual(self.client.get_data.call_args.args[2],self.start.to_pydatetime())
        for a,b in [(pd.NaT,self.end),(self.end,self.start),(self.start,self.start)]:
            with self.assertRaises(ValueError): fetch_plasma_moments('WIND',a,b,self.cache)

    def test_units_conversions_and_reject_unknown_units(self):
        d = self.fixture()
        d.P_DENS[:] = 5e6
        d.P_DENS.attrs.update(UNITS='m^-3',VALIDMAX=1e9)
        d.P_VELS[:] *= 1000
        d.P_VELS.attrs.update(UNITS='m/s',VALIDMIN=-1e7,VALIDMAX=1e7)
        r = self.fetch(data=d)
        self.assertEqual(r.df.np_cm3.iloc[0],5)
        self.assertAlmostEqual(r.df.tp_k.iloc[0],10*EV_TO_K)
        self.assertEqual(r.df.vx_gse.iloc[0],-400)
        self.assertEqual(r.df.attrs['units']['tp_k'],'K')
        for name in ['P_TEMP','P_DENS','P_VELS']:
            d = self.fixture(); d[name].attrs['UNITS']='unknown'
            with self.assertRaisesRegex(RuntimeError,'units'): self.fetch(data=d)
            del d[name].attrs['UNITS']
            with self.assertRaisesRegex(RuntimeError,'units'): self.fetch(data=d)

    def test_fill_bounds_infinities_and_incomplete_vector_norm(self):
        d = self.fixture()
        d.P_DENS[:] = [0,-1e31,1000,1001]
        d.P_TEMP[:] = [10,-1e31,-1,np.inf]
        d.P_VELS[1,1] = -1e31
        d.P_VELS[2,2] = np.inf
        d.P_VELS[3,0] = -4001
        r = self.fetch(data=d).df
        self.assertEqual(len(r),4)
        self.assertEqual(r.np_cm3.iloc[0],0)
        self.assertEqual(r.np_cm3.iloc[2],1000)
        self.assertTrue(r.np_cm3.iloc[[1,3]].isna().all())
        self.assertTrue(r.tp_k.iloc[1:].isna().all())
        self.assertTrue(r.v_mag.iloc[1:].isna().all())
        self.assertEqual(r.vx_gse.iloc[1],-400)

    def test_wind_valid_and_gap_mask_moments_retain_flags_and_rows(self):
        d = self.fixture(n=7)
        d.VALID[:] = [1,0,1,1,np.nan,2,1]
        d.GAP[:] = [0,0,1,np.nan,0,0,2]
        r = self.fetch(data=d).df
        self.assertEqual(len(r),7)
        self.assertTrue(r[['np_cm3','vx_gse','vy_gse','vz_gse','v_mag','tp_k']].iloc[1:].isna().all().all())
        self.assertEqual(r.source_valid.iloc[1],0)
        self.assertEqual(r.attrs['quality_rejected_records'],6)

    def test_ace_radial_temperature_and_independent_speed(self):
        d = self.fixture('ACE'); d.V_GSE[1,1] = -1e31
        r = self.fetch('ACE',d).df
        self.assertIn('radial (1,1)',r.attrs['temperature_definition'])
        self.assertIn('not isotropic',r.attrs['temperature_definition'])
        pd.testing.assert_series_equal(r.tp_k,r.tp_radial_k,check_names=False)
        self.assertIn('beginning',r.attrs['timestamp_convention'])
        self.assertTrue(np.isnan(r.v_mag.iloc[1]))
        self.assertEqual(r.v_speed_source.iloc[1],410)
        self.assertNotEqual(r.v_mag.iloc[0],410)

    def test_imap_bits_failure_caution_reserved_missing_and_fill(self):
        d = self.fixture('IMAP',n=10)
        d.swp_flags[:] = [0,4,8,16,32768,4|16,1,np.nan,65535,1.5]
        # Expand request for the ten native one-minute records.
        r = self.fetch('IMAP',d).df
        for i in [0,3,4,6]: self.assertFalse(np.isnan(r.np_cm3.iloc[i]))
        for i in [1,2,5,7,8,9]: self.assertTrue(np.isnan(r.np_cm3.iloc[i]))
        self.assertEqual(r.flag_preliminary_mag.iloc[3],1)
        self.assertEqual(r.flag_predictive_ephemeris.iloc[4],1)
        self.assertEqual(r.flag_reserved_bits.iloc[6],1)
        self.assertTrue(any('reserved' in w for w in r.attrs['warnings']))

    def test_imap_frame_safety_and_separate_spacecraft_vector(self):
        r = self.fetch('IMAP').df
        self.assertTrue(r[['vx_gse','vy_gse','vz_gse']].isna().all().all())
        self.assertEqual(r.attrs['coordinate_system'],'RTN')
        self.assertEqual(r.attrs['velocity_origin'],'Sun')
        np.testing.assert_array_equal(r[['vr_rtn_sun','vt_rtn_sun','vn_rtn_sun']].iloc[0],[400,20,-10])
        np.testing.assert_array_equal(r[['vr_rtn_sc','vt_rtn_sc','vn_rtn_sc']].iloc[0],[390,1,2])
        self.assertAlmostEqual(r.v_mag.iloc[0],np.linalg.norm([400,20,-10]))
        self.assertEqual(r.v_speed_sun_source.iloc[0],410)

    def test_status_response_service_failure_and_warning(self):
        for response in [None,{'data':None},(None,None),({'http':{'status_code':503}},None),
                         ({'http':{'status_code':200}},None),
                         ({'http':{'status_code':200},'cdas':{'error':['failed']}},self.fixture())]:
            with self.subTest(response=str(response)[:40]):
                self.client.get_data.return_value=response
                with self.assertRaises(RuntimeError): fetch_plasma_moments('WIND',self.start,self.end,self.cache,force=True)
        self.client.get_data.return_value=({'http':{'status_code':200},'cdas':{'warning':['source caution']}},self.fixture())
        r=fetch_plasma_moments('WIND',self.start,self.end,self.cache)
        self.assertIn('source caution',r.df.attrs['warnings'])

    def test_missing_required_and_optional_products(self):
        for mission in ("WIND", "ACE", "IMAP"):
            spec=PLASMA_PRODUCTS[PLASMA_MISSIONS[mission]]
            for name in [spec.time,spec.density,spec.vector,spec.temperature,*spec.quality]:
                with self.subTest(mission=mission,name=name), self.assertRaisesRegex(RuntimeError,'Missing required'):
                    self.fetch(mission,self.fixture(mission).drop_vars(name))
        r=self.fetch('ACE',self.fixture('ACE').drop_vars('Vp'))
        self.assertNotIn('v_speed_source',r.df)
        self.assertTrue(any('Optional' in w for w in r.df.attrs['warnings']))

    def test_malformed_dimensions_alignment_and_time(self):
        for vector in [True,False]:
            d=self.fixture()
            name='P_VELS' if vector else 'P_DENS'
            d[name]=xr.DataArray(np.ones((4,2)) if vector else np.ones(4),dims=('other_time','bad_component') if vector else ('other_time',))
            with self.assertRaisesRegex(RuntimeError,'align'): self.fetch(data=d)
        for times in [[0,1,2,3],[pd.NaT]*4,[self.start]*4,list(reversed(pd.date_range(self.start,periods=4,freq='3s')))]:
            with self.subTest(times=str(times)),self.assertRaisesRegex(RuntimeError,'time'):
                self.fetch(data=self.fixture().assign_coords(Epoch=times))
        with self.assertRaisesRegex(RuntimeError,'nonempty'): self.fetch(data=self.fixture().isel(Epoch=slice(0,0)))
        d=self.fixture(); d.P_DENS.attrs['DEPEND_0']='wrong'
        with self.assertRaisesRegex(RuntimeError,'DEPEND_0'): self.fetch(data=d)

    def test_component_label_contradictions_are_errors(self):
        d=self.fixture()
        d.P_VELS.attrs['LABL_PTR_1']='labels'
        d['labels']=xr.DataArray(['VYGSE_Protn_s/c','VXGSE_Protn_s/c','VZGSE_Protn_s/c'],dims=('component',))
        with self.assertRaisesRegex(RuntimeError,'component labels'): self.fetch(data=d)

    def test_cache_namespace_provenance_and_force(self):
        for mission in ("WIND", "ACE", "IMAP"):
            r=self.fetch(mission)
            self.client_type.reset_mock()
            cached=fetch_plasma_moments(mission,self.start,self.end,self.cache)
            self.client_type.assert_not_called()
            pd.testing.assert_frame_equal(r.df,cached.df)
            self.assertEqual(cached.df.attrs,r.df.attrs)
            self.assertEqual(cached.used_vars,r.used_vars)
            self.fetch(mission,force=True)
            self.client_type.assert_called_once()
            path=_cache_path(self.cache,r.dataset_id,self.start,self.end)
            self.assertIn('_plasma_v1',path.name)
            self.assertTrue(path.with_suffix('.json').is_file())

    def test_subsecond_requests_have_distinct_cache_keys(self):
        dataset = PLASMA_MISSIONS['WIND']
        first = _cache_path(self.cache, dataset, self.start, self.end)
        second = _cache_path(self.cache, dataset, self.start + pd.Timedelta(nanoseconds=1), self.end)
        self.assertNotEqual(first, second)

    def test_cache_sidecar_provenance_must_match_table(self):
        r = self.fetch()
        path = _cache_path(self.cache, r.dataset_id, self.start, self.end)
        meta = json.loads(path.with_suffix('.json').read_text())
        meta['attributes']['source_metadata']['Data_version'] = ['incorrect']
        path.with_suffix('.json').write_text(json.dumps(meta))
        self.client.reset_mock()
        self.fetch(force=False)
        self.client.get_data.assert_called_once()

    def test_all_invalid_records_are_preserved_without_manufactured_values(self):
        d = self.fixture()
        d.VALID[:] = 0
        df = self.fetch(data=d).df
        self.assertEqual(len(df), 4)
        self.assertTrue(df[['np_cm3', 'vx_gse', 'vy_gse', 'vz_gse', 'v_mag', 'tp_k']].isna().all().all())

    def test_incomplete_corrupt_and_legacy_cache_are_not_trusted(self):
        r=self.fetch(); path=_cache_path(self.cache,r.dataset_id,self.start,self.end)
        for corrupt in ['metadata_missing','digest_wrong','parquet_missing']:
            self.fetch(force=True)
            if corrupt=='metadata_missing': path.with_suffix('.json').unlink()
            elif corrupt=='parquet_missing': path.unlink()
            else:
                meta=json.loads(path.with_suffix('.json').read_text());meta['sha256']='wrong'
                path.with_suffix('.json').write_text(json.dumps(meta))
            self.client.reset_mock()
            self.fetch(force=False)
            self.client.get_data.assert_called_once()
        legacy=self.cache/'WI_PM_3DP_20260401T104500_20260401T110000.parquet'
        legacy.write_text('legacy')
        path.unlink(); path.with_suffix('.json').unlink();self.client.reset_mock()
        self.fetch(force=False);self.client.get_data.assert_called_once()
        self.assertEqual(legacy.read_text(),'legacy')

    def test_unsupported_missions_do_not_claim_support(self):
        for mission in ['SOHO','unknown']:
            with self.assertRaisesRegex(ValueError,'limited'): fetch_plasma_moments(mission,self.start,self.end,self.cache)

    def test_prepare_partial_availability_manifest_native_storage(self):
        wind=self.fetch()
        with patch('scripts.prepare_plasma.fetch_plasma_moments',side_effect=[wind,RuntimeError('HTTP 404')]):
            manifest,frames=prepare_day(self.start.date(),['WIND','ACE'],self.cache,self.cache/'prepared')
        self.assertEqual(manifest['spacecraft']['WIND']['status'],'available')
        self.assertEqual(manifest['spacecraft']['ACE']['status'],'unavailable')
        self.assertEqual(len(frames['WIND']),4)
        self.assertTrue((self.cache/'prepared'/'wind_plasma.json').exists())
        self.assertFalse((self.cache/'prepared'/'ace_plasma.parquet').exists())
        self.assertFalse((self.cache/'prepared'/'inputs.json').exists())
        summary=manifest['spacecraft']['WIND']['summary']
        self.assertEqual(summary['median_cadence_seconds'],3)
        self.assertEqual(summary['valid_fractions']['velocity'],1)

    def test_native_plot_gap_splitting_frames_and_output(self):
        wind=self.fetch().df; imap=self.fetch('IMAP').df
        wind=wind.iloc[[0,1,3]].copy()
        times=wind.index.tolist();times[-1]+=pd.Timedelta(minutes=10);wind.index=pd.DatetimeIndex(times,name='time')
        self.assertEqual([len(s) for s in gap_segments(wind,3)],[2,1])
        self.assertEqual(len(summarize(wind)['native_time_gaps_gt_5_nominal_cadences']),1)
        plot_plasma_comparison({'WIND':wind,'IMAP':imap},self.start,self.end,self.cache/'diagnostic',{'WIND':self.start.isoformat()})
        for suffix in ['.png','.pdf']: self.assertGreater((self.cache/('diagnostic'+suffix)).stat().st_size,1000)
        imap.attrs['velocity_origin']='wrong'
        with self.assertRaisesRegex(ValueError,'verified'): plot_plasma_comparison({'IMAP':imap},self.start,self.end,self.cache/'bad')

    def test_prepare_cli_reports_incomplete_status(self):
        with patch('scripts.prepare_plasma.prepare_day',return_value=({'spacecraft':{'ACE':{'status':'unavailable'}}},{})):
            self.assertEqual(main(['--no-plot','--outdir',str(self.cache)]),1)
