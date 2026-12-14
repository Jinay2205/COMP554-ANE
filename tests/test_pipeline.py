"""Unit fixtures are synthetic and temporary; they are never experimental data."""
import copy
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import analysis
import run_experiments


class StatisticsTests(unittest.TestCase):
    def test_percentiles_and_empty(self):
        self.assertIsNone(analysis.percentile([], .95))
        self.assertEqual(analysis.percentile([1, 3], .5), 2)
        self.assertAlmostEqual(analysis.percentile([1, 2, 3, 4], .95), 3.85)

    def test_bootstrap_uses_process_pairs(self):
        report=analysis.paired_speedup_ci({0:4,1:8,2:12},{0:2,1:4,2:6})
        self.assertEqual(report['ratio'],2)
        self.assertEqual(report['low'],2)
        self.assertEqual(report['high'],2)
        self.assertEqual(report['processes'],3)
        self.assertIsNone(analysis.paired_speedup_ci({0:4},{0:2})['low'])
        self.assertEqual(analysis.paired_speedup_ci({0:1},{1:2})['processes'],0)

    def test_nnls_recovers_nonnegative_predictor(self):
        xs=[[1,0,1],[2,0,1],[0,1,1],[0,2,1],[3,4,1],[5,2,1]]
        ys=[.2*x[0]+.5*x[1]+.1 for x in xs]
        beta=analysis.nnls_fit(xs,ys,iterations=4000)
        for row,y in zip(xs,ys):
            self.assertAlmostEqual(sum(a*b for a,b in zip(row,beta)),y,places=5)
        self.assertTrue(all(x>=0 for x in beta))
        with self.assertRaises(ValueError):analysis.nnls_fit([[1]],[0])


class DesignTests(unittest.TestCase):
    def test_heldout_shapes_do_not_leak(self):
        configs,runs=run_experiments.design('full')
        self.assertEqual(runs,5)
        self.assertEqual(len(configs),88)
        main=[c for c in configs if c['experiment']=='main']
        train={analysis.shape_key(c) for c in main if c['split']=='train'}
        test={analysis.shape_key(c) for c in main if c['split']=='test'}
        self.assertFalse(train & test)
        self.assertEqual(len(train),4)
        self.assertEqual(len(test),2)
        self.assertEqual(len({c['id'] for c in configs}),len(configs))
        for c in configs:self.assertEqual(c['depth']%c['group'],0)

    def test_configuration_id_ignores_run(self):
        config=run_experiments.design('pilot')[0][0]
        self.assertEqual(run_experiments.configuration_id(config),run_experiments.configuration_id(dict(config,run=9)))


class SelectionTests(unittest.TestCase):
    def fixture(self):
        rows=[]
        for c,split in [(128,'train'),(256,'train'),(192,'test')]:
            for prec in ['fp16','w8a16']:
                for group in [1,4]:
                    cfg=dict(id=f'{c}_{prec}_{group}',workload='chain',channels=c,positions=32,
                             depth=4,group=group,precision=prec,operator='conv',reuse=False,
                             split=split,experiment='main')
                    latency=.08*(4/group)+c*c*32/1e8*(1 if prec=='fp16' else .8)
                    rows.append(dict(id=cfg['id'],config=cfg,median_e2e_ms=latency,
                                     weight_storage_bytes=4*c*c*(2 if prec=='fp16' else 1),
                                     activation_buffer_bytes=c*32*2,useful_operations=2*4*c*c*32,
                                     max_relative_l2_error=.005 if prec=='fp16' else .02,
                                     run_e2e_ms={0:latency,1:latency*1.01}))
        return rows

    def test_selection_does_not_read_test_latency(self):
        rows=self.fixture()
        original=analysis.evaluate_selector(rows)
        changed=copy.deepcopy(rows)
        for i,row in enumerate(changed):
            if row['config']['split']=='test':
                row['median_e2e_ms']=1000/(i+1)
                row['run_e2e_ms']={0:row['median_e2e_ms'],1:row['median_e2e_ms']}
        modified=analysis.evaluate_selector(changed)
        self.assertEqual(original['models'],modified['models'])
        self.assertEqual([x.get('selected_id') for x in original['evaluations']],
                         [x.get('selected_id') for x in modified['evaluations']])

    def test_fit_requires_multiple_development_shapes(self):
        one_shape=[r for r in self.fixture() if r['config']['channels']==128]
        self.assertIsNone(analysis.fit_model(one_shape))


class DataIntegrityTests(unittest.TestCase):
    def config(self):
        return dict(id='fixture',run=0,workload='chain',channels=128,positions=32,depth=4,group=1,
                    hidden=256,precision='fp16',operator='conv',reuse=False,experiment='main',split='train')

    def test_reference_records_are_rejected_as_ane_data(self):
        with tempfile.TemporaryDirectory() as td:
            raw=Path(td)/'raw';raw.mkdir()
            (raw/'test.json').write_text(json.dumps(dict(status='reference_only',backend='cpu_reference',config=self.config())))
            records,failures,exclusions,rows=analysis.collect(Path(td))
            self.assertEqual(len(records),1)
            self.assertEqual(len(failures),1)
            self.assertFalse(rows)

    def test_crashes_are_not_latencies(self):
        with tempfile.TemporaryDirectory() as td:
            raw=Path(td)/'raw';raw.mkdir()
            (raw/'test.json').write_text(json.dumps(dict(status='failed',stage='compile_load',backend='direct_ane',config=self.config())))
            _,failures,_,rows=analysis.collect(Path(td))
            self.assertEqual(len(failures),1)
            self.assertFalse(rows)

    def test_duplicate_run_identity_is_detected(self):
        with tempfile.TemporaryDirectory() as td:
            raw=Path(td)/'raw';raw.mkdir()
            record=dict(status='failed',backend='direct_ane',config=self.config())
            for n in ['a','b']:(raw/f'{n}.json').write_text(json.dumps(record))
            with self.assertRaises(ValueError):analysis.collect(Path(td))

    def test_thermal_exclusion_is_prespecified(self):
        with tempfile.TemporaryDirectory() as td:
            raw=Path(td)/'raw';raw.mkdir()
            record=dict(status='ok',backend='direct_ane',correctness_pass=True,thermal_start=0,thermal_end=2,config=self.config())
            (raw/'test.json').write_text(json.dumps(record))
            _,failures,exclusions,rows=analysis.collect(Path(td))
            self.assertFalse(failures)
            self.assertEqual(len(exclusions),1)
            self.assertFalse(rows)


if __name__=='__main__':unittest.main()
