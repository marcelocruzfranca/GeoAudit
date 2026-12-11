"""Regressões sintéticas 1.4; não constituem validação científica."""
import json
import sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pytest
from test_reprodutibilidade import lab,setup
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'motores'))
import camada3 as c3
import camada2 as c2


def test_crs_preflight_no_copies(setup):
 app,s,root=setup
 with patch.object(lab,'crs_warnings',return_value=['divergente']),patch.object(lab,'freeze_settings',side_effect=AssertionError('não deve copiar')):
  with pytest.raises(ValueError,match='Confirmação'):lab.make_plan(s,'all',app)
 assert not Path(s['output']).exists()


def test_link_fallback_and_source_preserved(tmp_path):
 source=tmp_path/'source';source.write_bytes(b'original');target=tmp_path/'copy'
 with patch.object(lab.os,'link',side_effect=OSError('exFAT')):lab.link_or_copy(source,target)
 target.write_bytes(b'change');assert source.read_bytes()==b'original'


def test_comparison_canonical_and_scientific_ids(setup):
 app,s,root=setup;p=lab.make_plan(s,'all',app);lab.run_headless(p);q=lab.replay(p['run'],root/'replay')
 for run,rid in ((p,'one'),(q,'two')):
  folder=Path(run['run'])/'camada3'
  lab.write_json(folder/'projeto.json',{'id':rid,'created':rid,'records':[{'id':'scientific','value':2}],'elapsedMs':rid})
  lab.write_json(folder/'custo_execucao.json',{'wall':rid})
 comparison=lab.compare_runs(p['run'],q['run'])
 assert comparison['status']=='idêntico'
 assert not comparison['layers']['c3']['byte_identical']
 f=Path(q['run'])/'camada3/projeto.json';obj=lab.read_json(f);obj['records'][0]['id']='changed';lab.write_json(f,obj)
 assert lab.compare_runs(p['run'],q['run'])['status']=='diferenças'


def test_macro_f1_reference_classes():
 pairs=[dict(truth=0,predicted=0),dict(truth=2,predicted=2)]
 assert c3.metrics(pairs)['macro_f1']==1
 assert c3.metrics(pairs)['reference_classes']==[0,2]
 assert c3.metrics(pairs,classes=[0,1,2])['macro_f1']==pytest.approx(2/3)
 assert c3.metrics([])['macro_f1'] is None


def test_lof_sklearn_equivalence():
 from sklearn.neighbors import LocalOutlierFactor
 x=np.random.default_rng(17).normal(size=(80,4));x[-1]=[9,7,8,6]
 expected=LocalOutlierFactor(n_neighbors=7).fit(x)
 actual=c2.lof(x,7)
 np.testing.assert_allclose(actual['scores'],-expected.negative_outlier_factor_,rtol=1e-10,atol=1e-10)


def test_gis_alerts_separate_and_pending():
 r=dict(c1Checks=[dict(test=str(i),value=1) for i in range(4)],properties={})
 config=c3.new_project()['config'];a=c3.gis_proposal(r,config)
 assert a['value'] is None and a['candidate']==1
 r['properties']={f'c2_flag_{k}':True for k in ('z_area','iqr_area','lof','complexidade')}
 assert c3.gis_proposal(r,config)['candidate']==a['candidate']
 config['gis_approved']=True;assert c3.gis_proposal(r,config)['value']==1
 r['c1Checks'][0]['value']=None;g=c3.gis_proposal(r,config)
 assert g['value'] is None and g['lower_bound']==.75 and g['upper_bound']==1


def test_mask_changes_features_and_d4_gate():
 from PIL import Image
 im=Image.new('RGB',(20,20),'white');ev={'footprint_pixels':[[[[4,4],[10,4],[10,10],[4,10],[4,4]]]],'context_verified':True}
 views=c3.spatial_views(im,ev)
 assert views[0].getpixel((0,0))==(255,255,255) and views[1].getpixel((0,0))==(0,0,0)
 assert views[1].getpixel((5,5))==(255,255,255)
 assert c3.evidence_reason({'image':ev},'D4',['image']) is None
 assert c3.evidence_reason({'image':{}},'D4',['image']).startswith('EI:')
 assert c3.evidence_reason({'quality_by_dimension':{'D4':'NA'}},'D4',['image']).startswith('NA:')
 bad={'footprint_pixels':[[[[0,0],[30,0],[0,2],[0,0]]]]}
 with pytest.raises(ValueError,match='fora'):c3.spatial_views(im,bad)


def test_threshold_only_validation_and_tie_break():
 cfg=c3.experiment_config({'threshold_grid':[0,.7,.9],'min_validation_coverage':.5})
 rows=[dict(truth=0,predicted=2,confidence=.6),dict(truth=2,predicted=2,confidence=.9)]
 selected=c3.select_threshold(rows,cfg)
 assert selected['threshold']==.7 and selected['coverage']==.5
 assert c3.select_threshold([],cfg)['threshold'] is None


def test_lineage_leakage():
 p=c3.new_project();p['records']=[dict(id='a',sourceId='same',split='treino',group='a'),dict(id='b',sourceId='same',split='teste',group='b')]
 assert 'sourceId:same' in c3.leakage(p)


def test_paired_and_common():
 p=c3.new_project();p['config']['confidence']=0
 for i in range(6):
  rid=str(i);p['records'].append(dict(id=rid,split='teste',group=str(i//2)))
  ann=c3.annotation_template(rid,'final','third');ann['criteria']=[dict(value=str(i%3),note='synthetic') for _ in range(18)];p['annotations'].append(ann)
  for method in ('a','b'):
   p['predictions'].append(dict(id=rid,dimension='D4',method=method,predicted=i%3 if method=='a' else (i+1)%3))
 cfg=c3.experiment_config({'comparison_methods':['a','b'],'bootstrap':20})
 rows=c3.paired_comparisons(p,cfg);r=next(x for x in rows if x['split']=='teste' and x['dimension']=='D4')
 assert r['difference']==1 and 0<=r['ci95'][0]<=r['ci95'][1]<=1 and r['p_holm']>=r['p_value']
 common=[x for x in c3.experiment_evaluation(p,cfg) if x['scope']=='common' and x['dimension']=='D4']
 assert len(common)==2 and all(x['coverage']==1 for x in common)


def test_quality_matrix_and_overlap_groups():
 cfg=c3.experiment_config();cfg['evidence_requirements']['D6']={'required':['provenance'],'required_metadata':[],'max_quality':{'age_days':30}}
 assert c3.evidence_reason({},'D6',['text'],cfg=cfg).startswith('EI:')
 e={'provenance':'version log','quality_measurements':{'age_days':10}}
 assert c3.evidence_reason(e,'D6',['text'],cfg=cfg) is None
 e['quality_measurements']['age_days']=50
 assert c3.evidence_reason(e,'D6',['text'],cfg=cfg).startswith('EI:')
 p=c3.new_project();p['records']=[dict(id='a',group='a',split='treino'),dict(id='b',group='b',split='teste')]
 ev={rid:{'image':{'bounds':[0,0,1,1],'crs':'EPSG:4326'}} for rid in ('a','b')}
 with pytest.raises(ValueError,match='sobrepostos'):c3.validate_dependency_groups(p,ev)


def test_supervised_repeated_predictions_and_test_label_isolation(tmp_path):
 c3.demo_experiment(tmp_path/'demo')
 p=c3.load_json(tmp_path/'demo/projeto.json')
 evidence,_,_=c3.evidence_package(tmp_path/'demo/evidencias_resolvidas.json',p)
 vectors,_=c3.encode_images(evidence,'descritores')
 cfg=c3.experiment_config({'ablations':False,'missing_scenarios':False,'bootstrap':5})
 a,_,index_a=c3.fit_predict_models(p,evidence,vectors,'descritores',cfg,tmp_path/'one')
 # Alter only held-out truth: must not change models, thresholds or predictions.
 ids={r['id'] for r in p['records'] if r['split'] in ('teste','externo')}
 for ann in p['annotations']:
  if ann['unit'] in ids:
   for criterion in ann['criteria']:criterion['value']=str((int(criterion['value'])+1)%3)
 b,_,index_b=c3.fit_predict_models(p,evidence,vectors,'descritores',cfg,tmp_path/'two')
 normalize=lambda rows:[{k:v for k,v in r.items() if k!='run_id'} for r in rows]
 assert normalize(a)==normalize(b)
 assert [m['sha256'] for m in index_a]==[m['sha256'] for m in index_b]
 assert any(r['dimension']=='D4' and r['method']=='completo' and r['predicted'] is not None for r in a)
