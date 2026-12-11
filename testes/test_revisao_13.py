"""Regressões 1.3: infraestrutura sintética; não validação científica do CAR/CLIP."""
import sys,os,json,sqlite3,shutil,zipfile,types
from pathlib import Path
from unittest.mock import patch
import pytest
from test_reprodutibilidade import setup,lab

def test_cache_skips_hash_but_full_detects_same_stat(setup):
 app,s,root=setup;p=lab.make_plan(s,'all',app);lab.verify_frozen(p)
 with patch.object(lab,'sha256',side_effect=AssertionError('rehash')):lab.verify_frozen(p,full=False)
 f=Path(p['settings']['input']);st=f.stat();f.write_text('[]');os.utime(f,ns=(st.st_atime_ns,st.st_mtime_ns))
 with pytest.raises(ValueError,match='Snapshot'):lab.verify_frozen(p,full=True)

def test_export_missing_external_and_normalized_replay(setup,monkeypatch):
 app,s,root=setup;weights=root/'weights';weights.mkdir();(weights/'model').write_bytes(b'weights')
 monkeypatch.chdir(root)
 s.update(c3_mode='experimentos',encoder='clip',clip_dir='weights',clip_reference=True)
 for key in ('evidence','annotations','partitions'):
  f=root/(key+'.json');f.write_text('{}');s[key]=str(f)
 p=lab.make_plan(s,'all',app)
 assert p['settings']['clip_dir']==str(weights)
 # no CLIP dependency for this infrastructure case: mark failed execution exportable
 p['status']='failed';lab.write_json(Path(p['run'])/'sessao.json',p)
 moved=root/'moved_weights';weights.rename(moved)
 for anon in (False,True):
  out=lab.export_package(p['run'],root/f'{anon}.zip',anon)
  with zipfile.ZipFile(out['path']) as z:assert json.loads(z.read('EXPORT_MANIFEST.json'))['warnings']
 # replay resolves raw formerly relative spelling to new resolved path
 def fake_run(plan):
  assert str(moved) in plan['commands'][-1]['portable']['args'];return plan
 with patch.object(lab,'run_headless',fake_run):lab.replay(p['run'],root/'replay',clip_dir=moved)

def test_wal_snapshot_keeps_committed_rows(setup):
 _,_,root=setup;source=root/'live.gpkg';db=sqlite3.connect(source)
 db.execute('PRAGMA journal_mode=WAL');db.execute('CREATE TABLE evidence (x)');db.execute('INSERT INTO evidence VALUES (7)');db.commit()
 assert Path(str(source)+'-wal').exists()
 target=root/'snapshot.gpkg';lab.copy_verified(source,target)
 with sqlite3.connect(target) as frozen:assert frozen.execute('SELECT x FROM evidence').fetchall()==[(7,)]
 db.close()

def test_manifest_dates_separate(setup):
 app,s,root=setup;p=lab.make_plan(s,'all',app);lab.run_headless(p);q=lab.replay(p['run'],root/'replay')
 for run,date in ((p,'yesterday'),(q,'today')):
  f=Path(run['run'])/'camada1/manifesto.json';m=lab.read_json(f);m['created']=date;lab.write_json(f,m)
 c=lab.compare_runs(p['run'],q['run']);assert c['status']=='idêntico';assert c['layers']['c1']['manifest_metadata_differences']

def test_privacy_all_outputs_and_unchanged_original(setup):
 app,s,root=setup;p=lab.make_plan(s,'all',app);lab.run_headless(p);run=Path(p['run'])
 for name in ('unexpected.csv','extra.json','opaque.txt'):
  (run/name).write_text(json.dumps({'path':str(Path.home()/'secret')}))
 before={n:lab.sha256(run/n) for n in ('unexpected.csv','extra.json','opaque.txt')}
 out=lab.export_package(run,root/'anon.zip',True)
 with zipfile.ZipFile(out['path']) as z:
  for n in before:assert str(Path.home()) not in z.read(n).decode()
  assert json.loads(z.read('sessao.json'))['privacy']['text_files_scanned']>0
 assert all(lab.sha256(run/n)==h for n,h in before.items())

def test_bytecode_anywhere_in_code_rejected(setup):
 app,s,_=setup;p=lab.make_plan(s,'all',app);f=Path(p['run'])/'codigo/orphan.pyc';f.write_bytes(b'x')
 with pytest.raises(ValueError,match='Bytecode'):lab.verify_frozen(p,full=False)

def test_crs_requires_confirmation_and_records(setup):
 import geopandas as gpd
 from shapely.geometry import box
 app,s,root=setup;source=root/'base.geojson';gpd.GeoDataFrame({'id':[1]},geometry=[box(1,2,3,4)],crs=4326).to_file(source)
 s.update(input=str(source),source_crs='EPSG:4674')
 with pytest.raises(ValueError,match='Confirmação'):lab.make_plan(s,'all',app)
 s['confirm_crs_override']=True;p=lab.make_plan(s,'all',app);lab.run_headless(p)
 assert lab.read_json(Path(p['run'])/'camada1/manifesto.json')['crs_confirmation']['confirmed']

def test_torch_seed_dispatch(setup):
 app,s,root=setup;p=lab.make_plan(s,'all',app);calls=[]
 fake=types.SimpleNamespace(manual_seed=calls.append,cuda=types.SimpleNamespace(is_available=lambda:False))
 with patch.dict(sys.modules,torch=fake),patch('runpy.run_path'):
  lab.dispatch_worker(Path(p['run'])/'codigo/camada3.py',['--encoder','clip'])
 assert calls==[p['seeds']['clip_torch']]

def test_conversion_tampering_and_two_conversions(setup):
 import geopandas as gpd
 from shapely.geometry import box
 app,s,root=setup
 for key in ('input','mask'):
  f=root/(key+'.shp');gpd.GeoDataFrame({'id':[1]},geometry=[box(1,2,3,4)],crs=4326).to_file(f);s[key]=str(f)
 p=lab.make_plan(s,'all',app);lab.run_headless(p)
 assert len(list((Path(p['run'])/'preparacao').glob('*/entrada.geojson')))==2
 assert p['frozen']['preparacao']
 lab.replay(p['run'],root/'replay')
 f=Path(p['run'])/'preparacao/base/entrada.geojson';f.write_text('{}')
 with pytest.raises(ValueError,match='Snapshot'):lab.verify_frozen(p,full=False)

def test_avaliar_flag(setup):
 app,s,_=setup;s['c3_mode']='avaliar';p=lab.make_plan(s,'all',app)
 assert '--avaliar' in p['commands'][-1]['portable']['args']

def test_avaliar_real_engine_accepts_pairs_rejects_empty(tmp_path):
 import importlib.util,subprocess
 path=Path(lab.APP_DIR)/'motores/camada3.py';spec=importlib.util.spec_from_file_location('c3_eval_test',path);c3=importlib.util.module_from_spec(spec);spec.loader.exec_module(c3)
 p=c3.new_project();p['config']['bootstrap']=2
 p['records']=[dict(id='one',properties={},geometry=None,split='teste',group='g',c1Checks=None)]
 ann=c3.annotation_template('one','final','synthetic')
 ann['criteria']=[dict(value='2',note='synthetic fixture',evidence='synthetic') for _ in range(18)];p['annotations']=[ann]
 p['predictions']=[dict(id='one',method='fixture',dimension=c3.DIMS[0][0],predicted=2)]
 src=tmp_path/'project.json';lab.write_json(src,p)
 run=lambda out:subprocess.run([sys.executable,str(path),'--projeto',str(src),'--avaliar','--saida',str(tmp_path/out)],capture_output=True,text=True)
 good=run('good');assert good.returncode==0,good.stderr
 assert any(row['n']>0 for row in lab.read_json(tmp_path/'good/resultado.json')['evaluation'])
 p['predictions']=[];lab.write_json(src,p);bad=run('bad');assert bad.returncode!=0;assert 'nenhuma avaliação válida' in bad.stderr
