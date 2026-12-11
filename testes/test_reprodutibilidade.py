"""Falhas de infraestrutura com motores falsos; não são experimentos científicos."""
import json
import shutil
import sys
import zipfile
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
import laboratorio as lab


@pytest.fixture
def setup(tmp_path):
    app = tmp_path / 'app'
    (app / 'motores').mkdir(parents=True)
    shutil.copyfile(APP / 'laboratorio.py', app / 'laboratorio.py')
    # Lê os insumos dos argumentos, para demonstrar que alterações posteriores
    # na origem não mudam o que o processo realmente consumiu.
    motor = '''import sys,json,hashlib
from pathlib import Path
args=sys.argv[1:];out=Path(args[args.index('--saida')+1]);out.mkdir(parents=True)
seen={}
for flag in ('--entrada','--config','--regras','--rotulos','--referencia','--anotacoes','--particoes','--evidencias','--previsoes','--mascara'):
 if flag in args:
  p=Path(args[args.index(flag)+1])
  seen[flag]=p.read_text() if p.is_file() else 'directory'
p=out/'resultado.json';p.write_text(json.dumps(seen))
m={'metadata':{'layer':LAYER},'files':{'resultado.json':hashlib.sha256(p.read_bytes()).hexdigest()}}
(out/'manifesto.json').write_text(json.dumps(m))
'''
    for layer in (1,2,3):
        (app / 'motores' / f'camada{layer}.py').write_text(motor.replace('LAYER',str(layer)))
    source=tmp_path/'source.geojson';source.write_text('{}')
    settings=dict(input=str(source),output=str(tmp_path/'runs'),c3_mode='preparar',params1={},params2={})
    return app, settings, tmp_path


def test_all_inputs_frozen_and_read_from_snapshot(setup):
    app,s,root=setup
    for key in ('mask','rules','labels','reference','annotations','partitions','evidence','predictions'):
        p=root/(key+'.json');p.write_text('{}');s[key]=str(p)
    plan=lab.make_plan(s,'all',app)
    for key in ('input','mask','rules','labels','reference','annotations','partitions','evidence','predictions'):
        Path(s[key]).write_text('ALTERADO NA ORIGEM')
    lab.run_headless(plan)
    for layer in (1,2,3):
        consumed=lab.read_json(Path(plan['run'])/f'camada{layer}'/'resultado.json')
        assert all('ALTERADO NA ORIGEM' not in value for value in consumed.values())
    assert plan['frozen']['entradas']
    assert plan['environment']['python'] and plan['environment']['os']
    assert plan['code_sha256'] and plan['seeds']['process']==42


def test_external_image_is_copied_and_referenced_locally(setup):
    app,s,root=setup
    image=root/'foto.png';image.write_bytes(b'image fixture')
    evidence=root/'evidence.json'
    lab.write_json(evidence,{'records':[{'image':{'path':'foto.png','sha256':lab.sha256(image)}}]})
    s['evidence']=str(evidence);plan=lab.make_plan(s,'all',app)
    resolved=Path(plan['settings']['evidence']);obj=lab.read_json(resolved)
    copied=resolved.parent/obj['records'][0]['image']['path']
    image.unlink();assert copied.read_bytes()==b'image fixture'
    assert (Path(plan['run'])/'entradas/evidence/originais/evidence.json').exists()
    lab.verify_frozen(plan)


@pytest.mark.parametrize('rootname',['entradas','config','codigo'])
def test_mutated_snapshot_rejected(setup,rootname):
    app,s,_=setup;plan=lab.make_plan(s,'all',app)
    p=next(p for p in (Path(plan['run'])/rootname).rglob('*') if p.is_file())
    p.write_text('corrompido')
    with pytest.raises(ValueError,match='Snapshot alterado'):lab.run_headless(plan)


@pytest.mark.parametrize('mutation',['extra','missing','manifest','coordinated'])
def test_output_tampering_rejected(setup,mutation):
    app,s,root=setup;plan=lab.make_plan(s,'all',app);lab.run_headless(plan)
    folder=Path(plan['layers']['c1'])
    if mutation=='extra':(folder/'extra.txt').write_text('extra')
    if mutation=='missing':(folder/'resultado.json').unlink()
    if mutation in ('manifest','coordinated'):
        m=lab.read_json(folder/'manifesto.json');m['note']='alterado'
        if mutation=='coordinated':
            (folder/'resultado.json').write_text('{}')
            m['files']['resultado.json']=lab.sha256(folder/'resultado.json')
        lab.write_json(folder/'manifesto.json',m)
    with pytest.raises(ValueError):lab.export_package(plan['run'],root/'package.zip')
    assert not (root/'package.zip').exists()


def test_upstream_is_reverified_after_copy(setup,monkeypatch):
    app,s,_=setup;p=lab.make_plan(s,'c1',app);lab.run_headless(p)
    s['c2_input']=p['layers']['c1'];original=lab.copy_tree
    def corrupt(a,b):
        original(a,b);(Path(b)/'resultado.json').write_text('adulterado')
    monkeypatch.setattr(lab,'copy_tree',corrupt)
    with pytest.raises(ValueError,match='cópia'):lab.make_plan(s,'c2',app)


def test_failure_during_plan_has_diagnostic_session(setup,monkeypatch):
    app,s,root=setup
    monkeypatch.setattr(lab,'copy_verified',lambda *_:(_ for _ in ()).throw(OSError('disco simulado')))
    with pytest.raises(OSError):lab.make_plan(s,'all',app)
    run=next((root/'runs').iterdir());plan=lab.read_json(run/'sessao.json')
    assert plan['status']=='interrupted' and 'disco simulado' in plan['error']
    assert lab.export_package(run,root/'diagnostico.zip')['status']=='interrupted'


@pytest.mark.parametrize('status',['preparing','prepared','running'])
def test_orphan_recovery_and_partial_export(setup,status):
    app,s,root=setup;plan=lab.make_plan(s,'all',app)
    plan['status']=status;lab.write_json(Path(plan['run'])/'sessao.json',plan)
    result=lab.export_package(plan['run'],root/'partial.zip')
    assert result['status']=='interrupted'
    with zipfile.ZipFile(result['path']) as z:
        assert json.loads(z.read('EXPORT_MANIFEST.json'))['status']=='interrupted'


@pytest.mark.parametrize('name',['.exec.lock','.worker.lock'])
def test_live_process_cannot_be_recovered_or_exported(setup,name):
    app,s,root=setup;plan=lab.make_plan(s,'all',app)
    with lab.RunLock(plan['run'],name):
        with pytest.raises(ValueError,match='ativa'):lab.export_package(plan['run'],root/'bad.zip')
    assert lab.read_json(Path(plan['run'])/'sessao.json')['status']=='prepared'


def test_zip_moved_then_replayed_without_originals(setup):
    app,s,root=setup;plan=lab.make_plan(s,'all',app);lab.run_headless(plan)
    result=lab.export_package(plan['run'],root/'package.zip')
    moved=root/'extraido'
    with zipfile.ZipFile(result['path']) as z:z.extractall(moved)
    shutil.rmtree(plan['run']);Path(s['input']).unlink()
    replay=lab.replay(moved,root/'replays')
    assert replay['status']=='completed' and len(replay['completed'])==3


def test_frozen_dispatch_does_not_treat_exe_as_python(setup,monkeypatch):
    app,s,_=setup;plan=lab.make_plan(s,'c1',app)
    monkeypatch.setattr(sys,'frozen',True,raising=False)
    args=lab.resolved_command(plan['commands'][0],plan['run'])
    assert args[1]=='--motor' and '-u' not in args[:3]
    assert args[2].endswith('camada1.py')


def test_export_failure_does_not_replace_existing_zip(setup,monkeypatch):
    app,s,root=setup;plan=lab.make_plan(s,'all',app);lab.run_headless(plan)
    dest=root/'preservado.zip';dest.write_bytes(b'original')
    def fail(*a,**k):raise OSError('falha de escrita')
    monkeypatch.setattr(zipfile.ZipFile,'write',fail)
    with pytest.raises(OSError):lab.export_package(plan['run'],dest)
    assert dest.read_bytes()==b'original'
    assert not list(root.glob('geoaudit_*.zip'))


def test_conversion_failure_leaves_no_partial_geojson(tmp_path,monkeypatch):
    def fail(source,target,*args):
        Path(target).write_text('{}');raise RuntimeError('falha após GeoJSON')
    monkeypatch.setattr(lab,'_convert_shp_staged',fail)
    target=tmp_path/'conversion/entrada.geojson'
    with pytest.raises(RuntimeError):lab.convert_shp('dummy.shp',target)
    assert not target.parent.exists() and not list(tmp_path.glob('.conversao_*'))


def test_crs_override_is_visible_and_recorded(tmp_path,capsys,monkeypatch):
    import geopandas as gpd
    import pyogrio
    from shapely.geometry import box
    source=tmp_path/'base.shp'
    gpd.GeoDataFrame({'id':[1]},geometry=[box(0,0,1,1)],crs='EPSG:4326').to_file(source)
    monkeypatch.delattr(pyogrio,'__version__',raising=False)
    target=tmp_path/'converted/entrada.geojson'
    lab.convert_shp(source,target,'EPSG:4674',confirm_crs_override=True)
    record=lab.read_json(target.parent/'conversao.json')
    assert record['warnings'] and 'AVISO' in capsys.readouterr().out
    assert record['pyogrio']=='unknown' and record['declared_crs']=='EPSG:4674'


def test_real_motors_replay_exported_snapshot(tmp_path):
    source=tmp_path/'base.geojson'
    shutil.copyfile(APP/'amostras/amostra_sintetica.geojson',source)
    s=dict(input=str(source),output=str(tmp_path/'runs'),c3_mode='preparar',params1={},params2={})
    plan=lab.make_plan(s,'all');lab.run_headless(plan)
    result=lab.export_package(plan['run'],tmp_path/'resultados.zip')
    moved=tmp_path/'relocado'
    with zipfile.ZipFile(result['path']) as z:z.extractall(moved)
    source.unlink();shutil.rmtree(plan['run'])
    second=lab.replay(moved,tmp_path/'replays')
    assert second['status']=='completed'
    assert lab.sha256(moved/'camada1/base_limpa.geojson')==lab.sha256(Path(second['run'])/'camada1/base_limpa.geojson')
    assert lab.sha256(moved/'camada2/resultados.csv')==lab.sha256(Path(second['run'])/'camada2/resultados.csv')


def test_changed_anchored_upstream_manifest_rejected(setup):
    app,s,_=setup;plan=lab.make_plan(s,'c1',app);lab.run_headless(plan)
    source=Path(plan['layers']['c1']);m=lab.read_json(source/'manifesto.json')
    m['annotation']='modified';lab.write_json(source/'manifesto.json',m)
    s['c2_input']=str(source)
    with pytest.raises(ValueError,match='sessão anterior'):lab.make_plan(s,'c2',app)
