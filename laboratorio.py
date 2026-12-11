"""GeoAudit Local 1.4.0 — interface Qt e orquestração dos motores Python v3.

Uso: python laboratorio.py
Modos internos: --converter-shp ENTRADA SAIDA --crs CRS --max-features N --max-bytes N
O motor de cada camada roda em processo independente, sem shell e sem servidor.
"""
from __future__ import annotations
import sys,os,json,csv,hashlib,shutil,zipfile,tempfile,uuid,time,argparse
from pathlib import Path
from datetime import datetime,timezone

APP_DIR=Path(__file__).resolve().parent
VERSION='1.4.0'
if sys.version_info < (3,10):
    raise RuntimeError('GeoAudit requer Python 3.10 ou superior.')
sys.dont_write_bytecode=True
os.environ['PYTHONDONTWRITEBYTECODE']='1'
VECTOR_FILTER='Vetores (*.geojson *.json *.gpkg *.shp)'


def now():return datetime.now(timezone.utc).isoformat()
def read_json(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def write_json(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');os.replace(temp,path)
def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()
_HASH_CACHE={}
def digest_cached(path,full=True):
    """full=False confia em tamanho/mtime_ns; não detecta adulteração que preserve ambos."""
    path=Path(path);st=path.stat();key=str(path.resolve())
    signature=[st.st_size,st.st_mtime_ns]
    old=_HASH_CACHE.get(key)
    if not full and old and old[:2]==signature:return old[2]
    value=sha256(path)
    after=path.stat()
    if (st.st_size,st.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):
        raise ValueError('Arquivo mudou durante hash: '+str(path))
    _HASH_CACHE[key]=signature+[value]
    return value

def cache_load(root):
    path=Path(root)/'.hash-cache.json'
    if path.exists():
        try:_HASH_CACHE.update(read_json(path))
        except (ValueError,OSError):pass

def cache_save(root):write_json(Path(root)/'.hash-cache.json',_HASH_CACHE)

def reject_bytecode(root):
    if any(p.suffix.lower() in ('.pyc','.pyo') for p in Path(root).rglob('*')):
        raise ValueError('Bytecode em codigo/ não permitido; remova .pyc/.pyo antes de executar.')


def require_path(value,label,directory=False):
    if not str(value or '').strip():raise ValueError('Informe '+label+'.')
    p=Path(value).expanduser().resolve()
    if not (p.is_dir() if directory else p.is_file()):raise ValueError(label+' não encontrado: '+str(p))
    return p


TRANSIENT_NAMES={'.hash-cache.json','.exec.lock','.worker.lock','.DS_Store','Thumbs.db','desktop.ini'}

def ignored_path(path):
    p=Path(path)
    return p.name in TRANSIENT_NAMES or '__pycache__' in p.parts or p.suffix in ('.pyc','.pyo')

def safe_image_path(base,value):
    from pathlib import PureWindowsPath, PurePosixPath
    if not isinstance(value,str) or not value or '\x00' in value:
        raise ValueError('Caminho de imagem inválido.')
    normalized=value.replace(chr(92),'/')
    win=PureWindowsPath(value);rel=PurePosixPath(normalized)
    if win.drive or win.root or rel.is_absolute() or '..' in rel.parts or ':' in normalized:
        raise ValueError('Imagem exige caminho relativo sem .. nem unidade.')
    if rel.suffix.lower() not in {'.png','.jpg','.jpeg','.tif','.tiff','.webp','.bmp','.gif'}:
        raise ValueError('Extensão de imagem não permitida.')
    base=Path(base).resolve();candidate=base.joinpath(*rel.parts)
    if any(part.is_symlink() for part in [candidate,*candidate.parents] if part!=base and part.is_relative_to(base)):
        raise ValueError('Imagem simbólica não permitida.')
    resolved=candidate.resolve(strict=True)
    if not resolved.is_relative_to(base) or not resolved.is_file():
        raise ValueError('Imagem fora da pasta de evidências.')
    return resolved

PATH_KEYS={'input','c2_input','c3_input','mask','rules','labels','reference','annotations',
           'partitions','evidence','predictions','advanced1','advanced2','advanced3','clip_dir'}

def active_settings(settings,mode):
    if mode not in ('all','c1','c2','c3'):raise ValueError('Modo inválido.')
    active=set()
    if mode in ('all','c1'):active.update(('input','mask','advanced1'))
    if mode in ('all','c2'):active.update(('rules','labels','reference','advanced2'))
    if mode=='c2':active.add('c2_input')
    if mode=='c3':active.add('c3_input')
    if mode in ('all','c3'):
        active.update(('annotations','partitions','evidence','predictions','advanced3'))
        if settings.get('c3_mode')=='experimentos' and settings.get('encoder')=='clip':active.add('clip_dir')
    return {k:v for k,v in settings.items() if k not in PATH_KEYS or k in active}


def verify_layer(folder,layer,expected_manifest=None,full=True):
    folder=Path(folder).resolve();m=read_json(folder/'manifesto.json')
    if expected_manifest and digest_cached(folder/'manifesto.json',full)!=expected_manifest:
        raise ValueError('Manifesto alterado: '+str(folder))
    if m.get('metadata',{}).get('layer')!=layer:raise ValueError('Pasta não corresponde à camada '+str(layer))
    if any(p.is_symlink() for p in folder.rglob('*')):raise ValueError('Link simbólico na camada.')
    actual={p.relative_to(folder).as_posix() for p in folder.rglob('*') if p.is_file() and not ignored_path(p)}
    listed={k.replace('\\','/') for k in m['files'] if not ignored_path(k)}
    if actual!=listed|{'manifesto.json'}:raise ValueError('Arquivos extras ou ausentes na camada: '+str(actual^(listed|{'manifesto.json'})))
    for relative,digest in m['files'].items():
        if ignored_path(relative):continue
        f=(folder/relative.replace('\\','/')).resolve()
        if not f.is_relative_to(folder) or not f.is_file() or digest_cached(f,full)!=digest:
            raise ValueError('Integridade divergente: '+relative)
    return m


def copy_tree(source,target):
    source=Path(source).resolve()
    if any(f.is_symlink() for f in source.rglob('*')):raise ValueError('Pasta contém links simbólicos; use uma cópia de arquivos regulares.')
    shutil.copytree(source,target,ignore=lambda directory,names:[n for n in names if ignored_path(Path(directory)/n)])


def shp_files(path):
    path=Path(path);parts=[f for f in path.parent.iterdir() if f.is_file() and f.stem.lower()==path.stem.lower() and f.suffix.lower() in ('.shp','.shx','.dbf','.prj','.cpg','.qix','.sbn','.sbx')]
    if not {'.shp','.shx','.dbf'}.issubset({f.suffix.lower() for f in parts}):raise ValueError('Shapefile requer .shp, .shx e .dbf juntos.')
    return sorted(parts)


class RunLock:
    """Trava do SO; liberada automaticamente quando o processo termina."""
    def __init__(self,run,name='.exec.lock'):
        self.path=Path(run)/name;self.handle=None
    def acquire(self):
        self.handle=open(self.path,'a+b')
        try:
            if os.name=='nt':
                import msvcrt
                self.handle.seek(0);self.handle.write(b'0');self.handle.flush();self.handle.seek(0)
                msvcrt.locking(self.handle.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(self.handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError:
            self.handle.close();self.handle=None
            raise ValueError('Execução ainda está ativa; aguarde ou cancele pelo processo responsável.')
        return self
    def release(self):
        if self.handle:self.handle.close();self.handle=None
    def __enter__(self):return self.acquire()
    def __exit__(self,*_):self.release()


def environment_snapshot():
    import platform,importlib.metadata
    packages={p.metadata.get('Name',p.name):p.version for p in importlib.metadata.distributions()}
    env=dict(python=sys.version,executable=sys.executable,os=platform.platform(),
             machine=platform.machine(),processor=platform.processor(),cpu_count=os.cpu_count(),
             packages=dict(sorted(packages.items())),frozen=bool(getattr(sys,'frozen',False)))
    try:
        import pyogrio,pyproj,shapely
        env.update(pyogrio=getattr(pyogrio,'__version__',packages.get('pyogrio','unknown')),
                   gdal=getattr(pyogrio,'__gdal_version_string__',None),
                   proj=pyproj.proj_version_str,geos=shapely.geos_version_string)
    except ImportError as e:env['geospatial_environment_error']=str(e)
    return env


def inventory(root,full=True):
    root=Path(root)
    if root.name=='codigo':reject_bytecode(root)
    if any(p.is_symlink() for p in root.rglob('*')):raise ValueError('Links simbólicos não são aceitos no snapshot.')
    return {p.relative_to(root).as_posix():digest_cached(p,full) for p in sorted(root.rglob('*')) if p.is_file() and not ignored_path(p)}


def copy_verified(source,target):
    source=Path(source);target=Path(target)
    if source.is_symlink():raise ValueError('Entrada deve ser arquivo regular: '+str(source))
    if source.suffix.lower()=='.gpkg':
        import sqlite3
        target.parent.mkdir(parents=True,exist_ok=True)
        with sqlite3.connect(source.as_uri()+'?mode=ro',uri=True) as src, sqlite3.connect(target) as dst:
            src.backup(dst)
            dst.execute('PRAGMA journal_mode=DELETE')
        return sha256(target)
    before=sha256(source);target.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(source,target)
    if sha256(target)!=before or sha256(source)!=before:
        raise ValueError('Entrada mudou durante o congelamento: '+str(source))
    return before


def freeze_settings(settings,run):
    """Preserva bytes originais; somente cópias resolvidas alimentam os motores."""
    settings=dict(settings);origins=[];pins={}
    path_keys=('input','c2_input','c3_input','mask','rules','labels','reference',
               'annotations','partitions','evidence','predictions',
               'advanced1','advanced2','advanced3','clip_dir')
    for key in path_keys:
        if not settings.get(key):continue
        source=Path(settings[key]).expanduser().absolute()
        if source.is_symlink():raise ValueError('Entrada simbólica não permitida: '+str(source))
        source=source.resolve();base=run/'entradas'/key
        if source.is_dir():
            if run.is_relative_to(source):raise ValueError('A execução não pode ficar dentro de uma entrada.')
            expected=inventory(source)
            if key=='clip_dir' and settings.get('clip_reference',False):
                settings[key]=str(source)
                origins.append(dict(key=key,source=str(source),kind='external',files=expected))
                continue
            layer=1 if key=='c2_input' else 2 if key=='c3_input' else None
            pin=sha256(source/'manifesto.json') if layer else None
            if layer and (source.parent/'sessao.json').is_file():
                previous=read_json(source.parent/'sessao.json')
                registered=previous.get('manifests',{}).get(source.name)
                if registered and registered!=pin:raise ValueError('Manifesto da origem diverge da sessão anterior.')
            if layer:verify_layer(source,layer,pin)
            copy_tree(source,base)
            if inventory(base)!=expected or inventory(source)!=expected:raise ValueError('Diretório mudou durante cópia.')
            if layer:
                verify_layer(base,layer,pin)
                pins[base.relative_to(run).as_posix()]=dict(layer=layer,sha256=pin)
            settings[key]=str(base)
            origins.append(dict(key=key,source=str(source),snapshot=base.relative_to(run).as_posix(),kind='directory'))
            continue
        source=require_path(source,key)
        target=base/'originais'/source.name
        parts=shp_files(source) if source.suffix.lower()=='.shp' else [source]
        for part in parts:copy_verified(part,target.parent/part.name)
        resolved=target
        # Os únicos arquivos abertos a partir de JSON pelos motores atuais são
        # image.path. Referências textuais/URLs permanecem descrições, sem download.
        if key in ('evidence','c3_input') and source.suffix.lower()=='.json':
            obj=read_json(target);changes=[]
            def walk(node):
                if isinstance(node,dict):
                    im=node.get('image')
                    if isinstance(im,dict) and im.get('path'):
                        original=safe_image_path(source.parent,im['path']);h=sha256(original)
                        if im.get('sha256') not in (None,h):raise ValueError('Hash da imagem divergente: '+str(original))
                        dest=base/'assets'/(h+original.suffix.lower());copy_verified(original,dest)
                        im['path']=dest.relative_to(base).as_posix();im['sha256']=h
                        changes.append(dict(source=str(original),snapshot=dest.relative_to(run).as_posix(),sha256=h))
                    for value in node.values():walk(value)
                elif isinstance(node,list):
                    for value in node:walk(value)
            walk(obj)
            if changes:
                resolved=base/'resolvido.json';write_json(resolved,obj)
                origins.extend(changes)
        settings[key]=str(resolved)
        origins.append(dict(key=key,source=str(source),snapshot=target.relative_to(run).as_posix(),
                            resolved=resolved.relative_to(run).as_posix(),sha256=sha256(target),
                            operation='sqlite_backup_committed_snapshot' if source.suffix.lower()=='.gpkg' else 'byte_copy'))
    return settings,origins,pins


def worker_command(script,args):
    script=Path(script).resolve()
    if getattr(sys,'frozen',False):
        return [sys.executable,'--motor',str(script),*[str(a) for a in args]]
    return [sys.executable,'-u',str(script.parent/'laboratorio.py'),'--motor',str(script),*[str(a) for a in args]]


def portable_command(command,run):
    # _build_plan produz [python, -u, script, ...]. Não reusa esse intérprete no replay.
    script=Path(command['args'][2]);args=command['args'][3:]
    portable=[]
    for arg in args:
        p=Path(arg)
        portable.append({'path':p.relative_to(run).as_posix()} if p.is_absolute() and p.is_relative_to(run) else arg)
    command['portable']=dict(script=script.relative_to(run).as_posix(),args=portable)
    command['folder_relative']=Path(command['folder']).relative_to(run).as_posix() if command['folder'] else None
    command['args']=worker_command(script,args)


def resolved_command(command,run):
    p=command['portable'];root=Path(run)
    args=[str(root/a['path']) if isinstance(a,dict) else a for a in p['args']]
    return worker_command(root/p['script'],args)


def verify_frozen(plan,run=None,verify_external=True,full=True):
    root=Path(run or plan['run'])
    if not full:cache_load(root)
    if not plan.get('frozen'):raise ValueError('Sessão antiga sem snapshot: não pode comprovar reexecução.')
    for origin in plan.get('origins',[]):
        if verify_external and origin.get('kind')=='external' and inventory(require_path(origin['source'],'pesos externos CLIP',True),full)!=origin['files']:
            raise ValueError('Pesos externos CLIP alterados.')
    for name,expected in plan['frozen'].items():
        if inventory(root/name,full)!=expected:raise ValueError('Snapshot alterado: '+name)
    for relative,pin in plan.get('upstream_manifests',{}).items():
        verify_layer(root/relative,pin['layer'],pin['sha256'],full)
    cache_save(root)


def load_run(run):
    # Consulta pura: não cria locks nem altera o estado persistido.
    return read_json(Path(run)/'sessao.json')


def recover_interrupted(run):
    root=Path(run).resolve()
    with RunLock(root),RunLock(root,'.worker.lock'):
        plan=read_json(root/'sessao.json')
        if plan['status'] in ('preparing','prepared','running'):
            plan.update(status='interrupted',updated=now(),interruption_reason='Nenhum processo mantém a trava; execução anterior não terminou.')
            write_json(root/'sessao.json',plan)
    return plan


def make_plan(settings,mode,app_dir=APP_DIR):
    selected=active_settings(settings,mode)
    warnings=crs_warnings(selected)
    if warnings and not selected.get('confirm_crs_override'):
        raise ValueError('Confirmação explícita de CRS necessária: '+ '; '.join(warnings))
    root=Path(settings['output']).expanduser().resolve()
    run=root/(datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8])
    run.mkdir(parents=True,exist_ok=False)
    plan=dict(schema='geoaudit-desktop-run-v2',app_version=VERSION,run=str(run),
              created=now(),status='preparing',completed=[],commands=[],layers={},manifests={})
    # O primeiro arquivo da pasta já permite diagnosticar falhas na preparação.
    write_json(run/'sessao.json',plan)
    with RunLock(run):
        try:
            frozen,origins,pins=freeze_settings(active_settings(settings,mode),run)
            plan.update(_build_plan(frozen,mode,app_dir,run))
            plan.update(schema='geoaudit-desktop-run-v2',origins=origins,upstream_manifests=pins,
                        environment=environment_snapshot(),manifests={})
            plan['warnings']=warnings
            if plan['warnings'] and not frozen.get('confirm_crs_override'):
                raise ValueError('Confirmação explícita de CRS necessária: '+ '; '.join(plan['warnings']))
            plan['crs_confirmation']=dict(confirmed=bool(frozen.get('confirm_crs_override')),warnings=plan['warnings'])
            c3=read_json(run/'config/camada3.json')
            project=read_json(frozen['c3_input']) if mode=='c3' and Path(frozen['c3_input']).is_file() else {}
            seed=c3.get('camada3',{}).get('seed',project.get('config',{}).get('seed',42))
            expseed=c3.get('experiment',{}).get('seed',42)
            if type(seed) is not int or not 0<=seed<2**32 or type(expseed) is not int or not 0<=expseed<2**32:
                raise ValueError('Sementes devem ser inteiros de 0 a 2**32-1.')
            plan['seeds']=dict(process=seed,evaluation=seed,experiment=expseed,clip_torch=42)
            for command in plan['commands']:portable_command(command,run)
            plan['layers_relative']={k:Path(v).relative_to(run).as_posix() for k,v in plan['layers'].items()}
            plan['frozen']={name:inventory(run/name) for name in ('entradas','config','codigo')}
            plan['code_sha256']=plan['frozen']['codigo']
            cache_save(run)
            write_json(run/'sessao.json',plan)
            return plan
        except BaseException as e:
            plan.update(status='interrupted',error=f'{type(e).__name__}: {e}',updated=now())
            write_json(run/'sessao.json',plan)
            raise


def replay(run,output,comparar=False,clip_dir=None):
    """Nova execução a partir do snapshot, inclusive após mover/extrair o ZIP."""
    import copy
    source=Path(run).resolve();old=read_json(source/'sessao.json')
    if clip_dir:
        for origin in old.get('origins',[]):
            if origin.get('key')=='clip_dir' and origin.get('kind')=='external':
                previous=origin['source'];origin['source']=str(Path(clip_dir).resolve())
                for command in old['commands']:
                    command['portable']['args']=[origin['source'] if a==previous else a for a in command['portable']['args']]
    verify_frozen(old,source)
    root=Path(output).resolve()/(datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8])
    root.mkdir(parents=True)
    plan=copy.deepcopy(old);plan.update(run=str(root),status='preparing',completed=[],manifests={},created=now(),replay_of=sha256(source/'sessao.json'))
    write_json(root/'sessao.json',plan)
    try:
        for name in ('entradas','config','codigo'):copy_tree(source/name,root/name)
        plan['frozen'].pop('preparacao',None)  # conversões serão regeneradas e congeladas
        (root/'logs').mkdir()
        for c in plan['commands']:
            if c['folder']:c['folder']=str(root/c['folder_relative'])
            c['args']=resolved_command(c,root)
        plan['layers']={k:str(root/v) for k,v in old['layers_relative'].items()}
        plan['original_environment']=old['environment'];plan['environment']=environment_snapshot()
        plan['status']='prepared';verify_frozen(plan);write_json(root/'sessao.json',plan)
        result=run_headless(plan)
        if comparar:
            result['comparison']=compare_runs(source,root)
            write_json(root/'comparacao.json',result['comparison'])
            write_json(root/'sessao.json',result)
        return result
    except BaseException as e:
        if plan['status'] in ('preparing','prepared','running'):
            plan.update(status='interrupted',error=str(e));write_json(root/'sessao.json',plan)
        raise


def crs_warnings(settings):
    warnings=[]
    for key,crs_key in [('input','source_crs'),('c2_input','source_crs'),('mask','mask_crs')]:
        if not settings.get(key) or not settings.get(crs_key) or not Path(settings[key]).is_file():continue
        try:
            import pyogrio
            from pyproj import CRS
            layer=settings.get('vector_layer') if key!='mask' and Path(settings[key]).suffix.lower()=='.gpkg' else None
            embedded=pyogrio.read_info(settings[key],layer=layer).get('crs')
            if embedded and not CRS.from_user_input(embedded).equals(CRS.from_user_input(settings[crs_key])):
                warnings.append(f'{key}: CRS embutido {embedded} substituído por declaração {settings[crs_key]}; não é reprojeção.')
        except Exception as e:warnings.append(f'{key}: não foi possível verificar a declaração de CRS antes da execução: {e}')
    return warnings


def convert_shp(source,target,crs=None,max_features=100000,max_bytes=536870912,confirm_crs_override=False):
    target=Path(target).resolve()
    if target.parent.exists():raise ValueError('Use uma pasta de conversão nova para publicação atômica.')
    target.parent.parent.mkdir(parents=True,exist_ok=True)
    staging=Path(tempfile.mkdtemp(prefix='.conversao_',dir=target.parent.parent))
    try:
        _convert_shp_staged(source,staging/target.name,crs,max_features,max_bytes,confirm_crs_override)
        os.replace(staging,target.parent)
    finally:
        if staging.exists():shutil.rmtree(staging)


def _convert_shp_staged(source,target,crs=None,max_features=100000,max_bytes=536870912,confirm_crs_override=False):
    import pyogrio
    source=require_path(source,'Shapefile');target=Path(target).resolve()
    if target.exists():raise ValueError('Saída de conversão já existe.')
    parts=shp_files(source)
    if max_bytes is not None and sum(p.stat().st_size for p in parts)>max_bytes:raise ValueError('Shapefile excede limite de bytes configurado.')
    info=pyogrio.read_info(source)
    if max_features is not None and info['features']>max_features:raise ValueError('Shapefile excede limite de feições configurado; recorte ou ajuste conscientemente.')
    if not (crs or info['crs']):raise ValueError('Shapefile sem CRS. Informe o CRS de origem com evidência documental.')
    # Não usar on_invalid=fix: isso aplicaria correções antes da auditoria.
    gdf=pyogrio.read_dataframe(source,on_invalid='raise')
    warnings=[]
    if crs:
        from pyproj import CRS
        if gdf.crs and not CRS.from_user_input(crs).equals(CRS.from_user_input(gdf.crs)):
            if not confirm_crs_override:raise ValueError('Confirme explicitamente a substituição do CRS embutido.')
            warnings.append('CRS declarado difere do embutido: '+str(gdf.crs)+' -> '+str(crs)+'. Declaração não reprojeta coordenadas.')
            print('AVISO: '+warnings[-1],flush=True)
        gdf=gdf.set_crs(crs,allow_override=True)
    target.parent.mkdir(parents=True,exist_ok=True)
    original=target.parent/'originais';original.mkdir(exist_ok=True)
    inventory=[]
    for f in parts:
        dest=original/f.name;shutil.copy2(f,dest)
        inventory.append(dict(file=str(dest.relative_to(target.parent)),sha256=sha256(dest),bytes=dest.stat().st_size))
    fc=json.loads(gdf.to_json(drop_id=False,to_wgs84=False))
    fc['crs']=dict(type='name',properties=dict(name=str(gdf.crs)))
    write_json(target,fc)
    write_json(target.parent/'conversao.json',dict(schema='geoaudit-shp-import-v1',created=now(),inputs=inventory,
        crs_override_confirmed=confirm_crs_override,source_crs=info['crs'],declared_crs=crs,output_crs=str(gdf.crs),features=len(gdf),
        output_sha256=sha256(target),warnings=warnings,pyogrio=getattr(pyogrio,'__version__','unknown'),gdal=getattr(pyogrio,'__gdal_version_string__',None),
        operation='Leitura GDAL/pyogrio e serialização GeoJSON; sem reprojeção ou reparo solicitado.',
        limitations='A auditoria ocorre sobre geometrias decodificadas pelo GDAL. Binários originais preservados. '
        'Geometria WKB ilegível interrompe a importação, não é descartada silenciosamente.'))
    print('Shapefile convertido, com originais preservados: '+str(target),flush=True)


def config_for(settings,layer):
    config={f'camada{layer}':dict(settings.get(f'params{layer}',{}))}
    if layer==1:
        config['dataset']=dict(source=settings.get('source_name',''))
        if settings.get('dataset_stage','unknown')!='unknown':config['dataset']['stage']=settings['dataset_stage']
    filename=settings.get(f'advanced{layer}')
    if filename:
        cfg=read_json(require_path(filename,'JSON avançado'))
        allowed={f'camada{layer}','limits','dataset'} if layer<3 else {'camada3','research','limits','experiment'}
        if not isinstance(cfg,dict) or set(cfg)-allowed or any(not isinstance(v,dict) for v in cfg.values()):
            raise ValueError('JSON avançado inválido na camada '+str(layer))
        for key,value in cfg.items():config.setdefault(key,{}).update(value)
    return config


def _build_plan(settings,mode,app_dir,run):
    """Congela configurações e cria execução isolada; não inicia cálculos."""
    if mode not in ('all','c1','c2','c3'):raise ValueError('Modo inválido.')
    settings=dict(settings);output=Path(settings['output']).expanduser().resolve()
    if mode=='all' and settings.get('audit_only'):raise ValueError('Somente auditar não produz base limpa para a sequência completa.')
    if mode in ('all','c1'):require_path(settings.get('input'),'base de entrada')
    if mode=='c2':require_path(settings.get('c2_input'),'entrada da camada 2',directory=Path(settings.get('c2_input','')).is_dir())
    if mode=='c3':require_path(settings.get('c3_input'),'pasta C2 ou projeto JSON',directory=Path(settings.get('c3_input','')).is_dir())
    if settings.get('c3_mode')=='experimentos' and mode in ('all','c3'):
        for key,label in [('evidence','evidências'),('annotations','anotações'),('partitions','partições')]:require_path(settings.get(key),label)
        if settings.get('encoder')=='clip':require_path(settings.get('clip_dir'),'diretório do CLIP',True)
        if settings.get('predictions'):raise ValueError('Não misture previsão importada com treinamento local.')
    for key in ('mask','rules','labels','reference','annotations','partitions','predictions','evidence'):
        if settings.get(key):require_path(settings[key],key)
    if bool(settings.get('labels'))!=bool(settings.get('reference')):raise ValueError('Rótulos C2 e referência devem ser informados juntos.')
    configs={k:config_for(settings,k) for k in (1,2,3)}
    code=run/'codigo';code.mkdir();(run/'logs').mkdir()
    for f in ('camada1.py','camada2.py','camada3.py'):shutil.copy2(Path(app_dir)/'motores'/f,code/f)
    shutil.copy2(Path(app_dir)/'laboratorio.py',code/'laboratorio.py')
    for k,cfg in configs.items():write_json(run/'config'/f'camada{k}.json',cfg)
    commands=[];layers={}
    def add(name,args,layer=None,folder=None):
        commands.append(dict(name=name,args=[str(a) for a in args],layer=layer,folder=str(folder) if folder else None))
    def vector_input(value,label,layer,source_crs=None):
        path=require_path(value,label)
        if path.suffix.lower() not in ('.json','.geojson','.gpkg','.shp'):raise ValueError('Use GeoJSON, GeoPackage ou Shapefile.')
        if path.suffix.lower()=='.shp':
            target=run/'preparacao'/label/'entrada.geojson'
            limit=configs[layer].get('limits',{})
            args=[sys.executable,'-u',code/'laboratorio.py','--converter-shp',path,target]
            if source_crs:args+=['--crs',source_crs]
            if settings.get('confirm_crs_override'):args+=['--confirmar-crs']
            for key,flag,default in [('features','--max-features',100000),('bytes','--max-bytes',536870912)]:
                v=limit.get(key,default);args+=[flag,'none' if v is None else str(v)]
            add('Importação '+label,args);return target
        return path
    def preserved_upstream(value,layer):
        p=Path(value).resolve();verify_layer(p,layer)
        return p  # A cópia e a dupla verificação ocorreram no congelamento.
    if mode in ('all','c1'):
        src=vector_input(settings['input'],'base',1,settings.get('source_crs'))
        folder=run/'camada1';layers['c1']=str(folder)
        args=[sys.executable,'-u',code/'camada1.py','--entrada',src,'--saida',folder,'--config',run/'config/camada1.json']
        for key,flag in [('source_crs','--crs'),('metric_crs','--crs-metrico'),('id_col','--id-col')]:
            if settings.get(key):args+=[flag,settings[key]]
        if settings.get('vector_layer') and Path(settings['input']).suffix.lower()=='.gpkg':args+=['--camada',settings['vector_layer']]
        if settings.get('audit_only'):args+=['--somente-auditar']
        if settings.get('topology') not in (None,'','nenhuma'):args+=['--topologia',settings['topology']]
        if settings.get('mask'):
            mask=vector_input(settings['mask'],'mascara',1,settings.get('mask_crs'));args+=['--mascara',mask]
            if settings.get('mask_crs'):args+=['--mascara-crs',settings['mask_crs']]
        add('Camada 1',args,1,folder)
    if mode in ('all','c2'):
        if mode=='all':src=run/'camada1'
        elif Path(settings['c2_input']).is_dir():src=preserved_upstream(settings['c2_input'],1)
        else:src=vector_input(settings['c2_input'],'base_c2',2,settings.get('source_crs'))
        folder=run/'camada2';layers['c2']=str(folder)
        args=[sys.executable,'-u',code/'camada2.py','--entrada',src,'--saida',folder,'--config',run/'config/camada2.json']
        for key,flag in [('rules','--regras'),('labels','--rotulos'),('reference','--referencia')]:
            if settings.get(key):args+=[flag,settings[key]]
        if mode=='c2' and not Path(settings['c2_input']).is_dir():
            if settings.get('source_crs'):args+=['--crs',settings['source_crs']]
            if settings.get('metric_crs'):args+=['--crs-metrico',settings['metric_crs']]
            if settings.get('vector_layer') and Path(settings['c2_input']).suffix.lower()=='.gpkg':args+=['--camada',settings['vector_layer']]
        add('Camada 2',args,2,folder)
    if mode in ('all','c3'):
        if mode=='all':src=run/'camada2';flag='--entrada'
        elif Path(settings['c3_input']).is_dir():src=preserved_upstream(settings['c3_input'],2);flag='--entrada'
        else:src=require_path(settings['c3_input'],'projeto C3');flag='--projeto'
        folder=run/'camada3';layers['c3']=str(folder)
        args=[sys.executable,'-u',code/'camada3.py',flag,src,'--saida',folder,'--config',run/'config/camada3.json']
        for key,option in [('annotations','--anotacoes'),('partitions','--particoes'),('predictions','--previsoes'),('evidence','--evidencias')]:
            if settings.get(key):args+=[option,settings[key]]
        if settings.get('c3_mode','preparar')=='preparar':args+=['--preparar']
        if settings.get('c3_mode')=='avaliar':args+=['--avaliar']
        if settings.get('c3_mode')=='experimentos':
            args+=['--experimentos','--encoder',settings.get('encoder','descritores')]
            if settings.get('encoder')=='clip':args+=['--clip-dir',settings['clip_dir']]
        add('Camada 3',args,3,folder)
    plan=dict(schema='geoaudit-desktop-run-v1',app_version=VERSION,created=now(),run=str(run),
        mode=mode,settings=settings,commands=commands,layers=layers,status='prepared',completed=[])
    return plan


def finish_step(plan,index,code):
    command=plan['commands'][index]
    if not command['layer'] and code==0:
        previous=plan['frozen'].get('preparacao',{})
        current=inventory(Path(plan['run'])/'preparacao',full=False)
        if any(current.get(k)!=v for k,v in previous.items()):raise ValueError('Conversão anterior alterada.')
        args=command['portable']['args'];target=args[args.index('--converter-shp')+2]
        allowed=Path(target['path']).parent.relative_to('preparacao').as_posix()+'/'
        if any(not k.startswith(allowed) for k in current.keys()-previous.keys()):raise ValueError('Arquivo extra na preparação.')
        plan['frozen']['preparacao']=current
    verify_frozen(plan,full=index==len(plan['commands'])-1)
    if code!=0:
        plan['status']='failed';plan['failed_step']=command['name'];plan['exit_code']=code
    else:
        if command['layer']:
            verify_layer(command['folder'],command['layer'],full=False)
            mpath=Path(command['folder'])/'manifesto.json'
            m=read_json(mpath);m['crs_confirmation']=plan.get('crs_confirmation',{});write_json(mpath,m)
            key=Path(command['folder']).relative_to(Path(plan['run'])).as_posix()
            plan.setdefault('manifests',{})[key]=sha256(Path(command['folder'])/'manifesto.json')
        else:
            root=Path(plan['run'])
            for f in (root/'preparacao').glob('*/entrada.geojson'):
                if digest_cached(f,False)!=read_json(f.parent/'conversao.json')['output_sha256']:
                    raise ValueError('Conversão alterada antes do congelamento.')
            plan['frozen']['preparacao']=inventory(root/'preparacao',full=False)
        plan['completed'].append(command['name'])
        plan['status']='completed' if index==len(plan['commands'])-1 else 'running'
    if plan['status']=='completed':
        for relative,pin in plan.get('manifests',{}).items():
            verify_layer(Path(plan['run'])/relative,int(relative[-1]),pin,full=True)
    cache_save(plan['run'])
    plan['updated']=now();write_json(Path(plan['run'])/'sessao.json',plan)


def compare_runs(original,reproduced):
    a,b=Path(original),Path(reproduced)
    pa,pb=read_json(a/'sessao.json'),read_json(b/'sessao.json')
    layers={}
    for key in sorted(set(pa.get('layers_relative',{}))|set(pb.get('layers_relative',{}))):
        ra=pa.get('layers_relative',{}).get(key);rb=pb.get('layers_relative',{}).get(key)
        ia=inventory(a/ra) if ra else {};ib=inventory(b/rb) if rb else {}
        metadata={n:dict(original=ia.get(n),reproduzido=ib.get(n)) for n in set(ia)|set(ib) if (Path(n).name=='manifesto.json' or Path(n).name.endswith('_manifesto.json')) and ia.get(n)!=ib.get(n)}
        excluded={'manifesto.json','custo_execucao.json','custos.csv'}
        raw_a={n:h for n,h in ia.items() if Path(n).name not in excluded and not Path(n).name.endswith('_manifesto.json')}
        raw_b={n:h for n,h in ib.items() if Path(n).name not in excluded and not Path(n).name.endswith('_manifesto.json')}
        byte_changes=[n for n in sorted(set(raw_a)|set(raw_b)) if raw_a.get(n)!=raw_b.get(n)]
        ignored=sorted(n for n in set(ia)|set(ib) if Path(n).name in excluded or Path(n).name.endswith('_manifesto.json'))
        ia={n:comparison_digest(a/ra/n) for n in raw_a}
        ib={n:comparison_digest(b/rb/n) for n in raw_b}
        changes=[dict(file=n,status='ausente' if n not in ib else 'adicionado' if n not in ia else 'alterado',
                      original=ia.get(n),reproduzido=ib.get(n)) for n in sorted(set(ia)|set(ib)) if ia.get(n)!=ib.get(n)]
        layers[key]=dict(status='diferenças' if changes else 'idêntico',differences=changes,manifest_metadata_differences=metadata,byte_differences=byte_changes,ignored_files=ignored,byte_identical=not byte_changes)
    ea,eb=pa.get('environment',{}),pb.get('environment',{})
    def diff(x,y,prefix=''):
        out=[]
        for k in sorted(set(x)|set(y)):
            path=prefix+k
            if isinstance(x.get(k),dict) and isinstance(y.get(k),dict):out.extend(diff(x[k],y[k],path+'.'))
            elif x.get(k)!=y.get(k):out.append(dict(field=path,original=x.get(k),reproduzido=y.get(k)))
        return out
    return dict(byte_identical=all(v['byte_identical'] for v in layers.values()),status='idêntico' if all(v['status']=='idêntico' for v in layers.values()) else 'diferenças',
                layers=layers,environment_differences=diff(ea,eb),
                criterion='Comparação canônica JSON: ignora elapsedMs/run_id, id/created na raiz de projeto.json e arquivos de custo/manifesto (inclusive cópias upstream); normaliza templates vazios e separa recursos do encoder. byte_identical refere-se aos demais arquivos sem normalização; não implica validade científica.')


def link_or_copy(source,target):
    try:
        os.link(source,target)
        return str(target)
    except OSError:
        return shutil.copy2(source,target)


def comparison_digest(path):
    """Normalização restrita; nunca remove IDs científicos de registros."""
    path=Path(path)
    if path.suffix.lower()=='.csv':
        try:
            with path.open(encoding='utf-8-sig',newline='') as f:
                reader=csv.DictReader(f)
                if not set(reader.fieldnames or []) & {'run_id','elapsedMs'}:return sha256(path)
                rows=[{k:v for k,v in row.items() if k not in ('run_id','elapsedMs')} for row in reader]
            return hashlib.sha256(json.dumps(rows,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
        except (UnicodeError,ValueError):return sha256(path)
    if path.suffix.lower() not in ('.json','.geojson'):return sha256(path)
    try:obj=read_json(path)
    except (ValueError,UnicodeError):return sha256(path)
    def clean(value):
        if isinstance(value,dict):return {k:clean(v) for k,v in value.items() if k not in ('elapsedMs','run_id')}
        if isinstance(value,list):return [clean(x) for x in value]
        return value
    obj=clean(obj)
    if path.name in ('anotacoes_modelo.json','anotacoes_primeiro_id.json') and isinstance(obj,dict):
        annotations=obj.get('annotations',[])
        if annotations and all(a.get('evaluator')=='PREENCHER' and not a.get('reason') and all(c.get('value')=='EI' and not c.get('note') and not c.get('evidence') for c in a.get('criteria',[])) for a in annotations):
            obj.pop('project_id',None)
            for a in annotations:a.pop('id',None);a.pop('time',None)
    if path.name=='experimentos.json' and isinstance(obj,dict):
        obj.pop('encoder_resources',None)  # Custos medidos; arquivos/modelos continuam comparados.
    if path.name=='projeto.json' and isinstance(obj,dict):
        obj.pop('id',None);obj.pop('created',None)
    return hashlib.sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def anonymized_copy(run,target):
    """Redação de caminhos operacionais; não anonimiza o conteúdo científico."""
    # Hard links para bytes inalterados, substituição atômica para textos redigidos.
    # staging fica no mesmo volume; não duplica bases grandes.
    shutil.copytree(run,target,copy_function=link_or_copy,
                    ignore=lambda directory,names:[n for n in names if ignored_path(Path(directory)/n)])
    plan=read_json(target/'sessao.json')
    replacements={str(Path(run).resolve()):'/RUN',str(Path.home()):'/HOME',sys.executable:'/PYTHON'}
    if plan.get('run'):replacements[plan['run']]='/RUN'
    if plan.get('settings',{}).get('output'):replacements[plan['settings']['output']]='/OUTPUT'
    for envkey in ('environment','original_environment'):
        exe=plan.get(envkey,{}).get('executable')
        if exe:replacements[exe]='/PYTHON'
    for i,origin in enumerate(plan.get('origins',[])):
        if origin.get('source'):replacements[origin['source']]=f'/SOURCE_{i}'
    def redact(value):
        if isinstance(value,str):
            for old,new in sorted(replacements.items(),key=lambda x:-len(x[0])):
                value=value.replace(old,new).replace(old.replace(chr(92),'/'),new)
            return value
        if isinstance(value,list):return [redact(v) for v in value]
        if isinstance(value,dict):return {k:redact(v) for k,v in value.items()}
        return value
    import getpass
    scanned=[];residual=[];binary=[]
    tokens=[str(Path.home()),getpass.getuser()]
    for f in target.rglob('*'):
        if not f.is_file():continue
        rel=f.relative_to(target)
        # Detectar texto por decodificação, inclusive extensões não previstas.
        with f.open('rb') as probe:head=probe.read(4096)
        encoding='utf-16' if head.startswith((b'\xff\xfe',b'\xfe\xff')) else 'utf-8-sig' if head.startswith(b'\xef\xbb\xbf') else 'utf-8'
        if encoding=='utf-8' and f.suffix.lower() in ('.csv','.tsv','.txt','.log'):
            import codecs
            try:codecs.getincrementaldecoder('utf-8')().decode(head,final=False)
            except UnicodeError:encoding='latin-1'
        if b'\x00' in head and encoding!='utf-16':binary.append(rel.as_posix());continue
        if any(x in rel.parts for x in ('entradas','codigo','config')):
            try:
                with f.open(encoding=encoding) as stream:
                    found=False
                    for line in stream:
                        found=found or any(token.casefold() in line.casefold() for token in tokens if token)
                scanned.append(rel.as_posix())
                if found:residual.append(rel.as_posix())
            except UnicodeError:binary.append(rel.as_posix())
            continue
        temp=f.with_name(f.name+'.redacting')
        try:
            with f.open(encoding=encoding) as src,temp.open('w',encoding=encoding) as dst:
                for line in src:
                    value=line
                    if not any(x in rel.parts for x in ('entradas','codigo','config')):
                        for old,new in sorted(replacements.items(),key=lambda x:-len(x[0])):
                            for variant in {old,old.replace(chr(92),'/'),json.dumps(old)[1:-1]}:
                                value=value.replace(variant,new)
                    dst.write(value)
            scanned.append(rel.as_posix())
            with temp.open(encoding=encoding) as stream:
                if any(any(token.casefold() in line.casefold() for token in tokens if token) for line in stream):
                    residual.append(rel.as_posix())
            if not any(x in rel.parts for x in ('entradas','codigo','config')):os.replace(temp,f)
        except UnicodeError:binary.append(rel.as_posix())
        finally:
            if temp.exists():temp.unlink()
    for f in (target/'preparacao').glob('*/conversao.json'):
        obj=read_json(f);obj['output_sha256']=sha256(f.parent/'entrada.geojson');write_json(f,obj)
    for f in sorted(target.rglob('manifesto.json'),key=lambda p:len(p.parts),reverse=True):
        if any(x in f.relative_to(target).parts for x in ('entradas','codigo')):continue
        m=read_json(f)
        m['files']={k:sha256(f.parent/k.replace(chr(92),'/')) for k in m['files'] if not ignored_path(k)}
        write_json(f,m)
    plan=read_json(target/'sessao.json')
    plan['manifests']={k:sha256(target/k/'manifesto.json') for k in plan.get('manifests',{})}
    if 'preparacao' in plan.get('frozen',{}):plan['frozen']['preparacao']=inventory(target/'preparacao')
    plan['privacy']=dict(operational_paths_redacted=True,text_files_scanned=len(scanned),
        residual_files=residual,binary_files_not_scanned=binary,
        scope='Caminhos conhecidos redigidos nos textos de saída. Insumos e código preservados e examinados. Não garante anonimização de dados científicos.')
    write_json(target/'sessao.json',plan)


def export_package(run,destination,anonymize=False):
    recover_interrupted(run)
    with RunLock(run),RunLock(run,'.worker.lock'):
        if anonymize:
            original=read_json(Path(run)/'sessao.json')
            if original.get('frozen'):verify_frozen(original,run,verify_external=False)
            for relative,pin in original.get('manifests',{}).items():verify_layer(Path(run)/relative,int(relative[-1]),pin)
            with tempfile.TemporaryDirectory(dir=Path(run).parent) as tmp:
                staged=Path(tmp)/"run";anonymized_copy(Path(run),staged)
                return _export_package_unlocked(staged,destination,verify_external=False)
        return _export_package_unlocked(run,destination,verify_external=False)


def _export_package_unlocked(run,destination,verify_external=False):
    run=require_path(run,'pasta da execução',True);dest=Path(destination).resolve()
    if dest.is_relative_to(run):raise ValueError('Salve o ZIP fora da pasta da execução.')
    # Recuperação só ocorre quando ambas as travas do SO estão livres.
    plan=read_json(run/'sessao.json')
    if plan.get('frozen'):verify_frozen(plan,run,verify_external)
    for command in plan['commands']:
        if command['layer'] and command['name'] in plan['completed']:
            relative=Path(command.get('folder_relative') or Path(command['folder']).relative_to(Path(plan['run'])))
            expected=plan.get('manifests',{}).get(relative.as_posix())
            if not expected:raise ValueError('Hash do manifesto não registrado na sessão.')
            verify_layer(run/relative,command['layer'],expected)
    files=sorted(f for f in run.rglob('*') if f.is_file() and not ignored_path(f))
    if any(f.is_symlink() for f in run.rglob('*')):raise ValueError('Links simbólicos não podem ser exportados.')
    inventory={str(f.relative_to(run)).replace(os.sep,'/'):sha256(f) for f in files}
    if 'EXPORT_MANIFEST.json' in inventory:raise ValueError('Nome EXPORT_MANIFEST.json reservado.')
    dest.parent.mkdir(parents=True,exist_ok=True)
    fd,temp=tempfile.mkstemp(prefix='geoaudit_',suffix='.zip',dir=dest.parent);os.close(fd)
    try:
        with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED,allowZip64=True) as z:
            for f in files:z.write(f,str(f.relative_to(run)).replace(os.sep,'/'))
            z.writestr('EXPORT_MANIFEST.json',json.dumps(dict(created=now(),status=plan['status'],files=inventory,
                warnings=['Pesos externos não verificados na exportação; reexecução exige arquivos com os hashes registrados.'] if any(o.get('kind')=='external' for o in plan.get('origins',[])) else [],privacy=plan.get('privacy',{}),
                note='Resultados parciais permanecem identificados como failed/cancelled/interrupted. Hashes detectam alterações; não são assinatura digital.'),ensure_ascii=False,indent=2))
        with zipfile.ZipFile(temp) as z:
            if z.testzip() is not None:raise ValueError('Falha de integridade do ZIP.')
            for name,expected in inventory.items():
                h=hashlib.sha256()
                with z.open(name) as f:
                    for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
                if h.hexdigest()!=expected:raise ValueError('Arquivo mudou durante exportação: '+name)
        os.replace(temp,dest)
    finally:
        if Path(temp).exists():Path(temp).unlink()
    return dict(path=str(dest),sha256=sha256(dest),files=len(inventory),bytes=dest.stat().st_size,status=plan['status'],privacy=plan.get('privacy',{}))


def run_headless(plan):
    """Mesmo plano usado pela janela, útil para verificar e reproduzir integração."""
    import subprocess
    with RunLock(plan['run']):
        try:
            verify_frozen(plan)
            for i,command in enumerate(plan['commands']):
                verify_frozen(plan,full=False)
                plan.update(status='running',updated=now());write_json(Path(plan['run'])/'sessao.json',plan)
                env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','PYTHONUTF8':'1','PYTHONUNBUFFERED':'1','PYTHONHASHSEED':str(plan['seeds']['process'])}
                p=subprocess.run(resolved_command(command,plan['run']),capture_output=True,text=True,encoding='utf-8',errors='replace',env=env)
                Path(plan['run'],'logs',f'{i:02}.txt').write_text(p.stdout+p.stderr,encoding='utf-8')
                finish_step(plan,i,p.returncode)
                if p.returncode:raise RuntimeError(command['name']+': '+p.stdout+p.stderr)
        except BaseException as e:
            if plan['status']!='failed':plan['status']='interrupted'
            plan.update(error=str(e),updated=now());write_json(Path(plan['run'])/'sessao.json',plan)
            raise
    return plan


def dispatch_worker(script,args):
    import runpy,random
    script=Path(script).resolve();root=script.parent.parent
    if script.name not in ('laboratorio.py','camada1.py','camada2.py','camada3.py') or script.parent.name!='codigo':
        raise ValueError('Motor deve pertencer à cópia de código da execução.')
    with RunLock(root,'.worker.lock'):
        plan=read_json(root/'sessao.json');verify_frozen(plan,root,full=False)
        for relative,pin in plan.get('manifests',{}).items():
            verify_layer(root/relative,int(relative[-1]),pin,full=False)
        for arg in args:
            path=Path(arg)
            if path.is_absolute() and path.is_relative_to(root/'preparacao') and path.name=='entrada.geojson' and path.exists():
                if digest_cached(path,False)!=read_json(path.parent/'conversao.json')['output_sha256']:
                    raise ValueError('Hash da conversão diverge antes da leitura.')
        random.seed(plan['seeds']['process'])
        try:
            import numpy as np
            np.random.seed(plan['seeds']['process'])
        except ImportError:pass
        if script.name=='camada3.py' and '--encoder' in args and args[args.index('--encoder')+1]=='clip':
            import torch
            torch.manual_seed(plan['seeds']['clip_torch'])
            if torch.cuda.is_available():torch.cuda.manual_seed_all(plan['seeds']['clip_torch'])
        cache_save(root)
        sys.argv=[str(script),*args]
        runpy.run_path(str(script),run_name='__main__')


def launch_gui():
    from PySide6 import QtCore,QtGui,QtWidgets
    Qt=QtCore.Qt

    class Task(QtCore.QThread):
        success=QtCore.Signal(object);failure=QtCore.Signal(str)
        def __init__(self,fn):super().__init__();self.fn=fn
        def run(self):
            try:self.success.emit(self.fn())
            except Exception as e:self.failure.emit(str(e))

    class PathField(QtWidgets.QWidget):
        def __init__(self,directory=False,mixed=False,filter='Todos os arquivos (*)'):
            super().__init__();self.edit=QtWidgets.QLineEdit();self.directory=directory;self.filter=filter
            layout=QtWidgets.QHBoxLayout(self);layout.setContentsMargins(0,0,0,0);layout.addWidget(self.edit,1)
            b=QtWidgets.QPushButton('Escolher');b.clicked.connect(self.choose);layout.addWidget(b)
            if mixed:
                b=QtWidgets.QPushButton('Pasta');b.clicked.connect(self.folder);layout.addWidget(b)
        def choose(self):
            if self.directory:return self.folder()
            p,_=QtWidgets.QFileDialog.getOpenFileName(self,'Selecionar arquivo',self.edit.text(),self.filter)
            if p:self.edit.setText(p)
        def folder(self):
            p=QtWidgets.QFileDialog.getExistingDirectory(self,'Selecionar pasta',self.edit.text())
            if p:self.edit.setText(p)
        def text(self):return self.edit.text().strip()
        def setText(self,value):self.edit.setText(str(value))

    class GeometryView(QtWidgets.QGraphicsView):
        def __init__(self):
            super().__init__();self.data_bounds=None
            self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            self.setDragMode(QtWidgets.QGraphicsView.DragMode.ScrollHandDrag)
        def fit_data(self):
            if self.data_bounds and not self.data_bounds.isEmpty():
                self.fitInView(self.data_bounds,Qt.AspectRatioMode.KeepAspectRatio)
        def resizeEvent(self,event):super().resizeEvent(event);self.fit_data()
        def showEvent(self,event):super().showEvent(event);QtCore.QTimer.singleShot(0,self.fit_data)
        def wheelEvent(self,event):
            factor=1.2 if event.angleDelta().y()>0 else 1/1.2
            self.scale(factor,factor);event.accept()
        def mouseDoubleClickEvent(self,event):self.fit_data();event.accept()

    class Window(QtWidgets.QMainWindow):
        def __init__(self):
            super().__init__();self.setWindowTitle('GeoAudit Local '+VERSION+' • Laboratório de três camadas');self.resize(1220,870)
            self.setMinimumSize(860,680);self.plan=None;self.index=0;self.tasks=[];self.fields={};self.busy=False;self.cancelled=False
            central=QtWidgets.QWidget();self.setCentralWidget(central);layout=QtWidgets.QVBoxLayout(central)
            title=QtWidgets.QLabel('GeoAudit Local');title.setObjectName('title');layout.addWidget(title)
            layout.addWidget(QtWidgets.QLabel('Auditoria de bases geoespaciais • três camadas independentes • processamento local'))
            self.tabs=QtWidgets.QTabWidget();layout.addWidget(self.tabs,1)
            self.base=self.page('Base e execução');self.layer1=self.page('Camada 1');self.layer2=self.page('Camada 2');self.layer3=self.page('Camada 3')
            self.build_base();self.build_c1();self.build_c2();self.build_c3();self.build_results()
            controls=QtWidgets.QHBoxLayout();self.all_button=QtWidgets.QPushButton('Executar as três camadas');self.all_button.setObjectName('primary');self.all_button.clicked.connect(lambda:self.start_run('all'));controls.addWidget(self.all_button)
            self.stop_button=QtWidgets.QPushButton('Cancelar execução');self.stop_button.setEnabled(False);self.stop_button.clicked.connect(self.cancel);controls.addWidget(self.stop_button)
            self.open_button=QtWidgets.QPushButton('Abrir resultados');self.open_button.clicked.connect(self.open_results);controls.addWidget(self.open_button)
            self.export_button=QtWidgets.QPushButton('Exportar pacote ZIP');self.export_button.clicked.connect(self.export);controls.addWidget(self.export_button);layout.addLayout(controls)
            self.progress=QtWidgets.QProgressBar();self.progress.setRange(0,100);self.progress.setValue(0);layout.addWidget(self.progress)
            self.status=QtWidgets.QLabel('Pronto. Selecione uma base de polígonos ou use a amostra sintética.');self.status.setWordWrap(True);layout.addWidget(self.status)
            self.log=QtWidgets.QPlainTextEdit();self.log.setReadOnly(True);self.log.setMaximumBlockCount(3000);self.log.setMaximumHeight(125);self.log.setPlaceholderText('O andamento da execução aparecerá aqui.');layout.addWidget(self.log)
            self.process=QtCore.QProcess(self);self.process.setProcessChannelMode(QtCore.QProcess.ProcessChannelMode.MergedChannels)
            env=QtCore.QProcessEnvironment.systemEnvironment();env.insert('PYTHONUTF8','1');env.insert('PYTHONUNBUFFERED','1');self.process.setProcessEnvironment(env)
            self.process.readyReadStandardOutput.connect(self.read_output);self.process.finished.connect(self.step_finished);self.process.errorOccurred.connect(self.process_error)
            self.logfile=None;self.fields['output'].setText(Path.home()/'GeoAudit_Resultados')
        def page(self,title):
            scroll=QtWidgets.QScrollArea();scroll.setWidgetResizable(True);body=QtWidgets.QWidget();form=QtWidgets.QFormLayout(body);form.setFieldGrowthPolicy(QtWidgets.QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
            form.setContentsMargins(20,18,20,18);form.setVerticalSpacing(12);scroll.setWidget(body);self.tabs.addTab(scroll,title);return form
        def field(self,form,key,label,kind='text',choices=None,value=None,filter='Todos os arquivos (*)',tip=''):
            if kind in ('file','dir','mixed'):w=PathField(directory=kind=='dir',mixed=kind=='mixed',filter=filter)
            elif kind=='combo':w=QtWidgets.QComboBox();w.addItems(choices)
            elif kind=='check':w=QtWidgets.QCheckBox();w.setChecked(bool(value))
            elif kind=='int':w=QtWidgets.QSpinBox();w.setRange(2,100000);w.setValue(int(value or 15))
            elif kind=='float':w=QtWidgets.QDoubleSpinBox();w.setRange(0,1e12);w.setDecimals(4);w.setValue(float(value or 0))
            else:w=QtWidgets.QLineEdit();w.setText(str(value or ''))
            if tip:w.setToolTip(tip)
            self.fields[key]=w;form.addRow(label,w);return w
        def note(self,form,text):
            label=QtWidgets.QLabel(text);label.setWordWrap(True);label.setObjectName('note');form.addRow(label)
        def button(self,form,text,fn):
            b=QtWidgets.QPushButton(text);b.clicked.connect(fn);form.addRow(b);return b
        def build_base(self):
            f=self.base;self.note(f,'Fontes livres: OSM de qualquer município, CAR, cadastros municipais, bases ambientais e outras camadas de polígonos. A origem dos dados não fica presa a uma cidade.')
            self.field(f,'input','Arquivo da base','file',filter=VECTOR_FILTER)
            row=QtWidgets.QWidget();h=QtWidgets.QHBoxLayout(row);h.setContentsMargins(0,0,0,0)
            for text,fn in [('Usar amostra sintética',self.sample),('Inspecionar arquivo',self.inspect_input)]:b=QtWidgets.QPushButton(text);b.clicked.connect(fn);h.addWidget(b)
            f.addRow(row)
            self.field(f,'source_name','Nome da fonte ou conjunto')
            self.field(f,'dataset_stage','Estado da base','combo',choices=['unknown','raw','preprocessed','synthetic'])
            self.field(f,'vector_layer','Camada do GeoPackage',tip='Obrigatória quando houver mais de uma camada vetorial. Use Inspecionar arquivo para listar os nomes.')
            self.field(f,'id_col','Campo de identificador',tip='Atributo único e persistente. @feature usa o ID GeoJSON; vazio usa a ordem da entrada.')
            self.field(f,'source_crs','CRS de origem se necessário',tip='Ex.: EPSG:4674. Declara a origem; não reprojeta e não deve ser adivinhado.')
            self.field(f,'confirm_crs_override','Confirmo substituir CRS embutido pelo declarado (sem reprojetar)','check')
            self.field(f,'metric_crs','CRS métrico opcional',tip='Vazio: seleção UTM controlada pelo recorte. Não existe projeção universal para todo o Brasil.')
            self.field(f,'output','Pasta para novas execuções','dir')
            self.note(f,'GeoJSON, GeoPackage e Shapefile (.shp, .shx, .dbf e CRS conhecido). A aplicação converte Shapefile sem solicitar reparos e preserva os originais. Não analisa rasters ou redes de linhas nesta interface.')
        def build_c1(self):
            f=self.layer1;self.note(f,'Verifica geometrias, duplicações e sobreposições. A limpeza é rastreável e os reparos propostos exigem aceitação explícita por ID.')
            self.field(f,'min_area','Limiar de área em m²','float',value=10)
            self.field(f,'overlap','Tolerância de sobreposição em m²','float',value=.01)
            self.field(f,'required','Atributos obrigatórios',tip='Nomes separados por vírgula.')
            self.field(f,'repair','Proposta de reparo','combo',choices=['none','make_valid','buffer_zero'])
            self.field(f,'accepted','IDs de reparos aceitos',tip='Após revisar propostas: IDs separados por vírgula. Os padrões de limpeza não dependem desta lista.')
            self.field(f,'remove_small','Quarentenar abaixo do limiar','check')
            self.field(f,'audit_only','Somente auditar sem limpar','check')
            self.field(f,'topology','Topologia poligonal adicional','combo',choices=['nenhuma','rook','queen'])
            self.field(f,'mask','Máscara de cobertura esperada','file',filter=VECTOR_FILTER)
            self.field(f,'mask_crs','CRS da máscara se necessário')
            self.field(f,'advanced1','Configuração JSON avançada','file',filter='JSON (*.json)')
            self.note(f,'O JSON avançado sobrescreve os parâmetros dos campos. Nele é possível configurar limits e as demais opções do motor. Padrão: 100 mil feições; não aumenta limites nem amostra a análise automaticamente.')
            self.button(f,'Executar somente a Camada 1',lambda:self.start_run('c1'))
        def build_c2(self):
            f=self.layer2;self.note(f,'Na sequência completa, utiliza a saída C1. Na execução individual, escolha uma pasta C1 anterior ou outro vetor. Alertas não confirmam erros.')
            self.field(f,'c2_input','Entrada individual da Camada 2','mixed',filter=VECTOR_FILTER)
            self.field(f,'z','Limiar Z-score','float',value=3)
            self.field(f,'iqr','Multiplicador IQR','float',value=1.5)
            self.field(f,'k','Vizinhos LOF','int',value=15)
            self.field(f,'contamination','Contaminação LOF',value='auto',tip='auto ou fração entre 0 e 1; declare antes do teste.')
            self.field(f,'spatial','Incluir componente espacial','check')
            self.field(f,'rules','Regras de atributos JSON','file',filter='JSON (*.json)')
            self.field(f,'labels','Rótulos independentes CSV','file',filter='CSV (*.csv)')
            self.field(f,'reference','Descrição da referência JSON','file',filter='JSON (*.json)')
            self.field(f,'advanced2','Configuração JSON avançada','file',filter='JSON (*.json)')
            self.button(f,'Executar somente a Camada 2',lambda:self.start_run('c2'))
        def build_c3(self):
            f=self.layer3;self.note(f,'GIS, SHS e RMI permanecem separados. Preparar cria modelos de evidências e anotações; não treina modelos nem inventa avaliações humanas.')
            self.field(f,'c3_input','Entrada individual da Camada 3','mixed',filter='Projeto JSON (*.json)')
            self.field(f,'c3_mode','Modo da Camada 3','combo',choices=['preparar','avaliar','experimentos'])
            self.field(f,'annotations','Anotações A B final','file',filter='JSON (*.json)')
            self.field(f,'partitions','Partições por grupo','file',filter='CSV (*.csv)')
            self.field(f,'evidence','Pacote de evidências','file',filter='JSON (*.json)')
            self.field(f,'predictions','Previsões externas opcionais','file',filter='CSV (*.csv)')
            self.field(f,'encoder','Encoder de imagem','combo',choices=['descritores','clip'])
            self.field(f,'clip_dir','Pesos locais CLIP','dir')
            self.field(f,'clip_reference','Referenciar pesos por hash, sem copiar','check')
            self.field(f,'advanced3','Configuração JSON avançada','file',filter='JSON (*.json)')
            self.note(f,'Experimentos exige evidências, anotações e partições. Descritores visuais são uma baseline simples, não CLIP/VLM. CLIP exige instalação adicional e pesos locais. As imagens não são enviadas para serviços externos.')
            self.button(f,'Executar somente a Camada 3',lambda:self.start_run('c3'))
        def build_results(self):
            page=QtWidgets.QWidget();v=QtWidgets.QVBoxLayout(page);self.tabs.addTab(page,'Resultados')
            row=QtWidgets.QHBoxLayout();b=QtWidgets.QPushButton('Carregar execução anterior');b.clicked.connect(self.load_run);row.addWidget(b)
            self.file_combo=QtWidgets.QComboBox();self.file_combo.currentIndexChanged.connect(self.preview);row.addWidget(self.file_combo,1);v.addLayout(row)
            self.preview_note=QtWidgets.QLabel('As tabelas de cada camada aparecerão após a execução.');self.preview_note.setWordWrap(True);v.addWidget(self.preview_note)
            self.views=QtWidgets.QTabWidget();v.addWidget(self.views,1)
            self.table=QtWidgets.QTableWidget();self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers);self.table.setAlternatingRowColors(True);self.views.addTab(self.table,'Tabela')
            self.text=QtWidgets.QPlainTextEdit();self.text.setReadOnly(True);self.views.addTab(self.text,'Conteúdo')
            self.map=GeometryView();self.scene=QtWidgets.QGraphicsScene();self.map.setScene(self.scene);self.map.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing);self.views.addTab(self.map,'Prévia geométrica')
            self.note_results=QtWidgets.QLabel('Prévia limitada para leitura. Os arquivos exportados contêm todos os resultados.');self.note_results.setWordWrap(True);v.addWidget(self.note_results)
        def val(self,key):
            w=self.fields[key]
            if isinstance(w,QtWidgets.QCheckBox):return w.isChecked()
            if isinstance(w,QtWidgets.QComboBox):return w.currentText()
            if isinstance(w,(QtWidgets.QSpinBox,QtWidgets.QDoubleSpinBox)):return w.value()
            return w.text().strip()
        def settings(self):
            keys=['input','source_name','dataset_stage','vector_layer','id_col','source_crs','metric_crs','output','audit_only','topology','mask','mask_crs','advanced1','advanced2','advanced3','c2_input','c3_input','rules','labels','reference','annotations','partitions','evidence','predictions','encoder','clip_dir','clip_reference','c3_mode','confirm_crs_override']
            s={k:self.val(k) for k in keys}
            s['params1']=dict(minArea=self.val('min_area'),overlapTolerance=self.val('overlap'),requiredFields=[x.strip() for x in self.val('required').split(',') if x.strip()],repair_method=self.val('repair'),repair_accept_ids=[x.strip() for x in self.val('accepted').split(',') if x.strip()],removeSmall=self.val('remove_small'))
            c=self.val('contamination');s['params2']=dict(z=self.val('z'),iqr=self.val('iqr'),k=self.val('k'),contamination='auto' if c=='auto' else float(c),spatial=self.val('spatial'));return s
        def sample(self):
            self.fields['input'].setText(APP_DIR/'amostras/amostra_sintetica.geojson');self.fields['source_name'].setText('Controle sintético de software');self.fields['dataset_stage'].setCurrentText('synthetic')
        def task(self,fn,done):
            t=Task(fn);self.tasks.append(t);t.success.connect(done);t.failure.connect(self.error);t.finished.connect(lambda:self.tasks.remove(t));t.start()
        def error(self,message):
            self.status.setText('Não foi possível concluir: '+str(message));QtWidgets.QMessageBox.warning(self,'GeoAudit',str(message))
        def inspect_input(self):
            try:path=require_path(self.val('input'),'base')
            except Exception as e:self.error(e);return
            def inspect():
                import pyogrio
                layers=pyogrio.list_layers(path);info=[]
                for name,typ in layers:
                    if typ is None:continue
                    i=pyogrio.read_info(path,layer=name)
                    info.append(f"Camada: {name}\nTipo: {typ}\nFeições: {i['features']}\nCRS: {i['crs']}\nCampos: {', '.join(map(str,i['fields']))}")
                return '\n\n'.join(info)
            self.task(inspect,lambda text:QtWidgets.QMessageBox.information(self,'Metadados da base',text))
        def set_busy(self,busy):
            self.busy=busy;self.all_button.setEnabled(not busy);self.export_button.setEnabled(not busy);self.stop_button.setEnabled(busy)
            for i in range(4):self.tabs.widget(i).setEnabled(not busy)
        def start_run(self,mode):
            if self.busy:return
            try:s=self.settings()
            except Exception as e:self.error(e);return
            self.set_busy(True);self.stop_button.setEnabled(False);self.status.setText('Preparando execução e preservando as entradas…');self.log.clear();self.progress.setRange(0,0)
            def ready(plan):
                self.plan=plan;self.index=0;self.cancelled=False
                for warning in plan.get('warnings',[]):self.log.appendPlainText('AVISO: '+warning)
                try:self.run_lock=RunLock(plan['run']).acquire();self.next_step()
                except Exception as e:failed(str(e))
            def failed(message):self.set_busy(False);self.progress.setRange(0,100);self.error(message)
            t=Task(lambda:make_plan(s,mode));self.tasks.append(t);t.success.connect(ready);t.failure.connect(failed);t.finished.connect(lambda:self.tasks.remove(t));t.start()
        def next_step(self):
            self.stop_button.setEnabled(True)
            t=Task(lambda:verify_frozen(self.plan,full=self.index==0));self.tasks.append(t)
            t.success.connect(lambda _:self.launch_step());t.failure.connect(lambda msg:(self.log.appendPlainText(msg),self.step_finished(-1,None)))
            t.finished.connect(lambda:self.tasks.remove(t));t.start()
        def launch_step(self):
            cmd=self.plan['commands'][self.index];self.plan['status']='running';write_json(Path(self.plan['run'])/'sessao.json',self.plan)
            self.status.setText(f"Etapa {self.index+1}/{len(self.plan['commands'])}: {cmd['name']}")
            self.log.appendPlainText('\n'+cmd['name']);self.logfile=open(Path(self.plan['run'])/'logs'/f'{self.index:02}.txt','a',encoding='utf-8')
            args=resolved_command(cmd,self.plan['run'])
            env=self.process.processEnvironment();env.insert('PYTHONDONTWRITEBYTECODE','1');env.insert('PYTHONHASHSEED',str(self.plan['seeds']['process']));self.process.setProcessEnvironment(env)
            self.process.setProgram(args[0]);self.process.setArguments(args[1:]);self.process.start()
        def read_output(self):
            data=bytes(self.process.readAllStandardOutput()).decode('utf-8',errors='replace')
            if self.logfile:self.logfile.write(data);self.logfile.flush()
            self.log.insertPlainText(data);bar=self.log.verticalScrollBar();bar.setValue(bar.maximum())
        def process_error(self,error):
            if error==QtCore.QProcess.ProcessError.FailedToStart:self.step_finished(-1,None)
        def step_finished(self,code,_status):
            if not self.busy:return
            self.read_output()
            if self.logfile:self.logfile.close();self.logfile=None
            self.stop_button.setEnabled(False)
            def finish():
                try:
                    if self.cancelled:
                        self.plan['status']='cancelled';write_json(Path(self.plan['run'])/'sessao.json',self.plan)
                    else:finish_step(self.plan,self.index,code)
                    return code
                except Exception as e:
                    self.plan.update(status='failed',error=str(e));write_json(Path(self.plan['run'])/'sessao.json',self.plan)
                    return -1
            t=Task(finish);self.tasks.append(t);t.success.connect(self.finish_ready)
            t.finished.connect(lambda:self.tasks.remove(t));t.start()
        def finish_ready(self,code):
            if code==0 and not self.cancelled and self.index+1<len(self.plan['commands']):self.index+=1;self.next_step();return
            if getattr(self,'run_lock',None):self.run_lock.release()
            self.set_busy(False);self.progress.setRange(0,100);self.progress.setValue(100 if self.plan['status']=='completed' else 0)
            names={'completed':'Execução concluída','failed':'Execução interrompida por erro — consulte o registro','cancelled':'Execução cancelada — resultados parciais preservados','interrupted':'Execução interrompida — resultados parciais preservados'}
            self.status.setText(names.get(self.plan['status'],self.plan['status'])+' | '+self.plan['run']);self.refresh_results()
            for key,layer in [('c2_input','c1'),('c3_input','c2')]:
                if layer in self.plan['layers'] and Path(self.plan['layers'][layer],'manifesto.json').exists():self.fields[key].setText(self.plan['layers'][layer])
            self.tabs.setCurrentIndex(4)
        def cancel(self):
            if not self.busy or self.process.state()==QtCore.QProcess.ProcessState.NotRunning:return
            self.cancelled=True;self.process.terminate();QtCore.QTimer.singleShot(3000,lambda:self.process.kill() if self.cancelled and self.process.state()!=QtCore.QProcess.ProcessState.NotRunning else None)
        def load_run(self):
            if self.busy:return
            directory=QtWidgets.QFileDialog.getExistingDirectory(self,'Pasta contendo sessao.json')
            if not directory:return
            try:
                plan=load_run(directory)
                # Sessão movida: os arquivos exibidos são sempre relativos à pasta escolhida.
                old=Path(plan['run']);new=Path(directory).resolve();plan['run']=str(new)
                for c in plan['commands']:
                    if c.get('folder'):
                        rel=c.get('folder_relative') or Path(c['folder']).relative_to(old);c['folder']=str(new/rel)
                plan['layers']={k:str(new/v) for k,v in plan['layers_relative'].items()} if plan.get('layers_relative') else {k:str(new/Path(v).relative_to(old)) for k,v in plan['layers'].items()}
                self.plan=plan;self.refresh_results();self.status.setText('Execução carregada ('+plan['status']+'): '+directory)
            except Exception as e:self.error(e)
        def refresh_results(self):
            if not self.plan:return
            self.file_combo.blockSignals(True);self.file_combo.clear();run=Path(self.plan['run'])
            priority=['metricas.csv','resumo.csv','indicadores.csv','avaliacao_experimentos.csv']
            files=[p for p in run.rglob('*') if p.is_file() and p.suffix.lower() in ('.csv','.json','.geojson','.txt') and not any(part in ('entradas','anteriores','codigo') for part in p.relative_to(run).parts)]
            files.sort(key=lambda p:(0 if p.name in priority else 1,str(p.relative_to(run))))
            for f in files:self.file_combo.addItem(str(f.relative_to(run)),str(f))
            self.file_combo.blockSignals(False);self.preview()
        def preview(self):
            path=self.file_combo.currentData()
            self.preview_token=getattr(self,'preview_token',0)+1
            token=self.preview_token
            if not path:return
            p=Path(path);self.table.clear();self.table.setRowCount(0);self.table.setColumnCount(0);self.scene.clear();self.text.clear()
            if p.stat().st_size>20*1024*1024:self.preview_note.setText('Arquivo acima de 20 MiB: abra na pasta de resultados. Não foi truncado na análise/exportação.');return
            try:
                if p.suffix.lower()=='.csv':
                    with p.open(encoding='utf-8-sig',newline='') as f:
                        reader=csv.reader(f);header=next(reader,[]);rows=[]
                        for i,row in enumerate(reader):
                            if i==2000:break
                            rows.append(row)
                    self.table.setColumnCount(len(header));self.table.setHorizontalHeaderLabels(header);self.table.setRowCount(len(rows))
                    for i,row in enumerate(rows):
                        for j,value in enumerate(row[:len(header)]):self.table.setItem(i,j,QtWidgets.QTableWidgetItem(value))
                    self.table.resizeColumnsToContents()
                    for j in range(len(header)):self.table.setColumnWidth(j,min(350,max(100,self.table.columnWidth(j))))
                    self.preview_note.setText(f'{p.name} • prévia de até 2.000 linhas • {len(rows)} exibidas');self.views.setCurrentIndex(0)
                elif p.suffix.lower() in ('.json','.geojson'):
                    self.preview_note.setText('Carregando prévia…')
                    def prepare():
                        obj=read_json(p)
                        return (json.dumps(obj,ensure_ascii=False,indent=2)[:250000],obj)
                    task=Task(prepare)
                    if not hasattr(self,'preview_tasks'):self.preview_tasks=[]
                    self.preview_tasks.append(task)
                    def show(result):
                        if token!=self.preview_token:return
                        text,obj=result;self.text.setPlainText(text);self.views.setCurrentIndex(1)
                        self.preview_note.setText(p.name+' • prévia até 250.000 caracteres; arquivo completo preservado')
                        if isinstance(obj,dict) and obj.get('type')=='FeatureCollection':self.draw_map(obj)
                    task.success.connect(show)
                    task.failure.connect(lambda error:self.preview_note.setText(error) if token==self.preview_token else None)
                    task.finished.connect(lambda:self.preview_tasks.remove(task))
                    task.start()
                else:self.text.setPlainText(p.read_text(encoding='utf-8',errors='replace')[:250000]);self.views.setCurrentIndex(1)
            except Exception as e:self.preview_note.setText(str(e))
        def draw_map(self,fc):
            import math
            count=0;vertices=0;data_bounds=QtCore.QRectF()
            pen=QtGui.QPen(QtGui.QColor('#28678C'));pen.setCosmetic(True);pen.setWidthF(0)
            brush=QtGui.QBrush(QtGui.QColor(40,103,140,35))
            for feature in fc.get('features',[])[:5000]:
                g=feature.get('geometry') or {};kind=g.get('type');polys=[g.get('coordinates',[])] if kind=='Polygon' else g.get('coordinates',[]) if kind=='MultiPolygon' else []
                for poly in polys:
                    path=QtGui.QPainterPath();path.setFillRule(Qt.FillRule.OddEvenFill)
                    for ring in poly:
                        if not ring:continue
                        if vertices+len(ring)>100000:break
                        if any(len(pt)<2 or not all(isinstance(v,(int,float)) and math.isfinite(v) for v in pt[:2]) for pt in ring):continue
                        path.moveTo(float(ring[0][0]),-float(ring[0][1]))
                        for pt in ring[1:]:path.lineTo(float(pt[0]),-float(pt[1]))
                        path.closeSubpath();vertices+=len(ring)
                    self.scene.addPath(path,pen,brush);data_bounds=data_bounds.united(path.boundingRect())
                count+=1
                if vertices>=100000:break
            self.scene.setSceneRect(data_bounds);self.map.data_bounds=data_bounds;self.views.setCurrentIndex(2);QtCore.QTimer.singleShot(0,self.map.fit_data)
            self.preview_note.setText(f'Prévia geométrica sem mapa de fundo • até 5.000 feições/100.000 vértices • {count} registros visitados. Não altera a análise. Roda do mouse: zoom; duplo clique: enquadrar.')
        def open_results(self):
            if self.plan:QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(self.plan['run']))
            else:self.error('Execute uma camada ou carregue uma execução anterior.')
        def export(self):
            if not self.plan:self.error('Nenhuma execução selecionada.');return
            dest,_=QtWidgets.QFileDialog.getSaveFileName(self,'Exportar resultados e evidências',str(Path(self.plan['run']).with_suffix('.zip')),'ZIP (*.zip)')
            if not dest:return
            self.export_button.setEnabled(False);self.status.setText('Verificando integridade e preparando o ZIP…')
            def done(result):self.export_button.setEnabled(True);self.status.setText(f"Pacote exportado: {result['path']} • {result['files']} arquivos • estado {result['status']} • textos examinados: {result.get('privacy',{}).get('text_files_scanned',0)} • arquivos com resíduos: {len(result.get('privacy',{}).get('residual_files',[]))}")
            anonymize=QtWidgets.QMessageBox.question(self,'Privacidade','Redigir caminhos conhecidos nos textos de saída e verificar resíduos de pasta pessoal/usuário? Insumos e código serão preservados. O relatório indicará resíduos e arquivos binários não examinados; isso não anonimiza os dados científicos.')==QtWidgets.QMessageBox.StandardButton.Yes
            run_to_export=self.plan['run']
            t=Task(lambda:export_package(run_to_export,dest,anonymize));self.tasks.append(t);t.success.connect(done);t.failure.connect(lambda msg:(self.export_button.setEnabled(True),self.error(msg)));t.finished.connect(lambda:self.tasks.remove(t));t.start()
        def closeEvent(self,event):
            if self.tasks or any(t.isRunning() for t in getattr(self,'preview_tasks',[])):
                QtWidgets.QMessageBox.information(self,'Operação em andamento','Aguarde a preparação ou exportação terminar antes de fechar.');event.ignore();return
            if self.busy:
                reply=QtWidgets.QMessageBox.question(self,'Cancelar e fechar','A execução será cancelada e os resultados parciais serão preservados. Fechar?')
                if reply!=QtWidgets.QMessageBox.StandardButton.Yes:event.ignore();return
                self.cancelled=True;self.process.terminate()
                if not self.process.waitForFinished(3000):self.process.kill();self.process.waitForFinished(3000)
            event.accept()

    app=QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1]);app.setStyle('Fusion')
    app.setStyleSheet('QMainWindow{background:#f4f6f8;} QWidget{font-size:13px;color:#172a3a;} QLabel#title{font-size:25px;font-weight:600;} QLabel#note{color:#475869;} QPushButton{padding:7px 13px;} QPushButton#primary{background:#174d70;color:white;border-radius:4px;padding:9px 16px;} QTabWidget::pane{border:1px solid #ced7df;background:white;} QLineEdit,QComboBox,QSpinBox,QDoubleSpinBox{min-height:26px;} QPlainTextEdit,QTableWidget{background:white;}')
    window=Window();window.show()
    # Modo de captura interno: janela real renderizada em plataforma Qt offscreen.
    if os.environ.get('GEOAUDIT_SCREENSHOT'):
        window.sample()
        index=int(os.environ.get('GEOAUDIT_TAB','0'));window.tabs.setCurrentIndex(index)
        QtCore.QTimer.singleShot(500,lambda:(window.grab().save(os.environ['GEOAUDIT_SCREENSHOT']),app.quit()))
    return app.exec()


def main():
    if len(sys.argv)>2 and sys.argv[1]=='--motor':
        dispatch_worker(sys.argv[2],sys.argv[3:]);return 0
    if '--reexecutar' in sys.argv:
        p=argparse.ArgumentParser();p.add_argument('--reexecutar',required=True);p.add_argument('--saida',required=True)
        p.add_argument('--comparar',action='store_true');p.add_argument('--clip-dir')
        a=p.parse_args();result=replay(a.reexecutar,a.saida,a.comparar,a.clip_dir);print('Reexecução: '+result['run'])
        if a.comparar:print(json.dumps(result['comparison'],ensure_ascii=False,indent=2))
        return 0
    if '--recuperar' in sys.argv:
        p=argparse.ArgumentParser();p.add_argument('--recuperar',required=True)
        a=p.parse_args();print(recover_interrupted(a.recuperar)['status']);return 0
    if '--converter-shp' in sys.argv:
        p=argparse.ArgumentParser();p.add_argument('--converter-shp',nargs=2,required=True);p.add_argument('--crs')
        def cap(v):return None if v=='none' else int(v)
        p.add_argument('--confirmar-crs',action='store_true')
        p.add_argument('--max-features',type=cap,default=100000);p.add_argument('--max-bytes',type=cap,default=536870912)
        a=p.parse_args();convert_shp(*a.converter_shp,a.crs,a.max_features,a.max_bytes,a.confirmar_crs);return 0
    return launch_gui()

if __name__=='__main__':
    import multiprocessing
    multiprocessing.freeze_support()
    try:raise SystemExit(main())
    except Exception as e:
        print('Não foi possível iniciar/concluir: '+str(e),file=sys.stderr);raise SystemExit(1)
