"""CAMADA 1 — versão 3: auditoria geométrica, limpeza e topologia poligonal.

EXECUÇÃO
python camada1.py --entrada base.gpkg --camada edificios --id-col osm_id --saida resultados/c1
python camada1.py --entrada base.geojson --topologia rook --mascara recorte.geojson --saida resultados/c1_topologia

--id-col usa um atributo único e persistente; @feature usa o ID GeoJSON.
Sem --id-col, IDs dependem da ordem de entrada; não comparar reordenações.
--crs-metrico permite declarar projeção; auto UTM apenas para um fuso/hemisfério.
--somente-auditar preserva a base sem limpeza; não gera entrada limpa para C2.
Padrão: fecha anéis, remove vértices consecutivos repetidos e quarentena vazias/
duplicadas. Não remove polígonos pequenos nem aplica make_valid sem aprovação.

REPAROS
--config ajustes.json, por exemplo:
{"camada1":{"repair_method":"make_valid","repair_accept_ids":[]},"dataset":{"stage":"raw"}}
Revise propostas_reparo.json/candidatos_reparo.geojson; depois informe IDs aceitos
em repair_accept_ids e reexecute a mesma entrada em outra pasta. Buffer zero
é alternativa explícita. Tamanho/alteração de área não comprovam erro/correção.

TOPOLOGIA ADICIONAL
--topologia rook: polígonos se tocam por fronteira de comprimento > --contato-m.
--topologia queen: toque exato, inclusive vértice. Sem snapping implícito.
--mascara: domínio onde a cobertura seria esperada, com CRS conhecido;
--mascara-crs: declaração da referência da máscara, quando necessário.
Calcula componentes do grafo, adjacências, área somada, área da união e contagem
acima de 1.000 ha antes/depois. Lacunas são máscara menos união válida.
Inválidas excluídas tornam lacunas candidatas, não falhas confirmadas. Contatos,
sobreposições e componentes só são erros quando uma regra temática os proíbe.
Não valida conectividade de redes de linhas. Recortes sem máscara não têm teste
de lacunas. Não usa EPSG universal para todo o CAR.

SAÍDAS
resultado.json, base_limpa.geojson, quarentena.geojson, achados.csv,
limpeza_log.csv, propostas e métricas. Com topologia: topologia_adicional.json,
adjacencias_*.csv, lacunas_*.geojson (CRS métrico declarado) e
indicadores_antes_depois.csv. Custo do processo em custo_execucao.json.

INSTALAÇÃO (Python >= 3.10; Windows: use py em vez de python, se necessário)
python -m pip install "numpy>=1.24,<3" "shapely>=2,<3" "pyproj>=3.6,<4" "geopandas>=1,<2" "pyogrio>=0.8,<1" "scipy>=1.10,<2" "psutil>=5.9,<8"
Os scripts são autônomos: nenhum importa funções dos outros dois.
--saida deve apontar para pasta nova. Originais e código executado são copiados;
manifesto.json contém hashes, ambiente, parâmetros e identificação da execução.
GeoJSON sem declaração segue RFC 7946 (EPSG:4326); confirme a origem. Nunca
use --crs para fingir uma reprojeção. Medidas exigem CRS métrico adequado.
Entradas vetoriais: GeoJSON/GPKG; não importa SHP diretamente.
Limites padrão: 100 mil feições, 5 milhões de vértices, 2 milhões de pares,
512 MiB de arquivo; configuráveis em limits. Não é certificação de escala CAR.
Dados e saídas continuam em memória. Testes de software não validam a pesquisa.
--manual mostra estas instruções. Apenas os três .py são necessários como código;
dados, pesos de modelos e resultados experimentais são arquivos separados.
"""

from __future__ import annotations

import csv

import hashlib

import importlib.metadata

import json

import math

import platform

import re

from datetime import datetime, timezone

from pathlib import Path

from uuid import uuid4

VERSION = '3.0.0-python'

SOURCE_COMMIT = '92611f8bb9635427a21afbfec878fb41445973c7'

LIMITS = dict(bytes=512*1024*1024, features=100000, vertices=5000000, pairs=2000000)

def resolved_limits(overrides=None):
    cfg={**LIMITS,**(overrides or {})}
    if set(cfg)!=set(LIMITS):
        raise ValueError('Chaves de limits permitidas: '+', '.join(LIMITS))
    for k,v in cfg.items():
        if v is not None and (type(v) is not int or v<1):
            raise ValueError('Cada limite deve ser inteiro positivo ou null (sem teto configurado).')
    return cfg

def check_limit(count,key,limits=None):
    limit=resolved_limits(limits)[key]
    if limit is not None and count>limit:
        raise ValueError(f'Limite {key}={limit} excedido ({count}). Ajuste limits conscientemente ou recorte externamente; nada foi amostrado.')

def now():
    return datetime.now(timezone.utc).isoformat()

def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''):
            h.update(b)
    return h.hexdigest()

def plain(v):
    if isinstance(v, dict):
        return {str(k): plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [plain(x) for x in v]
    if hasattr(v, 'item'):
        return plain(v.item())
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v

def save_json(path, obj):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('w',encoding='utf-8') as f:
        json.dump(plain(obj),f,ensure_ascii=False,indent=2,allow_nan=False)

def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def save_csv(path, rows, fields=None):
    rows = list(rows)
    fields = fields or list(dict.fromkeys(k for r in rows for k in r)) or ['status']
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    def cell(x):
        if isinstance(x, (dict, list, tuple)):
            return json.dumps(plain(x), ensure_ascii=False)
        if isinstance(x, str) and re.match(r'^\s*[=+@-]', x):
            return "'" + x
        return plain(x)
    with open(path, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows({k: cell(v) for k, v in r.items()} for r in rows)

def environment():
    out = dict(python=platform.python_version(), system=platform.platform(), machine=platform.machine())
    out['packages'] = {}
    for p in ['numpy', 'pandas', 'shapely', 'pyproj', 'geopandas', 'pyogrio', 'scipy', 'scikit-learn', 'Pillow', 'psutil', 'joblib', 'torch', 'transformers']:
        try:
            out['packages'][p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            out['packages'][p] = None
    import shapely
    import pyproj
    out.update(geos=shapely.geos_version_string, proj=pyproj.proj_version_str)
    return out

def execution_folder(base):
    p = Path(base) / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid4().hex[:8])
    p.mkdir(parents=True, exist_ok=False)
    return p

def load_vector(path, crs=None, layer=None, limits=None):
    """GeoJSON cru preserva anéis abertos; GPKG exige camada inequívoca."""
    path = Path(path)
    check_limit(path.stat().st_size,'bytes',limits)
    if path.suffix.lower() in ('.json', '.geojson'):
        fc = load_json(path)
        if fc.get('type') == 'Feature':
            fc = dict(type='FeatureCollection', features=[fc], crs=fc.get('crs'))
        if fc.get('type') != 'FeatureCollection' or not fc.get('features'):
            raise ValueError('GeoJSON deve conter feições.')
        declared = (fc.get('crs') or {}).get('properties', {}).get('name')
        m = re.search(r'EPSG(?::|::|/0/)(\d+)', declared or '', re.I)
        detected = 'EPSG:' + m[1] if m else parse_crs(declared).to_string() if declared else 'EPSG:4326'
        basis = 'metadado' if declared else 'convenção RFC 7946; confirme a origem'
    elif path.suffix.lower() == '.gpkg':
        import geopandas as gpd
        layers = gpd.list_layers(path)
        names = layers.loc[layers.geometry_type.notna(), 'name'].tolist()
        if not layer and len(names) != 1:
            raise ValueError(f'Informe --camada. Disponíveis: {names}')
        layer = layer or names[0]
        if layer not in names:
            raise ValueError('Camada inexistente.')
        import pyogrio
        count=pyogrio.read_info(path,layer=layer)['features']
        if count>=0:
            check_limit(int(count),'features',limits)
        gdf = gpd.read_file(path, layer=layer)
        detected = str(gdf.crs) if gdf.crs else None
        # Não reprojetar implicitamente no serializador.
        fc = json.loads(gdf.to_json(drop_id=False, to_wgs84=False))
        # Como no importador GPKG do laboratório: IDs de origem por ordem, a partir de 1.
        for i, f in enumerate(fc['features']):
            f['id'] = i+1
        basis = 'metadado GeoPackage'
    else:
        raise ValueError('Use GeoJSON ou GeoPackage. SHP/raster não são importados neste porte.')
    if not fc['features']:
        raise ValueError('Entrada sem feições.')
    check_limit(len(fc['features']),'features',limits)
    if any(f.get('type') != 'Feature' for f in fc['features']):
        raise ValueError('Registro não é uma Feature.')
    if not (crs or detected):
        raise ValueError('CRS ausente. Informe --crs com evidência documental.')
    return fc, crs or detected, dict(layer=layer, crs_basis='declarado via CLI' if crs else basis,embedded_metadata=fc.get('lab_metadata'),limits=resolved_limits(limits))


import numpy as np

from pyproj import CRS, Transformer, Proj

from pyproj.exceptions import CRSError

def parse_crs(value):
    if value is None or str(value).strip()=='':
        raise ValueError('CRS ausente. Declare a referência de origem com evidência; ela não é inferida das coordenadas.')
    try:
        return CRS.from_user_input(value)
    except CRSError as exc:
        raise ValueError('CRS não reconhecido: '+str(value)) from exc

def resolve_metric(points_geo, requested=None, max_scale_error=.01):
    """Auto somente para um fuso/hemisfério UTM; não adivinha CRS de entrada.

    points_geo já deve estar em WGS84. Mede fatores de escala lineares em todos
    os vértices em blocos; isto não é um teste de acurácia posicional.
    """
    if not math.isfinite(max_scale_error) or not 0<max_scale_error<1:
        raise ValueError('max_scale_error deve estar em (0,1).')
    pts=np.asarray(points_geo,dtype=float)
    if pts.size==0:
        pts=np.empty((0,2))
    if len(pts) and (pts.ndim!=2 or pts.shape[1]!=2 or not np.isfinite(pts).all()):
        raise ValueError('Coordenadas geográficas não finitas.')
    if requested in (None,'','auto'):
        if not len(pts):
            # Sem geometrias não há medida; não escolher fuso arbitrariamente.
            return dict(crs=None,wkt=None,source='unavailable',bounds=None,
                        max_scale_error_observed=None,max_scale_error_allowed=max_scale_error,
                        checked_vertices=0,status='no_coordinates')
        lon,lat=pts[:,0],pts[:,1]
        if (lat < -80).any() or (lat>84).any():
            raise ValueError('Fora do domínio UTM automático. Declare CRS métrico apropriado.')
        zones=np.clip(np.floor((lon+180)/6)+1,1,60).astype(int)
        hemispheres=lat<0
        if len(np.unique(zones))!=1 or len(np.unique(hemispheres))!=1:
            raise ValueError('Recorte atravessa fuso UTM/hemisfério. Particione a análise ou declare crs_metrico apropriado.')
        code=(32700 if hemispheres[0] else 32600)+int(zones[0])
        metric=CRS.from_epsg(code);source='auto_utm_single_zone'
    else:
        metric=parse_crs(requested);source='declared'
    if not metric.is_projected or len(metric.axis_info)<2 or any(
        not math.isclose(a.unit_conversion_factor,1,rel_tol=0,abs_tol=1e-12) for a in metric.axis_info[:2]
    ):
        raise ValueError('crs_metrico deve ser projetado com unidades em metros.')
    bounds=None;maximum=0.;out_of_area=False
    if len(pts):
        bounds=[float(pts[:,0].min()),float(pts[:,1].min()),float(pts[:,0].max()),float(pts[:,1].max())]
        area=metric.area_of_use
        if area is not None:
            lon_ok=(pts[:,0]>=area.west-1e-8)&(pts[:,0]<=area.east+1e-8) if area.west<=area.east else (pts[:,0]>=area.west-1e-8)|(pts[:,0]<=area.east+1e-8)
            out_of_area=not bool(np.all(lon_ok&(pts[:,1]>=area.south-1e-8)&(pts[:,1]<=area.north+1e-8)))
            if out_of_area:
                raise ValueError('Recorte fora da área de uso declarada do CRS métrico. Escolha projeção adequada.')
        tr=Transformer.from_crs('EPSG:4326',metric.geodetic_crs,always_xy=True)
        proj=Proj(metric)
        for offset in range(0,len(pts),50000):
            block=pts[offset:offset+50000]
            x,y=tr.transform(block[:,0],block[:,1],errcheck=True)
            f=proj.get_factors(x,y,errcheck=True)
            values=np.concatenate([np.asarray(f.meridional_scale),np.asarray(f.parallel_scale)])
            if not np.isfinite(values).all():
                raise ValueError('Fatores de escala não finitos no recorte.')
            maximum=max(maximum,float(np.abs(values-1).max()))
        if maximum>max_scale_error:
            raise ValueError(f'Distorção linear máxima {maximum:.6g} excede limite declarado {max_scale_error:.6g}. Reveja CRS ou recorte.')
    return dict(crs=metric.to_string(),wkt=metric.to_wkt(),source=source,bounds=bounds,
                max_scale_error_observed=maximum if len(pts) else None,
                max_scale_error_allowed=max_scale_error,checked_vertices=len(pts),status='checked',
                interpretation='Fator de escala linear nos vértices; não mede erro posicional nem garante validade temática.')

import argparse

from copy import deepcopy


import time


from shapely.geometry import shape, mapping

from shapely import normalize, to_wkb, STRtree, make_valid

from shapely.validation import explain_validity

from pyproj import Transformer, CRS

DEFAULTS = dict(minArea=10, overlapTolerance=.01, requiredFields=[], repair=False,
                closeRings=True, repeated=True, removeEmpty=True, duplicates=True, removeSmall=False,
                repair_method='none',repair_accept_ids=[],id_field=None,crs_metrico=None,max_scale_error=.01)

def coordinates(g):
    if not g:
        return []
    if g['type'] == 'GeometryCollection':
        return [p for child in g['geometries'] for p in coordinates(child)]
    def walk(a):
        if not isinstance(a, (list, tuple)):
            raise ValueError('Coordenadas inválidas.')
        if not a:
            return []
        if isinstance(a[0], (int, float)):
            return [a]
        return [p for item in a for p in walk(item)]
    return walk(g.get('coordinates', []))

def map_coords(g, fn):
    if g is None:
        return None
    g = deepcopy(g)
    if g['type'] == 'GeometryCollection':
        g['geometries'] = [map_coords(x, fn) for x in g['geometries']]
    else:
        def walk(a):
            if not a:
                return []
            return list(fn(a)) if isinstance(a[0], (int, float)) else [walk(x) for x in a]
        g['coordinates'] = walk(g.get('coordinates', []))
    return g

def rings(g):
    if not g:
        return []
    if g['type'] == 'Polygon':
        return g['coordinates']
    if g['type'] == 'MultiPolygon':
        return [r for p in g['coordinates'] for r in p]
    return []

def same(a, b):
    return list(a[:2]) == list(b[:2])

def ring_flags(g):
    rs = rings(g)
    return (any(r and not same(r[0], r[-1]) for r in rs),
            any(any(same(r[i], r[i-1]) for i in range(1,len(r))) for r in rs))

def normalize_rings(g, close=True, repeated=False):
    g = deepcopy(g)
    for r in rings(g):
        if repeated:
            for i in range(len(r)-1, 0, -1):
                if same(r[i], r[i-1]):
                    del r[i]
        if close and r and not same(r[0], r[-1]):
            r.append(list(r[0]))
    return g

def safe_shape(g):
    try:
        return shape(g)
    except (ValueError, TypeError, KeyError):
        return None

def polygon(g):
    return bool(g and g.get('type') in ('Polygon', 'MultiPolygon'))

def project_data(fc, crs, options=None, limits=None):
    cfg={**DEFAULTS,**(options or {})}
    source=parse_crs(crs)
    if not (source.is_geographic or source.is_projected):
        raise ValueError('CRS de entrada deve ser geográfico ou projetado.')
    if not fc['features']:
        raise ValueError('Entrada vazia.')
    check_limit(len(fc['features']),'features',limits)
    to_geo=Transformer.from_crs(source,'EPSG:4326',always_xy=True)
    features=[];count=0;all_points=[];ids=set()
    for i,original in enumerate(fc['features']):
        g=original.get('geometry');err=None
        try:
            cs=coordinates(g);count+=len(cs)
            if any(len(pt)<2 or any(not isinstance(v,(int,float)) or not math.isfinite(v) for v in pt) for pt in cs):
                raise ValueError('Coordenadas ausentes ou não finitas.')
            g=map_coords(g,lambda pt: to_geo.transform(*pt[:2],errcheck=True))
            cs2=coordinates(g)
            if any(not all(math.isfinite(v) for v in pt) or abs(pt[0])>180 or abs(pt[1])>90 for pt in cs2):
                raise ValueError('Transformação fora do domínio geográfico.')
            all_points.extend(cs2)
        except Exception as e:
            g,err=None,str(e)
        check_limit(count,'vertices',limits)
        field=cfg['id_field']
        id=original.get('id') if field=='@feature' else (original.get('properties') or {}).get(field) if field else f'f{i+1:06}'
        if id is None or not str(id).strip() or str(id) in ids or str(id) in ('@source','__proto__','constructor','prototype'):
            raise ValueError('id_field deve identificar cada feição com valor único e não vazio.')
        id=str(id);ids.add(id)
        features.append(dict(type='Feature',id=id,sourceId=original.get('id'),properties=deepcopy(original.get('properties') or {}),geometry=g,projectionError=err))
    if not all_points and any(f['projectionError'] for f in features):
        raise ValueError('Nenhuma geometria pôde ser projetada. Confira CRS e coordenadas.')
    metric=resolve_metric(all_points,cfg['crs_metrico'],cfg['max_scale_error'])
    if metric['crs']:
        tr=Transformer.from_crs('EPSG:4326',metric['crs'],always_xy=True)
        for f in features:
            f['geometry']=map_coords(f['geometry'],lambda pt: tr.transform(*pt[:2],errcheck=True))
    return dict(features=features,metricDef=metric['crs'],metricLabel=metric['crs'],
                metricValidation=metric,sourceTransformation=dict(description=to_geo.description,accuracy=to_geo.accuracy,definition=to_geo.definition),spread=False,vertexCount=count,
                idPolicy='campo declarado: '+str(cfg['id_field']) if cfg['id_field'] else 'ordem de entrada; estável somente para mesma entrada/ordem')

def issue(id, test, detail, other=None, value=None, severity='atenção'):
    return dict(id=id,test=test,detail=detail,other=other,value=value,severity=severity)

def audit(features, options=None, limits=None):
    cfg = {**DEFAULTS, **(options or {})}
    stats = {k:0 for k in ['invalid','empty','unsupported','projection','openRings','repeated','small','duplicates',
                           'overlaps','missingAttributes','topologyErrors','validPolygons']}
    stats['features'] = len(features)
    issues, entries, seen, spatial = [], [], {}, []
    total, area_count, overlap_area, pairs = 0., 0, 0., 0
    for f in features:
        id, g = f['id'], f.get('geometry')
        entry = dict(id=id,geometry=g,area=None,perimeter=None,valid=False)
        entries.append(entry)
        def add(test, detail, **kw):
            issues.append(issue(id,test,detail,**kw))
        missing = [k for k in cfg['requiredFields'] if f['properties'].get(k) in (None,'')]
        if missing:
            stats['missingAttributes'] += 1
            add('attributes', 'Campos ausentes: ' + ', '.join(missing))
        if f.get('projectionError'):
            stats['projection'] += 1
            add('crs',f['projectionError'],severity='erro')
            continue
        if not g or not coordinates(g):
            stats['empty'] += 1
            add('empty','Geometria nula/vazia.',severity='erro')
            continue
        if not polygon(g):
            stats['unsupported'] += 1
            add('type','Tipo fora do protocolo poligonal.',severity='erro')
            continue
        opened, repeated = ring_flags(g)
        if opened:
            stats['openRings'] += 1
            add('rings','Anel não fechado.',severity='erro')
        if repeated:
            stats['repeated'] += 1
            add('repeated','Vértices consecutivos repetidos.')
        j = safe_shape(normalize_rings(g))
        valid = j is not None and j.is_valid and not opened
        entry['valid'] = valid
        if not valid:
            stats['invalid'] += 1
            add('invalid',explain_validity(j) if j is not None else 'Estrutura não interpretável.',severity='erro')
            continue
        stats['validPolygons'] += 1
        entry.update(area=j.area,perimeter=j.length)
        total += j.area
        area_count += 1
        if j.area < cfg['minArea']:
            stats['small'] += 1
            add('small','Área abaixo do limiar explícito.',value=j.area)
        key = to_wkb(normalize(j))
        if key in seen:
            stats['duplicates'] += 1
            add('duplicate','Geometria normalizada idêntica.',other=seen[key])
        else:
            seen[key] = id
            spatial.append((id,j))
    exhausted = False
    pair_limit=resolved_limits(limits)['pairs']
    tree = STRtree([g for _,g in spatial])
    for i,(id,g) in enumerate(spatial):
        for j in sorted(int(x) for x in tree.query(g) if int(x)<i):
            pairs += 1
            if pair_limit is not None and pairs > pair_limit:
                exhausted = True
                break
            try:
                area = g.intersection(spatial[j][1]).area
                if area > cfg['overlapTolerance']:
                    stats['overlaps'] += 1
                    overlap_area += area
                    issues.append(issue(id,'overlap','Interseção de interiores; inclui contenção.',other=spatial[j][0],value=area))
            except Exception as e:
                stats['topologyErrors'] += 1
                issues.append(issue(id,'topology_error',str(e),other=spatial[j][0],severity='erro'))
        if exhausted:
            break
    flagged = {x for a in issues for x in [a['id'],a['other']] if x is not None}
    return dict(stats=stats,issues=issues,entries=entries,totalArea=total,areaCount=area_count,
                meanArea=total/area_count if area_count else None, overlapArea=overlap_area,candidatePairs=pairs,
                complete=not exhausted and stats['topologyErrors']==0,pairLimitExceeded=exhausted,
                topologyCoverage=dict(eligible=len(spatial),excluded=len(features)-len(spatial)),flagged=len(flagged),
                tests=dict(attributes='executado' if cfg['requiredFields'] else 'não configurado',gaps='não avaliado; sem máscara'))

def clean(features, options=None):
    cfg={**DEFAULTS,**(options or {})}
    method=cfg['repair_method']
    if cfg.get('repair') and method=='none':
        method='buffer_zero'  # migração: agora somente propõe, sem aceitar silenciosamente.
    if method not in ('none','make_valid','buffer_zero'):
        raise ValueError('repair_method: none, make_valid ou buffer_zero.')
    accepted=set(map(str,cfg['repair_accept_ids']))
    if not accepted.issubset({f['id'] for f in features}):
        raise ValueError('repair_accept_ids contém ID ausente nesta entrada.')
    kept=[];quarantine=[];log=[];seen={};proposals=[]
    def parts(g):
        if g is None or g.is_empty:return 0
        return len(g.geoms) if hasattr(g,'geoms') else 1
    for original in features:
        f=deepcopy(original);g=f.get('geometry')
        def record(action,detail,before=None,after=None):
            log.append(dict(id=f['id'],sourceId=f['sourceId'],action=action,detail=detail,beforeArea=before,afterArea=after))
        if f.get('projectionError') or not g or not coordinates(g):
            if cfg['removeEmpty']:
                quarantine.append(original);record('quarentena',f.get('projectionError') or 'Geometria nula/vazia.')
            else:kept.append(f)
            continue
        if not polygon(g):
            kept.append(f);continue
        opened,repeated=ring_flags(g)
        g=normalize_rings(g,cfg['closeRings'],cfg['repeated'])
        if opened and cfg['closeRings']:record('fechar_aneis','Fechamento explícito; entrada original preservada.')
        if repeated and cfg['repeated']:record('remover_vertices_repetidos','Somente consecutivos; entrada preservada.')
        j=None if ring_flags(g)[0] else safe_shape(g)
        if j is not None and not j.is_valid and method!='none':
            proposal=dict(id=f['id'],sourceId=f['sourceId'],method=method,before_geometry=g,
                          before_valid=False,before_type=j.geom_type,before_parts=parts(j),
                          before_area_diagnostic=j.area,area_reference_reliable=False,
                          status='proposal',requires_review=True)
            try:
                candidate=make_valid(j) if method=='make_valid' else j.buffer(0)
                usable=not candidate.is_empty and candidate.is_valid and candidate.geom_type in ('Polygon','MultiPolygon')
                proposal.update(after_geometry=mapping(candidate),after_valid=candidate.is_valid,
                    after_type=candidate.geom_type,after_parts=parts(candidate),after_area=candidate.area,
                    area_delta_diagnostic=candidate.area-j.area,
                    relative_area_delta_diagnostic=(candidate.area-j.area)/abs(j.area) if j.area else None,
                    parts_delta=parts(candidate)-parts(j),type_changed=candidate.geom_type!=j.geom_type,
                    note='Área de geometria inválida não é referência confiável; diferença é apenas diagnóstico. Nenhuma parte não poligonal é descartada automaticamente.')
                if not usable:
                    proposal['status']='not_acceptable_polygon';record('reparo_proposto_inadequado','Candidato vazio, inválido ou não poligonal; original mantido.')
                elif f['id'] in accepted:
                    proposal['status']='accepted_by_explicit_id';g=mapping(candidate);j=candidate
                    record('reparo_aceito_revisar',method+'; aceitação explícita por ID, não certificação científica.',proposal['before_area_diagnostic'],j.area)
                else:
                    record('reparo_proposto',method+'; revisar propostas_reparo.json e autorizar ID em nova execução.')
            except Exception as e:
                proposal.update(status='error',error=str(e));record('reparo_falhou',str(e))
            proposals.append(proposal)
        f['geometry']=g
        if j is not None and j.is_valid and not ring_flags(g)[0]:
            key=to_wkb(normalize(j))
            if cfg['duplicates'] and key in seen:
                quarantine.append(original);record('duplicata_quarentena','Primeira ocorrência: '+seen[key],j.area);continue
            if cfg['removeSmall'] and j.area<cfg['minArea']:
                quarantine.append(original);record('area_quarentena','Limiar explícito; tamanho não prova erro.',j.area);continue
            seen[key]=f['id']
        kept.append(f)
    return dict(features=kept,quarantine=quarantine,log=log,proposals=proposals)

def to_geojson(features, metric):
    tr = Transformer.from_crs(metric,'EPSG:4326',always_xy=True) if metric else None
    return dict(type='FeatureCollection',features=[dict(type='Feature',id=f['id'],
        _lab=dict(source_id=f['sourceId']),properties={'_lab_source_id':f['sourceId'],**f['properties']},
        geometry=map_coords(f['geometry'],lambda p: tr.transform(*p[:2],errcheck=True) if tr else p[:2])) for f in features])

def execute(fc, crs, options=None, do_clean=True, limits=None):
    start = time.perf_counter()
    if set(options or {})-set(DEFAULTS):raise ValueError('Parâmetros C1 desconhecidos: '+str(set(options)-set(DEFAULTS)))
    cfg = {**DEFAULTS, **(options or {})}
    for key in ['repair','closeRings','repeated','removeEmpty','duplicates','removeSmall']:
        if type(cfg[key]) is not bool:raise ValueError(key+' deve ser booleano JSON, não texto.')
    if not isinstance(cfg['repair_accept_ids'],list):raise ValueError('repair_accept_ids deve ser lista de IDs.')
    if not math.isfinite(cfg['minArea']) or cfg['minArea']<0 or not math.isfinite(cfg['overlapTolerance']) or cfg['overlapTolerance']<0:
        raise ValueError('Limiares não negativos e finitos obrigatórios.')
    projected = project_data(fc, crs, cfg, limits)
    before = audit(projected['features'],cfg,limits)
    cleaned = clean(projected['features'],cfg) if do_clean else None
    return dict(version=VERSION,crs=crs,options=cfg,**projected,before=before,
                after=audit(cleaned['features'],cfg,limits) if cleaned else None,
                limits=resolved_limits(limits),proposals=cleaned['proposals'] if cleaned else [],
                cleanGeoJSON=to_geojson(cleaned['features'],projected['metricDef']) if cleaned else None,
                quarantineGeoJSON=to_geojson([f for f in cleaned['quarantine'] if not f['projectionError']],projected['metricDef']) if cleaned else None,
                log=cleaned['log'] if cleaned else [],elapsedMs=(time.perf_counter()-start)*1000)

def export_result(result, folder):
    folder = Path(folder)
    save_json(folder/'resultado.json',result)
    save_json(folder/'propostas_reparo.json',result.get('proposals',[]))
    candidates=[dict(type='Feature',id=x['id'],properties={k:v for k,v in x.items() if k not in ('before_geometry','after_geometry')},geometry=x.get('after_geometry')) for x in result.get('proposals',[]) if x.get('after_geometry')]
    if candidates:
        tr=Transformer.from_crs(result['metricDef'],'EPSG:4326',always_xy=True)
        for f in candidates:
            f['geometry']=map_coords(f['geometry'],lambda pt:tr.transform(*pt[:2],errcheck=True))
        save_json(folder/'candidatos_reparo.geojson',dict(type='FeatureCollection',features=candidates))
    if result['cleanGeoJSON'] is not None:
        save_json(folder/'base_limpa.geojson',result['cleanGeoJSON'])
        save_json(folder/'quarentena.geojson',result['quarantineGeoJSON'])
    rows = [{**i,'phase':phase} for phase in ('before','after') if result[phase] for i in result[phase]['issues']]
    save_csv(folder/'achados.csv',rows,['phase','id','test','severity','other','value','detail'])
    save_csv(folder/'limpeza_log.csv',result['log'],['id','sourceId','action','detail','beforeArea','afterArea'])
    save_csv(folder/'metricas.csv',[dict(metric=k,before=v,after=result['after']['stats'][k] if result['after'] else None) for k,v in result['before']['stats'].items()])


def read_config(path,layer):
    """Recusa chaves desconhecidas para não ignorar configurações por engano."""
    cfg=load_json(path) if path else {}
    allowed={f'camada{layer}','limits','dataset'} if layer<3 else {'camada3','research','limits'}
    if not isinstance(cfg,dict) or set(cfg)-allowed:
        raise ValueError('Configuração: use apenas as chaves '+', '.join(sorted(allowed)))
    if any(not isinstance(value,dict) for value in cfg.values()):
        raise ValueError('Cada seção da configuração deve ser um objeto JSON.')
    return cfg


def prepare_output(path):
    """Uma pasta por execução; nunca mistura nem sobrescreve resultados antigos."""
    folder=Path(path)
    if folder.exists() and (not folder.is_dir() or any(folder.iterdir())):
        raise ValueError('A pasta de saída já contém arquivos. Escolha outra --saida.')
    folder.mkdir(parents=True,exist_ok=True)
    return folder


def finish(folder, inputs, command, metadata):
    """Registra hashes, ambiente e cópia dos insumos; não altera os originais."""
    import shutil
    global LAST_OUTPUT
    LAST_OUTPUT=folder
    code=folder/'codigo'/Path(__file__).name
    code.parent.mkdir(exist_ok=True);shutil.copy2(__file__,code)
    entries=[]
    for i,source in enumerate(dict.fromkeys(str(Path(x).resolve()) for x in inputs if x)):
        original=Path(source); target=folder/'entradas'/f'{i:02}_{original.name}'
        target.parent.mkdir(exist_ok=True)
        shutil.copy2(original,target)
        entries.append(dict(name=original.name,sha256=digest(target),bytes=target.stat().st_size))
    save_json(folder/'manifesto.json',dict(schema='geoaudit-tres-scripts-v1',
        motor_version=VERSION,original_js_commit=SOURCE_COMMIT,created=now(),command=command,metadata=metadata,
        inputs=entries,environment=environment(),script_sha256=digest(__file__),
        files={str(p.relative_to(folder)):digest(p) for p in sorted(folder.rglob('*')) if p.is_file()}))
    print('Resultados: '+str(folder.resolve()))


def read_previous(folder,layer):
    """Verifica o contrato e a integridade da saída usada pela próxima camada."""
    folder=Path(folder); path=folder/'resultado.json'
    manifest=load_json(folder/'manifesto.json')
    if manifest.get('metadata',{}).get('layer')!=layer:
        raise ValueError(f'Esperada pasta de saída da camada {layer}.')
    if manifest.get('files',{}).get('resultado.json')!=digest(path):
        raise ValueError('resultado.json foi alterado após a execução. Reexecute a camada anterior.')
    return load_json(path),[path,folder/'manifesto.json']




def dataset_context(fc,config=None):
    declaration=(config or {}).get('dataset') or {}
    embedded=fc.get('lab_metadata') or {}
    hint=str(embedded.get('stage','')).lower()
    detected='synthetic' if 'injetad' in hint or 'sint' in hint else 'preprocessed' if 'pré-' in hint or 'pre-process' in hint else 'unknown'
    stage=declaration.get('stage',detected)
    if stage not in ('raw','preprocessed','synthetic','unknown'):
        raise ValueError('dataset.stage: raw, preprocessed, synthetic ou unknown.')
    if detected!='unknown' and stage!=detected:
        raise ValueError('dataset.stage contradiz metadados embutidos; preserve a proveniência da entrada.')
    return dict(**{k:v for k,v in declaration.items() if k!='stage'},stage=stage,embedded=embedded,
                raw_to_clean_comparison_allowed=stage=='raw',
                interpretation='Comparação computacional antes/depois não demonstra eficácia sem referência independente.')


def additional_topology(result,mask_fc=None,mask_crs=None,rule='rook',contact_tolerance=0.):
    """Grafo de adjacência POLIGONAL; não valida redes lineares.

    rook: fronteira compartilhada maior que a tolerância (m).
    queen: toque exato, inclusive vértice. Não cria snapping implícito.
    Lacuna: diferença entre máscara declarada e união de polígonos válidos.
    """
    from shapely import union_all
    if rule not in ('rook','queen') or not math.isfinite(contact_tolerance) or contact_tolerance<0:
        raise ValueError('Regra rook/queen e tolerância não negativa obrigatórias.')
    metric=result['metricDef'];mask=None
    if mask_fc:
        if not metric:raise ValueError('Sem CRS métrico para medir máscara.')
        projected=project_data(mask_fc,mask_crs,dict(crs_metrico=metric),result['limits'])
        shapes=[]
        for f in projected['features']:
            g=safe_shape(f['geometry'])
            if g is None or not g.is_valid or not polygon(f['geometry']) or g.is_empty:
                raise ValueError('Máscara deve conter somente polígonos válidos.')
            shapes.append(g)
        mask=union_all(shapes)
    stages={}
    for phase in ('before','after'):
        if phase=='before':features=result['features']
        elif result.get('cleanGeoJSON') is not None:
            tr=Transformer.from_crs('EPSG:4326',metric,always_xy=True) if metric else None
            features=[{**f,'geometry':map_coords(f['geometry'],lambda pt:tr.transform(*pt[:2],errcheck=True)) if tr else None} for f in result['cleanGeoJSON']['features']]
        else:continue
        eligible=[];excluded=[]
        for f in features:
            g=safe_shape(f.get('geometry')) if f.get('geometry') and not ring_flags(f.get('geometry'))[0] else None
            if g is None or g.is_empty or not g.is_valid or not polygon(f.get('geometry')):excluded.append(f['id']);continue
            eligible.append((f['id'],g))
        shapes=[g for _,g in eligible];tree=STRtree(shapes);parents=list(range(len(shapes)))
        def root(i):
            while parents[i]!=i:parents[i]=parents[parents[i]];i=parents[i]
            return i
        pairs=0;complete=True;edges=[]
        for i,g in enumerate(shapes):
            for j in sorted(map(int,tree.query(g))):
                if j<=i:continue
                pairs+=1
                if result['limits']['pairs'] is not None and pairs>result['limits']['pairs']:complete=False;break
                h=shapes[j];touch=g.touches(h);length=g.boundary.intersection(h.boundary).length
                adjacent=touch and (rule=='queen' or length>contact_tolerance)
                if adjacent:
                    parents[root(j)]=root(i);edges.append(dict(id=eligible[i][0],other=eligible[j][0],shared_boundary_m=length))
            if not complete:break
        components={}
        for i,(id,_) in enumerate(eligible):components.setdefault(root(i),[]).append(id)
        covered=union_all(shapes);gap=mask.difference(covered) if mask is not None else None
        area_sum=sum(g.area for g in shapes)
        stages[phase]=dict(total=len(features),eligible=len(eligible),excluded=excluded,topology_complete=complete,
            adjacency_rule=rule,contact_tolerance_m=contact_tolerance,edges=edges,
            components=list(components.values()) if complete else None,
            component_count=len(components) if complete else None,
            sum_valid_area_m2=area_sum,union_valid_area_m2=covered.area,
            count_over_1000ha=sum(g.area>10_000_000 for g in shapes),
            gap_area_m2=gap.area if gap is not None else None,
            gap_geometry=mapping(gap) if gap is not None else None,
            gap_status='not_evaluated' if mask is None else 'candidate_upper_bound_invalid_excluded' if excluded else 'measured_against_declared_mask',
            mask_area_m2=mask.area if mask is not None else None)
    return dict(crs=metric,stages=stages,
        interpretation='Contatos/componentes e lacunas são diagnósticos. A regra temática define se são erros. '
        'Áreas somadas podem contar sobreposições; área da união é reportada separadamente. '
        'Comparações usam populações distintas quando há quarentena. Não comprovam acurácia ou eficácia.')


def export_topology(extra,folder):
    save_json(folder/'topologia_adicional.json',extra)
    rows=[]
    for stage,r in extra['stages'].items():
        save_csv(folder/('adjacencias_'+stage+'.csv'),r['edges'])
        save_json(folder/('lacunas_'+stage+'.geojson'),dict(type='FeatureCollection',
            crs=dict(type='name',properties=dict(name=extra['crs'])),
            features=[dict(type='Feature',properties=dict(status=r['gap_status']),geometry=r['gap_geometry'])] if r['gap_geometry'] else []))
        for key in ('total','eligible','component_count','sum_valid_area_m2','union_valid_area_m2','count_over_1000ha','gap_area_m2'):
            rows.append(dict(stage=stage,metric=key,value=r[key]))
    save_csv(folder/'indicadores_antes_depois.csv',rows)


class ResourceMonitor:
    """RSS amostrado a cada 50 ms; não é pico exato nem soma de subprocessos."""
    def __enter__(self):
        import time,threading,psutil
        self.time=time;self.start=time.perf_counter();self.cpu=time.process_time()
        try:self.proc=psutil.Process();self.peak=self.proc.memory_info().rss
        except psutil.Error:self.proc=None;self.peak=None
        self.stop=threading.Event();self.samples=0
        def sample():
            while not self.stop.wait(.05):
                if self.proc is not None:
                    try:self.peak=max(self.peak,self.proc.memory_info().rss);self.samples+=1
                    except psutil.Error:pass
        self.thread=threading.Thread(target=sample,daemon=True);self.thread.start();return self
    def __exit__(self,*args):
        self.stop.set();self.thread.join()
        if self.proc is not None:
            try:self.peak=max(self.peak,self.proc.memory_info().rss)
            except Exception:pass
        wall=self.time.perf_counter()-self.start;cpu=self.time.process_time()-self.cpu
        self.result=dict(wall_seconds=wall,cpu_seconds=cpu,cpu_percent_one_core=100*cpu/wall if wall else None,
            sampled_peak_rss_bytes=self.peak,memory_samples=self.samples,
            gpu_utilization=None,inference_monetary_cost=None,
            resource_note='CPU do processo; RSS amostrado, não pico exato (null se SO bloqueia a leitura). GPU/utilização e custo monetário não medidos.')

def main():
    p=argparse.ArgumentParser(description='Camada 1: auditoria e limpeza. Consulte o início do arquivo.')
    p.add_argument('--manual',action='version',version=__doc__,help='Mostra instruções completas')
    p.add_argument('--entrada',required=True);p.add_argument('--crs');p.add_argument('--camada')
    p.add_argument('--crs-metrico');p.add_argument('--id-col')
    p.add_argument('--config');p.add_argument('--saida',default='resultados/c1')
    p.add_argument('--topologia',choices=['rook','queen']);p.add_argument('--mascara');p.add_argument('--mascara-crs')
    p.add_argument('--contato-m',type=float,default=0.)
    p.add_argument('--somente-auditar',action='store_true')
    a=p.parse_args();raw=read_config(a.config,1)
    options=dict(raw.get('camada1',{}));limits=raw.get('limits')
    if a.crs_metrico:options['crs_metrico']=a.crs_metrico
    if a.id_col:options['id_field']=a.id_col
    fc,crs,meta=load_vector(a.entrada,a.crs,a.camada,limits)
    result=execute(fc,crs,options,not a.somente_auditar,limits)
    result['dataset']=dataset_context(fc,raw)
    extra=None
    if a.topologia or a.mascara:
        mask,mask_crs,_=load_vector(a.mascara,a.mascara_crs,limits=limits) if a.mascara else (None,None,None)
        extra=additional_topology(result,mask,mask_crs,a.topologia or 'rook',a.contato_m)
    folder=prepare_output(a.saida);export_result(result,folder)
    if extra:export_topology(extra,folder)
    finish(folder,[a.entrada,a.config,a.mascara],vars(a),dict(layer=1,input=meta,dataset=result['dataset']))


if __name__ == '__main__':
    try:
        with ResourceMonitor() as resources:
            main()
        if 'LAST_OUTPUT' in globals():
            save_json(LAST_OUTPUT/'custo_execucao.json',resources.result)
            manifest=load_json(LAST_OUTPUT/'manifesto.json')
            manifest['files']['custo_execucao.json']=digest(LAST_OUTPUT/'custo_execucao.json')
            save_json(LAST_OUTPUT/'manifesto.json',manifest)
    except (ValueError, OSError, KeyError, ImportError) as exc:
        raise SystemExit('Não foi possível concluir: '+str(exc)) from exc

