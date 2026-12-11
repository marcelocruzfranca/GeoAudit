"""CAMADA 2 — versão 3: anomalias, atributos e validação de alertas.

EXECUÇÃO
python camada2.py --entrada resultados/c1 --saida resultados/c2
python camada2.py --entrada base.geojson --saida resultados/c2_original

A pasta C1 é verificada por hash. O modo independente permite avaliar a base
original separadamente. A comparação deve explicitar os diferentes denominadores.
Z-score, IQR, LOF próprio indexado e complexidade; LOF é transdutivo na população
auditada. Não equivale automaticamente ao LOF/scikit-learn do artigo antigo.
Geometrias inválidas permanecem na saída, excluídas dos estimadores, com motivo.
--config ajustes.json: {"camada2":{"k":15,"z":3,"iqr":1.5},"limits":{...}}.
Os lotes LOF são de consulta; não mudam a população global do ajuste.

ATRIBUTOS
--regras regras.json, exemplo:
{"altura":{"type":"number","required":true,"min":0},
 "uso":{"type":"text","allowed":["residencial","comercial"]},
 "data":{"type":"date","date_format":"%Y-%m-%d"}}
Tipos: text/number/integer/date. Também aceita pattern (regex completa).
Números em texto não são convertidos silenciosamente. Ausência opcional produz
não avaliado, não conformidade. Regras devem ser justificadas por base.

VALIDAÇÃO EXTERNA DOS ALERTAS
--rotulos rotulos.csv --referencia referencia.json
CSV: id,test,truth; truth=0 (sem erro na referência) ou 1 (erro na referência).
Ex.: f000001,z_area,1. Campos: attribute:altura etc. Consulte resumo.csv.
JSON: {"mode":"confirmatory","independent":true,
"description":"Origem e protocolo da referência","protocol_locked":true}.
A declaração é verificada, mas não comprova independência real. Resultados:
precisão, recall/F1 condicionais aos avaliáveis, matriz de confusão, cobertura,
abstenção e limites de recall para rótulos não avaliáveis.

SAÍDAS
resultado.json, base_camada2.geojson, resultados.csv, alertas.csv,
nao_elegiveis.csv, resumo.csv, indisponibilidade.json; atributos.csv e
validacao_alertas.json/csv quando solicitados. Nenhuma anomalia é removida.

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






from shapely.geometry import shape, MultiPoint



from scipy.spatial import cKDTree

DEFAULTS = dict(z=3.,iqr=1.5,k=15,contamination='auto',spatial=False,
                crs_metrico=None,max_scale_error=.01,lof_batch_size=2048,lof_memory_mib=256)

def lof(X,k,contamination='auto',batch_size=2048,memory_mib=256):
    """LOF exato com índice KD-tree; não materializa matriz N x N.

    Mantém k vizinhos, desempate por índice e epsilon do motor original.
    Os lotes são somente de consulta: escalonamento/limiar usam toda a população.
    """
    X=np.asarray(X,dtype=float);n=len(X)
    if not n:return None
    if X.ndim!=2 or not np.isfinite(X).all():
        raise ValueError('LOF exige matriz finita.')
    if type(k) is not int or k<2 or type(batch_size) is not int or batch_size<1:
        raise ValueError('k>=2 e batch_size>=1, ambos inteiros.')
    unique,inverse,counts=np.unique(X,axis=0,return_inverse=True,return_counts=True)
    if n<=k or len(unique)<2:return None
    # Arrays n*k de índices e distâncias, lrd, kd e reserva para consultas.
    estimated=n*k*16+min(batch_size,n)*(k+2)*16+n*32+X.nbytes*3
    if not math.isfinite(memory_mib) or memory_mib<=0 or estimated>memory_mib*1024**2:
        raise ValueError(f'Orçamento LOF estimado excedido: {estimated/1024**2:.1f} MiB; ajuste lof_memory_mib conscientemente.')
    tree=cKDTree(X)
    neighbors=np.empty((n,k),dtype=np.int64);distances=np.empty((n,k),dtype=float)
    group_order=np.argsort(inverse,kind='stable');starts=np.r_[0,np.cumsum(counts)]
    duplicate_groups={int(g):group_order[starts[g]:starts[g+1]] for g in np.flatnonzero(counts>k)}
    query_k=min(n,k+2)
    for first in range(0,n,batch_size):
        stop=min(n,first+batch_size)
        ds,ns=tree.query(X[first:stop],k=query_k,workers=1)
        for local,i in enumerate(range(first,stop)):
            group=duplicate_groups.get(int(inverse[i]))
            if group is not None:
                chosen=group[group!=i][:k];d=np.zeros(k)
            else:
                inds=np.asarray(ns[local]);d0=np.asarray(ds[local]);mask=inds!=i
                inds,d0=inds[mask],d0[mask]
                radius=d0[k-1]
                # Se a fronteira k empata, inclua todos os empates antes do desempate determinístico.
                if len(d0)>k and d0[k]<=radius:
                    inds=np.asarray(tree.query_ball_point(X[i],np.nextafter(radius,math.inf)),dtype=np.int64)
                    inds=inds[inds!=i]
                exact=np.sqrt(np.sum((X[inds]-X[i])**2,axis=1))
                order=np.lexsort((inds,exact))[:k];chosen=inds[order];d=exact[order]
            neighbors[i]=chosen;distances[i]=d
    kd=distances[:,-1]
    lrd=np.empty(n)
    for first in range(0,n,batch_size):
        stop=min(n,first+batch_size)
        reach=np.maximum(distances[first:stop],kd[neighbors[first:stop]])
        lrd[first:stop]=1/(reach.sum(axis=1)/k+1e-10)
    scores=np.empty(n)
    for first in range(0,n,batch_size):
        stop=min(n,first+batch_size)
        scores[first:stop]=(lrd[neighbors[first:stop]]/lrd[first:stop,None]).sum(axis=1)/k
    threshold=1.5 if contamination=='auto' else float(np.quantile(scores,1-float(contamination)))
    return dict(scores=scores.tolist(),threshold=threshold)

def elongation(points):
    hull=MultiPoint(points).convex_hull
    if hull.geom_type!='Polygon':
        return float('nan')
    pts=np.asarray(hull.exterior.coords[:-1],dtype=float)
    best=math.inf; ratio=float('nan')
    for i,a in enumerate(pts):
        b=pts[(i+1)%len(pts)]
        t=math.atan2(b[1]-a[1],b[0]-a[0]);c=math.cos(t);s=math.sin(t)
        xx=pts[:,0]*c+pts[:,1]*s;yy=-pts[:,0]*s+pts[:,1]*c
        w=float(xx.max()-xx.min());h=float(yy.max()-yy.min())
        if w*h<best and min(w,h)>0:
            best=w*h;ratio=max(w,h)/min(w,h)
    return ratio

def metric_for_dataset(fc,source_crs,requested=None,max_scale_error=.01):
    source=parse_crs(source_crs)
    tr=Transformer.from_crs(source,'EPSG:4326',always_xy=True)
    points=[]
    for f in fc['features']:
        try:
            pts=coordinates(f.get('geometry'))
            if any(len(p)<2 or not all(math.isfinite(v) for v in p[:2]) for p in pts):continue
            if not pts:continue
            x,y=tr.transform([p[0] for p in pts],[p[1] for p in pts],errcheck=True)
            if any(abs(a)>180 or abs(b)>90 for a,b in zip(x,y)):continue
            points.extend(zip(x,y))
        except Exception:
            continue
    metric=resolve_metric(points,requested,max_scale_error)
    metric['source_transformation']=dict(crs=source.to_string(),description=tr.description,accuracy=tr.accuracy,definition=tr.definition)
    return metric

def measure(fc,source_crs,metric_crs=None):
    metric_crs=metric_crs or metric_for_dataset(fc,source_crs)['crs']
    projection=Transformer.from_crs(source_crs,metric_crs,always_xy=True) if metric_crs else None
    rows=[]
    for i,f in enumerate(fc['features']):
        props=f.get('properties') or {}
        id=next((v for v in [f.get('id'),props.get('id'),props.get('osm_id'),f'linha_{i+1}'] if v is not None))
        r=dict(id=str(id),index=i,reason='',flags={},scores={})
        try:
            g=f.get('geometry')
            if not g or g['type'] not in ('Polygon','MultiPolygon'):
                raise ValueError('Geometria ausente ou não poligonal')
            if ring_flags(g)[0]:
                raise ValueError('anel_aberto')
            pts=coordinates(g)
            if any(len(pt)<2 or not all(math.isfinite(v) for v in pt) for pt in pts):
                raise ValueError('coordenadas_nao_finitas')
            original=shape(g)
            if original.is_empty:
                raise ValueError('geometria_vazia')
            if not original.is_valid:
                raise ValueError('geometria_invalida_origem: '+explain_validity(original))
            if projection is None:
                raise ValueError('crs_metrico_indisponivel')
            g=map_coords(g,lambda p: projection.transform(*p[:2],errcheck=True))
            projected_shape=shape(g)
            if projected_shape.is_empty or not projected_shape.is_valid:
                raise ValueError('geometria_invalida_projetada: '+explain_validity(projected_shape))
            polys=[g['coordinates']] if g['type']=='Polygon' else g['coordinates']
            if not polys:
                raise ValueError('Geometria vazia')
            area=perimeter=sx=sy=weight=0.;vertices=0;all_points=[]
            for poly in polys:
                if not poly:
                    raise ValueError('poligono_vazio')
                for j,ring in enumerate(poly):
                    if len(ring)<4 or any(not all(math.isfinite(x) for x in p) for p in ring):
                        raise ValueError('Coordenadas inválidas')
                    cross=cx=cy=length=0.
                    for z in range(1,len(ring)):
                        a=[ring[z-1][0]-ring[0][0],ring[z-1][1]-ring[0][1]]
                        b=[ring[z][0]-ring[0][0],ring[z][1]-ring[0][1]]
                        v=a[0]*b[1]-b[0]*a[1]
                        cross+=v;cx+=(a[0]+b[0])*v;cy+=(a[1]+b[1])*v
                        length+=math.hypot(ring[z][0]-ring[z-1][0],ring[z][1]-ring[z-1][1])
                    a=abs(cross/2);sign=1 if j==0 else -1
                    area+=sign*a;perimeter+=length;vertices+=len(ring)-1;all_points.extend(ring[:-1])
                    if cross:
                        w=a*sign;sx+=(cx/(3*cross)+ring[0][0])*w;sy+=(cy/(3*cross)+ring[0][1])*w;weight+=w
            if area<=0 or perimeter<=0 or weight==0:
                raise ValueError('Área ou perímetro não positivo')
            r.update(area=area,compact=4*math.pi*area/perimeter**2,elong=elongation(all_points),
                     vertices=vertices,parts=len(polys),x=sx/weight,y=sy/weight)
            if not all(math.isfinite(r[k]) for k in ('area','compact','elong','x','y')):
                raise ValueError('Medidas não finitas')
        except Exception as e:
            r['reason']=str(e);r.pop('area',None)
        rows.append(r)
    return rows

def analyze(rows,params=None):
    if set(params or {})-set(DEFAULTS):raise ValueError('Parâmetros C2 desconhecidos: '+str(set(params)-set(DEFAULTS)))
    p={**DEFAULTS,**(params or {})}
    if type(p['spatial']) is not bool:raise ValueError('spatial deve ser booleano JSON.')
    if not (math.isfinite(p['z']) and p['z']>0 and math.isfinite(p['iqr']) and p['iqr']>0 and
            type(p['k']) is int and p['k']>=2):
        raise ValueError('Z e IQR positivos; k inteiro >=2.')
    if p['contamination']!='auto' and not 0<float(p['contamination'])<=.5:
        raise ValueError('Contaminação auto ou (0, 0.5].')
    out=deepcopy(rows); valid=[r for r in out if not r['reason']]
    methods=['z_area','iqr_area','lof','complexidade']+(['lof_espacial'] if p['spatial'] else [])
    meta={}
    for r in out:
        r.update(flags={m:None for m in methods},scores={})
    for key,name in [('area','z_area'),('vertices','complexidade')]:
        a=np.array([r[key] for r in valid],dtype=float)
        mean=float(a.mean()) if len(a) else None
        sd=float(a.std(ddof=0)) if len(a) else None
        if len(a)<3 or not sd:
            meta[name]=dict(status='não avaliável',motivo='n<3 ou variância zero')
        else:
            for r in valid:
                score=abs((r[key]-mean)/sd)
                r['scores'][name]=score;r['flags'][name]=bool(score>p['z'])
            meta[name]=dict(mean=mean,sd=sd,threshold=p['z'])
    a=[r['area'] for r in valid]
    if len(a)>=4:
        q1,q3=(float(x) for x in np.quantile(a,[.25,.75]));iqr=q3-q1
        if iqr>0:
            low=q1-p['iqr']*iqr;high=q3+p['iqr']*iqr
            for r in valid:
                r['flags']['iqr_area']=r['area']<low or r['area']>high
            meta['iqr_area']=dict(q1=q1,q3=q3,low=low,high=high)
    meta.setdefault('iqr_area',dict(status='não avaliável',motivo='n<4 ou IQR zero'))
    means=scales=[None]*3
    if valid:
        X=np.array([[math.log1p(r['area']),r['compact'],math.log(r['elong'])] for r in valid])
        means=X.mean(axis=0);scales=X.std(axis=0);scales[scales==0]=1
        inputs=[((X-means)/scales,'lof')]
        if p['spatial']:
            inputs.append(([[r['x'],r['y']] for r in valid],'lof_espacial'))
        for data,name in inputs:
            f=lof(data,p['k'],p['contamination'],p['lof_batch_size'],p['lof_memory_mib'])
            meta[name]=dict(threshold=f['threshold'],k=p['k'],contamination=p['contamination']) if f else dict(status='não avaliável',motivo='n<=k ou vetores idênticos')
            if f:
                for r,score in zip(valid,f['scores']):
                    r['scores'][name]=score;r['flags'][name]=score>f['threshold']
    meta['scaler']=dict(means=list(means),scales=list(scales),variables=['log1p_area','compacidade','log_alongamento'])
    for r in out:
        r['alerts']=[m for m in methods if r['flags'][m] is True]
        r['evaluated']=sum(r['flags'][m] is not None for m in methods)
        r['status']='Não avaliável' if not r['evaluated'] else 'Parcial' if r['evaluated']<len(methods) else 'Avaliada'
        r['eligible']=not bool(r['reason'])
        r['unavailable']={m:r['reason'] or meta.get(m,{}).get('motivo','método indisponível') for m in methods if r['flags'][m] is None}
    meta['population']=dict(total=len(out),eligible=len(valid),excluded=len(out)-len(valid),policy='OGC completo; inválidas preservadas, excluídas de TODOS os estimadores')
    meta['lof_backend']='scipy.cKDTree; consultas em lotes; população estatística global'
    return dict(rows=out,meta=meta,methods=methods,params=p)

def execute(fc,crs,params=None,limits=None):
    from time import perf_counter
    start=perf_counter();p={**DEFAULTS,**(params or {})}
    if not fc['features']:raise ValueError('Entrada vazia.')
    check_limit(len(fc['features']),'features',limits)
    check_limit(sum(len(coordinates(f.get('geometry'))) for f in fc['features']),'vertices',limits)
    metric=metric_for_dataset(fc,crs,p['crs_metrico'],p['max_scale_error'])
    result=analyze(measure(fc,crs,metric['crs']),p)
    result['meta']['metric_crs']=metric
    output=deepcopy(fc)
    output['crs']=dict(type='name',properties=dict(name=CRS.from_user_input(crs).to_string()))
    # Campos derivados antigos são rejeitados para evitar reauditar saídas acidentalmente.
    if any(any(str(k).startswith('c2_') for k in (f.get('properties') or {})) for f in fc['features']):
        raise ValueError('Entrada já possui campos c2_. Use saída C1 ou fonte original.')
    ids=[r['id'] for r in result['rows']]
    if len(ids)!=len(set(ids)):raise ValueError('IDs duplicados na entrada C2; defina identificadores únicos na C1.')
    for f,r in zip(output['features'],result['rows']):
        f['properties']={**(f.get('properties') or {}),'c2_id':r['id'],'c2_area_m2':r.get('area'),
            'c2_status':r['status'],'c2_reason':r['reason'],'c2_eligible':r['eligible'],
            **{'c2_flag_'+k:v for k,v in r['flags'].items()},**{'c2_score_'+k:v for k,v in r['scores'].items()}}
    return dict(result=result,output=output,crs=CRS.from_user_input(crs).to_string(),
                metricValidation=metric,limits=resolved_limits(limits),elapsedMs=(perf_counter()-start)*1000)

def export_result(result,folder):
    folder=Path(folder)
    save_json(folder/'resultado.json',result)
    save_json(folder/'base_camada2.geojson',result['output'])
    rows=[dict(id=r['id'],reason=r['reason'],status=r['status'],evaluated=r['evaluated'],alerts=r['alerts'],
               **{k:r.get(k) for k in ('area','compact','elong','vertices','parts','x','y')},
               **{'flag_'+k:v for k,v in r['flags'].items()},**{'score_'+k:v for k,v in r['scores'].items()}) for r in result['result']['rows']]
    save_csv(folder/'resultados.csv',rows)
    save_csv(folder/'alertas.csv',[r for r in rows if r['alerts']],list(rows[0]) if rows else None)
    save_csv(folder/'nao_elegiveis.csv',[r for r in rows if r['reason']],list(rows[0]) if rows else None)
    save_json(folder/'indisponibilidade.json',{r['id']:r['unavailable'] for r in result['result']['rows']})
    summary=[]
    for m in result['result']['methods']:
        evaluated=sum(r['flags'][m] is not None for r in result['result']['rows'])
        alerts=sum(r['flags'][m] is True for r in result['result']['rows'])
        summary.append(dict(test=m,total=len(rows),evaluated=evaluated,alerts=alerts,rate=alerts/evaluated if evaluated else None))
    save_csv(folder/'resumo.csv',summary)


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


def audit_attributes(fc,rules,result):
    """Regras explícitas por campo; ausência opcional permanece não avaliada."""
    import re,datetime
    if not isinstance(rules,dict) or not rules:raise ValueError('Regras de atributos vazias.')
    for field,rule in rules.items():
        if set(rule)-{'required','type','allowed','min','max','pattern','date_format'}:raise ValueError('Regra desconhecida: '+field)
        if 'required' in rule and type(rule['required']) is not bool:raise ValueError('required deve ser booleano.')
        if rule.get('type','text') not in ('text','number','integer','date'):raise ValueError('Tipo de regra inválido.')
        if rule.get('pattern'):re.compile(rule['pattern'])
    findings=[]
    for feature,row,out in zip(fc['features'],result['result']['rows'],result['output']['features']):
        props=feature.get('properties') or {}
        for field,rule in rules.items():
            test='attribute:'+field;value=props.get(field);missing=value is None or isinstance(value,str) and not value.strip()
            reasons=[];flag=None if missing and not rule.get('required',False) else False
            if missing and rule.get('required',False):reasons.append('required')
            if not missing:
                kind=rule.get('type','text')
                if kind in ('number','integer'):
                    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):reasons.append('type')
                    elif kind=='integer' and value!=int(value):reasons.append('integer')
                    else:
                        if rule.get('min') is not None and value<rule['min']:reasons.append('min')
                        if rule.get('max') is not None and value>rule['max']:reasons.append('max')
                elif kind=='date':
                    try:datetime.datetime.strptime(str(value),rule.get('date_format','%Y-%m-%d'))
                    except ValueError:reasons.append('date_format')
                elif not isinstance(value,str):reasons.append('type')
                if 'allowed' in rule and value not in rule['allowed']:reasons.append('domain')
                if rule.get('pattern') and not re.fullmatch(rule['pattern'],str(value)):reasons.append('pattern')
            if reasons:flag=True
            row['flags'][test]=flag
            if test not in result['result']['methods']:result['result']['methods'].append(test)
            row['unavailable'][test]='Atributo opcional ausente.' if flag is None else None
            out['properties']['c2_flag_'+test]=flag
            findings.append(dict(id=row['id'],field=field,value=value,flag=flag,reasons=reasons))
        row['alerts']=sum(v is True for v in row['flags'].values())
    return findings


def evaluate_alerts(result,labels,reference):
    methods=result['result']['methods']
    rows={r['id']:r for r in result['result']['rows']}
    if len(rows)!=len(result['result']['rows']):raise ValueError('IDs duplicados no resultado C2.')
    seen=set();by_method={m:[] for m in methods}
    for label in labels:
        key=(str(label['id']),label['test'])
        if key in seen or key[0] not in rows or key[1] not in methods:
            raise ValueError('Rótulo duplicado, ID desconhecido ou teste inexistente: '+str(key))
        seen.add(key)
        if str(label['truth']) not in ('0','1'):raise ValueError('truth deve ser 0 ou 1.')
        by_method[key[1]].append((int(label['truth']),rows[key[0]]['flags'][key[1]]))
    if not seen:raise ValueError('CSV de referência vazio.')
    independent=reference.get('independent') is True
    described=bool(str(reference.get('description') or '').strip())
    if reference.get('mode')=='confirmatory' and not (independent and described and reference.get('protocol_locked') is True):
        raise ValueError('Avaliação confirmatória requer referência independente descrita e protocolo fixado.')
    output=[]
    for method,pairs in by_method.items():
        if not pairs:continue
        known=[(t,p) for t,p in pairs if p is not None]
        tp=sum(t==1 and p is True for t,p in known);tn=sum(t==0 and p is False for t,p in known)
        fp=sum(t==0 and p is True for t,p in known);fn=sum(t==1 and p is False for t,p in known)
        unknown_pos=sum(t==1 and p is None for t,p in pairs);unknown_neg=sum(t==0 and p is None for t,p in pairs)
        positives=sum(t==1 for t,p in pairs)
        output.append(dict(test=method,n_reference=len(pairs),n_evaluated=len(known),tp=tp,tn=tn,fp=fp,fn=fn,
            precision=tp/(tp+fp) if tp+fp else None,recall_conditional=tp/(tp+fn) if tp+fn else None,
            f1_conditional=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
            coverage=len(known)/len(pairs),abstention=1-len(known)/len(pairs),
            unknown_positive=unknown_pos,unknown_negative=unknown_neg,
            recall_lower_all_reference=tp/positives if positives else None,
            recall_upper_all_reference=(tp+unknown_pos)/positives if positives else None))
    return dict(reference=reference,independence_declared=independent and described,metrics=output,
        interpretation=['Precisão/recall/F1 condicionais referem-se apenas aos testes avaliáveis; veja cobertura e positivos não avaliados.',
            'Limites de recall tratam positivos não avaliados como todos perdidos/todos detectados; não são intervalos de confiança.',
            'A declaração não verifica a independência real da referência.',
            'LOF e padronização são transdutivos na população auditada; este teste não comprova generalização preditiva.'])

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
    p=argparse.ArgumentParser(description='Camada 2: pasta da C1 ou GeoJSON/GPKG independente.')
    p.add_argument('--manual',action='version',version=__doc__,help='Mostra instruções completas')
    p.add_argument('--entrada',required=True);p.add_argument('--crs');p.add_argument('--camada')
    p.add_argument('--crs-metrico');p.add_argument('--config');p.add_argument('--saida',default='resultados/c2')
    p.add_argument('--regras');p.add_argument('--rotulos');p.add_argument('--referencia')
    a=p.parse_args();raw=read_config(a.config,2)
    params=dict(raw.get('camada2',{}));limits=raw.get('limits');c1=None
    if Path(a.entrada).is_dir():
        if a.crs or a.camada:
            raise ValueError('CRS/camada da saída C1 já são conhecidos; não os redefina.')
        c1,inputs=read_previous(a.entrada,1)
        fc=c1.get('cleanGeoJSON');crs='EPSG:4326'
        if not fc or not fc['features']:
            raise ValueError('A C1 não produziu feições para a C2.')
        limits=limits if limits is not None else c1['limits']
        params.setdefault('crs_metrico',c1['metricDef'])
        meta=dict(origin='camada1',dataset=c1.get('dataset',{}))
    else:
        fc,crs,meta=load_vector(a.entrada,a.crs,a.camada,limits);inputs=[a.entrada]
        meta['dataset']=dataset_context(fc,raw)
    if a.crs_metrico:params['crs_metrico']=a.crs_metrico
    result=execute(fc,crs,params,limits)
    result['dataset']=meta['dataset']
    if c1:
        result['c1Evidence']=dict(
            manifest=dict(metrics=dict(after=dict(topology_complete=c1['after']['complete']))),
            features=c1['cleanGeoJSON']['features'],
            issues=[{**i,'phase':'after'} for i in c1['after']['issues']])
    attribute_report=audit_attributes(fc,load_json(a.regras),result) if a.regras else None
    validation=None
    if bool(a.rotulos)!=bool(a.referencia):raise ValueError('Use --rotulos e --referencia juntos.')
    if a.rotulos:
        with open(a.rotulos,encoding='utf-8-sig',newline='') as f:labels=list(csv.DictReader(f))
        validation=evaluate_alerts(result,labels,load_json(a.referencia))
    folder=prepare_output(a.saida);export_result(result,folder)
    if attribute_report is not None:save_csv(folder/'atributos.csv',attribute_report)
    if validation:
        save_json(folder/'validacao_alertas.json',validation);save_csv(folder/'validacao_alertas.csv',validation['metrics'])
    finish(folder,inputs+[a.config,a.regras,a.rotulos,a.referencia],vars(a),dict(layer=2,input=meta))
    print('Alertas indicam revisão; não comprovam erro.')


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

