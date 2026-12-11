"""CAMADA 3 — versão 3: evidências, modelos supervisionados e experimentos.

INSTALAÇÃO ADICIONAL
python -m pip install "scikit-learn>=1.5,<2" "Pillow>=10,<13" "joblib>=1.3,<2"
Para CLIP (opcional):
python -m pip install "torch>=2.6,<3" "transformers>=4.53,<5" safetensors
O adaptador CLIP usa pesos locais em safetensors e CPU; não baixa arquivos nem
usa APIs pagas. Obtenha checkpoint/processor legítimos e informe --clip-dir.
Referência da API: https://huggingface.co/docs/transformers/v4.53.3/model_doc/clip
Classificador: https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html

1. PREPARAR
python camada3.py --entrada resultados/c2 --preparar --saida resultados/c3_preparo
Gera projeto.json, evidencias_modelo.json, anotacoes_modelo.json (todos os IDs e
@source), particoes_modelo.csv, imagem_modelo.json e config_experimento_modelo.json.
Preencha cópias desses modelos. Não preencha EI com zero por conveniência.

2. EVIDÊNCIAS
JSON schema=geoaudit-evidence-v1, dataset_kind=real/synthetic/unknown, records=[...].
Cada registro: id, city, source, region, period, derived_from_ground_truth=false,
text, metadata, provenance, references (textos) e image (objeto ou null).
Os campos não podem conter notas dos avaliadores, adjudicações ou rótulos de teste.
O objeto image contém path, sha256, source, date, license, independent=true,
alignment_verified=true e alignment_note. Paths relativos ao JSON são aceitos.
Use recortes PNG/JPEG de referência visual independente, temporal/espacialmente
compatíveis. Não use renderização do próprio polígono como imagem independente.
O script abre as imagens e usa seus pixels; alinhamento/independência são
DECLARAÇÕES que exigem revisão humana. Não faz recorte de GeoTIFF nem validação
raster automática. Imagens idênticas em partições diferentes bloqueiam a execução.

3. AVALIADORES E PARTIÇÕES
Anotações: 18 critérios value=0/1/2/NA/EI, note e evidence, papéis A/B/final.
A/B devem ser independentes. Final: parents=[id_A,id_B], reason, novo ID e time.
Preserve o histórico; não altere uma anotação mantendo seu ID. @source avalia
saúde/risco da fonte; modelos supervisionados desta versão operam por registro.
CSV de partições: id,group,split; split=piloto/treino/validacao/teste/externo.
Grupos dependentes não atravessam partições. O padrão experiment.holdout_fields
é ["city"]: treino/validação podem ser da mesma cidade; teste e externo não.
Escolha previamente cidades/datasets comparáveis. Para CAR, use outro projeto e
outros grupos/amostra; não interprete transferência de OSM como validação no CAR.
--amostra-grupos N com --evidencias exporta seleção de grupos por fonte/cidade/
período, seed fixa; não decide partições nem produz rótulos automaticamente.

4. TREINAR, PREVER E COMPARAR
python camada3.py --projeto resultados/c3_preparo/projeto.json --anotacoes notas.json --particoes particoes.csv --evidencias evidencias.json --config configuracao.json --experimentos --encoder clip --clip-dir modelos/clip --saida resultados/experimento
Alternativa CPU leve: substitua --encoder clip --clip-dir ... por --encoder descritores.
Descritores são histograma RGB/grade visual, NÃO CLIP/VLM nem compreensão semântica.
CLIP usa apenas o encoder visual congelado; textos usam TF-IDF de caracteres.
Não há fine-tuning de CLIP, geração de justificativa em linguagem natural ou LLM.
Cabeças por D1–D6: regressão logística multinomial treinada em rótulos humanos.
As explicações mostram contribuições de features, não conclusões causais.
Categorias-alvo: média dos três critérios, arredondamento half-up para 0/1/2.
Registre essa discretização no artigo; não confundir com notas individuais.

MÉTODOS
textual: texto. multimodal: texto + imagem. completo: esses canais + metadados,
proveniência, referências e características C1/C2. Os atributos desejados devem
ser descritos nos campos text/metadata, sem incluir rótulos derivados.
deterministica: agrega observações documentadas em observations.D1..D6,
três critérios value/note/evidence por dimensão, independentes do ground truth.
Não copia notas humanas para fingir previsões. Sem observações, abstém-se.
Observações devem vir de verificações pré-definidas e documentadas; sua coleta
é externa. Não há modelo semântico automático escondido nessa baseline.

ABLAÇÕES E AUSÊNCIAS
sem_text/image/metadata/provenance/references/checks: RETREINA omitindo o canal.
completo_ausencia_*: modelo completo com modalidade essencial faltante no teste;
produz EI/abstenção, sem inventar evidência. D1–D6 são saídas independentes:
retirar D1–D5 da agregação é sensibilidade do SHS; retirar D6 omite somente III.
Essas duas operações são reportadas separadamente, não como a mesma ablação.

CONFIGURAÇÃO
JSON tem camada3, research, limits e experiment. --preparar exporta exemplo.
experiment: C=1, max_iter=2000, max_features=3000, holdout_fields=["city"],
require_all_classes=true, ablations=true, missing_scenarios=true, bootstrap=500,
seed=42. Pesos/limiares são fixados antes dos testes, não otimizados no teste.
Por padrão, treino sem três classes abstém-se; não fabrica a classe ausente.
Sem convergência, o modelo também se abstém. Ajuste somente em desenvolvimento.
research.mode=confirmatory exige referência independente descrita, protocolo
fixado e anotações rastreáveis; esses controles não certificam validade científica.

SAÍDAS
modelos/*.joblib: encoders e classificadores locais (nunca carregue pickle/joblib
de origem desconhecida). previsoes.json/csv: classe, probabilidades, motivo,
contribuições e versão. avaliacao_experimentos.json/csv: resultados separados
para validacao/teste/externo, macro-F1, MAE, kappa quadrático, Brier multiclasse,
ECE (10 bins), cobertura e abstenção; bootstrap de grupos inclui abstidos.
Os ICs são percentis 95%; menos de dois grupos produz intervalo indisponível.
Métricas de acerto/calibração são condicionais às previsões não abstidas;
consulte sempre a cobertura. Probabilidades não são calibradas automaticamente.
indicadores_previstos.csv: SHS/III previstos, separados dos indicadores humanos.
concordancia_dimensoes.csv: kappa por unidade/dimensão, separando fonte/registro.
concordancia.csv mantém a análise legada de critérios agrupados, apenas auxiliar.
experimentos.json: configuração, hashes de modelos e encoder, escopo e avisos.
custos.csv: treino/inferência/extração, CPU, RSS amostrado, tamanho dos artefatos.
Encoder visual compartilhado é medido separadamente; inclua esse custo ao comparar
métodos que usam imagem. CPU é o backend desta versão; não há medição de GPU.
Custo monetário local não é estimado. RSS pode ser null se o SO impedir leitura.
Imagens usadas são copiadas; evidencias_resolvidas.json permite repetir a execução.

AUTOTESTE EXECUTÁVEL
python camada3.py --autoteste --saida resultados/autoteste
Gera dados e rótulos artificiais e executa modelos/ablações com descritores.
Este autoteste NÃO testa a qualidade de um checkpoint CLIP nem produz resultados
empíricos para o artigo. O adaptador CLIP precisa ser validado com seus pesos e
imagens reais. Os resultados antigos CAR/Louveira não são reproduzidos por definição.
Os scripts implementam o fluxo; o experimento científico exige executar com dados,
rótulos e modelos adequados, além de revisar o artigo para a arquitetura escolhida.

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

VERSION = '3.1.0-python'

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



import argparse

from copy import deepcopy




RUBRIC = {'DIMS': [['D1',
           'Responsabilidade e transparência',
           ['Identificação do responsável',
            'Finalidade, escopo e limitações',
            'Verificabilidade do processo']],
          ['D2',
           'Evidências de suporte',
           ['Evidência direta', 'Compatibilidade com a afirmação', 'Independência das evidências']],
          ['D3',
           'Proveniência',
           ['Datas e versões',
            'Histórico de transformações',
            'Referencial e processamento técnico']],
          ['D4',
           'Consistência multimodal',
           ['Texto e geometria',
            'Imagem independente e geometria',
            'Atributos e evidência visual']],
          ['D5',
           'Referências formais',
           ['Identificação da referência', 'Acessibilidade', 'Pertinência']],
          ['D6',
           'Indícios de inconsistência',
           ['Inconsistência temporal',
            'Inconsistência entre versões ou evidências',
            'Descontextualização espacial ou semântica']]],
 'GUIDES': [['Não identificável.', 'Identificação parcial.', 'Responsável e canal verificáveis.'],
            ['Finalidade, escopo e limitações ausentes.',
             'Descrição parcial.',
             'Finalidade, escopo e limitações claros.'],
            ['Origem/processo não verificáveis.',
             'Verificáveis parcialmente.',
             'Origem e processo auditáveis.'],
            ['Sem evidência direta de suporte.',
             'Evidência incompleta ou de difícil acesso.',
             'Evidência direta acessível e suficiente.'],
            ['A evidência contradiz a afirmação.',
             'Sustenta parte da afirmação.',
             'Sustenta completamente a afirmação.'],
            ['Sem evidência independente.',
             'Evidência adicional dependente ou parcialmente independente.',
             'Pelo menos duas evidências independentes e concordantes.'],
            ['Sem data ou versão verificável.',
             'Informação temporal/versionamento parcial.',
             'Criação, atualização e versão identificáveis e coerentes.'],
            ['Sem transformações documentadas.',
             'Algumas transformações descritas.',
             'Histórico rastreável por logs, versões ou documentação.'],
            ['CRS, formato ou operações essenciais desconhecidos.',
             'Informações técnicas parciais.',
             'CRS, formato e operações documentados.'],
            ['Texto incompatível com entidade/localização.',
             'Compatibilidade parcial ou ambígua.',
             'Texto, entidade e localização compatíveis.'],
            ['Imagem independente incompatível.',
             'Compatibilidade parcial ou limitada pela resolução.',
             'Compatibilidade espacial e semântica.'],
            ['Atributos contradizem a imagem independente.',
             'Coerência parcial.',
             'Coerência nos elementos observáveis.'],
            ['Referência ausente ou não identificável.',
             'Referência incompleta.',
             'URL, DOI, órgão, título ou versão suficientes.'],
            ['Referência indisponível.',
             'Acesso parcial ou não fornecido.',
             'Referência acessível e consultável.'],
            ['Não sustenta a afirmação.', 'Sustenta parcialmente.', 'Sustenta diretamente.'],
            ['Sem inconsistência temporal observada nas evidências examinadas.',
             'Inconsistência menor ou não resolvida.',
             'Inconsistência grave documentada.'],
            ['Sem indício observável nas evidências examinadas.',
             'Indício moderado ou inconclusivo.',
             'Indício forte documentado ou conflito de versões.'],
            ['Sem indício de descontextualização nas evidências examinadas.',
             'Possibilidade parcial ou inconclusiva.',
             'Uso fora do contexto original documentado.']]}

DIMS, GUIDES = RUBRIC['DIMS'], RUBRIC['GUIDES']

def mean(a):
    return sum(a)/len(a) if a else None

def flag(v):
    if v is True or v==1 or v in ('1','true'):
        return 1
    if v is False or v==0 or v in ('0','false'):
        return 0
    return None

def numeric(v):
    try:
        return v is not None and v!='' and math.isfinite(float(v))
    except (ValueError,TypeError):
        return False

def new_project():
    return dict(schema='camada3-project-v1',version=VERSION,id=str(uuid4()),created=now(),
        name='Experimento Camada 3',source='',region='',period='',purpose='piloto',records=[],files=[],
        c1=None,c2Manifest=None,annotations=[],evidence={},predictions=[],history=[],
        config=dict(minCoverage=1,confidence=.7,gis='c1_equal_alerts_separate_v1',weights=[.2]*5,seed=42,bootstrap=500,gis_min_coverage=.75,
                    weight_sensitivity_factors=[.75,1.25],gis_approved=False,
                    gis_formula='c1_equal_alerts_separate_v1',gis_weights=[.25]*4),
        research=dict(mode='exploratory',reference_independent=None,reference_description='',protocol_locked=False,endpoints={'primary':'D4','secondary':['D6'],'exploratory':['D1','D2','D3','D5']},
                      indicator_name='Índice de Indícios de Inconsistência',test_selection='',protocol_date=''),limits=resolved_limits())

def normalize_records(features,id_key,limits=None):
    if not features:raise ValueError('Entrada vazia.')
    check_limit(len(features),'features',limits)
    ids=set();records=[]
    for f in features:
        p=f.get('properties') or {}
        id=f.get('id') if id_key=='@feature' else p.get(id_key)
        if id is None or str(id).strip()=='':
            raise ValueError('Identificador ausente.')
        id=str(id)
        if id in ids or id in ('@source','__proto__','constructor','prototype'):
            raise ValueError('Identificador duplicado ou reservado: '+id)
        ids.add(id)
        records.append(dict(id=id,properties=p,geometry=f.get('geometry'),sourceId=str(p.get('_lab_source_id',p.get('osm_id',id))),
                            source='',region='',period='',group='',split='piloto',c1Checks=None,c1Match=None))
    return records

def c2_checks(r):
    result=[]
    for k in ['z_area','iqr_area','lof','complexidade']:
        f=flag(r['properties'].get('c2_flag_'+k))
        result.append(dict(test=k,value=None if f is None else 1-f))
    return result

def gis(r,min_coverage=.75):
    c1=r.get('c1Checks') or [dict(test=k,value=None) for k in ['CRS','geometria','duplicação','sobreposição']]
    if len(c1)!=4 or any(x.get('value') not in (None,0,1) for x in c1):
        raise ValueError('GIS requer quatro verificações C1 binárias ou nulas.')
    c2=c2_checks(r)
    one=[x['value'] for x in c1 if x['value'] is not None]
    two=[x['value'] for x in c2 if x['value'] is not None]
    if not 0<min_coverage<=1:raise ValueError('gis_min_coverage deve estar em (0,1].')
    known=one+two;coverage=len(known)/8
    lower=sum(known)/8;upper=(sum(known)+8-len(known))/8
    return dict(value=.5*mean(one)+.5*mean(two) if len(one)==4 and len(two)==4 else None,
                c1=mean(one),c2=mean(two),coverage=coverage,checks=c1+c2,
                observed_score=mean(known) if known and coverage>=min_coverage else None,
                lower_bound=lower,upper_bound=upper,
                status='complete' if coverage==1 else 'partial' if coverage>=min_coverage else 'insufficient',
                missing_tests=[x['test'] for x in c1+c2 if x['value'] is None],
                coverage_pattern=''.join('1' if x['value'] is not None else '0' for x in c1+c2),
                interpretation='Limites de desconhecimento com pesos fixos; não são intervalo de confiança ou probabilidade.')

def gis_proposal(r,config):
    """Candidato C1; alertas C2 não são penalizações. Aprovação explícita obrigatória."""
    if config.get('gis_formula','c1_equal_alerts_separate_v1')!='c1_equal_alerts_separate_v1':
        raise ValueError('Fórmula GIS desconhecida; migre explicitamente o projeto antigo.')
    weights=config.get('gis_weights',[.25]*4)
    if len(weights)!=4 or any(not numeric(w) or w<0 for w in weights) or sum(weights)<=0:
        raise ValueError('gis_weights: quatro pesos finitos não negativos com soma positiva.')
    weights=[w/sum(weights) for w in weights]
    checks=r.get('c1Checks') or [dict(test=k,value=None) for k in ('CRS','geometria','duplicação','sobreposição')]
    if len(checks)!=4 or any(c.get('value') not in (None,0,1) for c in checks):raise ValueError('GIS: verificações C1 inválidas.')
    known=[i for i,c in enumerate(checks) if c['value'] is not None]
    coverage=sum(weights[i] for i in known)
    lower=sum(weights[i]*checks[i]['value'] for i in known)
    upper=lower+sum(weights[i] for i in range(4) if i not in known)
    complete=all(c['value'] is not None for c in checks)
    approved=config.get('gis_approved') is True
    return dict(value=lower if approved and complete else None,candidate=lower if complete else None,
        formula='c1_equal_alerts_separate_v1',approved=approved,coverage=coverage,
        observed_score=None,lower_bound=lower,upper_bound=upper,
        status='pending_approval' if not approved else 'complete' if complete else 'insufficient',
        missing_tests=[c['test'] for c in checks if c['value'] is None],
        coverage_pattern=''.join('1' if c['value'] is not None else '0' for c in checks),
        anomaly_alerts=[dict(test=c['test'],alert=None if c['value'] is None else 1-c['value']) for c in c2_checks(r)],
        interpretation='Proposta de integridade geométrica C1; pesos fixos; limites de desconhecimento. Alertas C2 separados.')


def dimension(annotation,k):
    if not annotation:
        return dict(value=None,coverage=0,status='EI')
    if len(annotation.get('criteria',[]))!=18:
        raise ValueError('Uma anotação deve conter exatamente 18 critérios.')
    c=annotation['criteria'][k*3:k*3+3]
    # NA sem justificativa permanece como evidência insuficiente, evitando inflação do score.
    app=[x for x in c if x.get('value')!='NA' or not str(x.get('note') or '').strip()]
    known=[x for x in app if str(x.get('value')) in ('0','1','2') and str(x.get('note') or '').strip()]
    return dict(value=mean([float(x['value']) for x in known])/2 if app and len(known)==len(app) else None,
                coverage=len(known)/len(app) if app else None,
                status='NA' if not app else 'calculado' if len(known)==len(app) else 'EI')

def scores(annotation,config,omit=None):
    weights=config['weights']
    if len(weights)!=5 or any(not numeric(w) or float(w)<0 for w in weights) or sum(weights)<=0:
        raise ValueError('Informe cinco pesos não negativos, com soma positiva.')
    if not 0<=config['minCoverage']<=1:
        raise ValueError('Cobertura deve estar em [0,1].')
    ds=[dimension(annotation,k) for k in range(6)]
    if omit is not None:
        ds[omit]=dict(value=None,coverage=None,status='NA')
    app=[d for d in ds[:5] if d['status']!='NA']
    known=[d for d in app if d['value'] is not None]
    coverage=len(known)/len(app) if app else 0
    denom=sum(weights[k] for k,d in enumerate(ds[:5]) if d['value'] is not None)
    num=sum(weights[k]*d['value'] for k,d in enumerate(ds[:5]) if d['value'] is not None)
    return dict(iii=ds[5]['value'],indicator_name='Índice de Indícios de Inconsistência',legacy_alias='rmi',shs=num/denom if denom and coverage>=config['minCoverage'] else None,
                rmi=ds[5]['value'],coverage=coverage,ds=ds)

def latest(p,unit,role):
    if '_annotation_index' in p:
        return p['_annotation_index'].get((unit,role))
    rows=sorted([a for a in p['annotations'] if a['unit']==unit and a['role']==role],key=lambda a:a['time'])
    a=rows[-1] if rows else None
    if role=='final' and a and a.get('parents'):
        current=[(latest(p,unit,r) or {}).get('id') for r in ('A','B')]
        if a['parents']!=current:
            return None
    return a

def annotation_template(unit,role,evaluator):
    return dict(id=str(uuid4()),unit=unit,role=role,evaluator=evaluator,time=now(),
                criteria=[dict(value='EI',note='',evidence='') for _ in range(18)],reason='')

def link_c1(p,confirmed=False):
    if not p.get('c1'):
        raise ValueError('Saída C1 ausente.')
    c=p['c1']
    if not c['manifest'].get('metrics',{}).get('after') or not c.get('features'):
        raise ValueError('C1 requer base limpa e auditoria posterior.')
    by_id={str(f['id']):f for f in c['features']};matched=0
    issues_by_id={}
    for finding in c['issues']:
        if finding['phase']!='after':continue
        for id in {finding['id'],finding.get('other')}-{None}:
            issues_by_id.setdefault(str(id),[]).append(finding)
    for r in p['records']:
        r['c1Checks']=None;r['c1Match']=None
        f=by_id.get(r['id'])
        if not f:
            continue
        exact=r.get('geometry') is not None and r['geometry']==f['geometry']
        if not exact and not confirmed:
            continue
        a=issues_by_id.get(r['id'],[])
        def has(names):
            return any(x['test'] in names for x in a)
        invalid=has(['invalid','rings','type','empty','crs'])
        overlap=None if invalid or has(['duplicate']) else 0 if has(['overlap']) else 1 if c['manifest']['metrics']['after']['topology_complete'] else None
        r['c1Checks']=[dict(test='CRS',value=0 if has(['crs']) else 1),dict(test='geometria',value=0 if invalid else 1),
                       dict(test='duplicação',value=None if invalid else 0 if has(['duplicate']) else 1),dict(test='sobreposição',value=overlap)]
        r['c1Match']='ID e geometria idênticos' if exact else 'vínculo declarado pelo pesquisador'
        matched+=1
    return matched

def kappa(pairs):
    if not pairs:
        return None
    a=[0]*3;b=[0]*3;obs=0
    for x,y in pairs:
        a[x]+=1;b[y]+=1;obs+=(x-y)**2/4
    exp=sum((i-j)**2/4*a[i]*b[j]/len(pairs)**2 for i in range(3) for j in range(3))
    return 1-obs/len(pairs)/exp if exp else None

def agreement(p):
    p={**p,'_annotation_index':build_annotation_index(p)}
    rows=[]
    for k in range(6):
        pairs=[]
        for unit in ['@source']+[r['id'] for r in p['records']]:
            a,b=latest(p,unit,'A'),latest(p,unit,'B')
            if not a or not b or a['evaluator']==b['evaluator']:
                continue
            for j in range(3):
                x,y=a['criteria'][k*3+j],b['criteria'][k*3+j]
                if str(x['value']) in ('0','1','2') and str(y['value']) in ('0','1','2'):
                    pairs.append((int(x['value']),int(y['value'])))
        rows.append(dict(dimension=DIMS[k][0],n=len(pairs),kappa=kappa(pairs),mae=mean([abs(x-y) for x,y in pairs])))
    return rows

def validate_predictions(rows,p):
    seen=set();out=[];ids={r['id'] for r in p['records']}
    for r in rows:
        id=str(r['id']);dim=str(r['dimension']).upper();method=str(r.get('method') or '')
        if id not in ids or dim not in [d[0] for d in DIMS] or not method.strip():
            raise ValueError('Predição requer ID conhecido, dimensão D1–D6 e método.')
        key=(method,id,dim)
        if key in seen:
            raise ValueError('Predição duplicada: '+str(key))
        seen.add(key)
        raw=r.get('predicted')
        v=None if raw is None or str(raw) in ('EI','NA','') else float(raw)
        if v is not None and v not in (0,1,2):
            raise ValueError('Classe deve ser 0,1,2 ou EI.')
        v=int(v) if v is not None else None
        prob=[r.get('p'+str(i)) for i in range(3)]
        # Projeto já normalizado pelo laboratório pode conter probs.
        if not any(numeric(x) for x in prob) and r.get('probs') is not None:
            prob=r['probs']
        ps=None
        if any(numeric(x) for x in prob):
            if len(prob)!=3 or not all(numeric(x) for x in prob):
                raise ValueError('Informe p0,p1,p2 juntas.')
            ps=[float(x) for x in prob]
            if any(x<0 or x>1 for x in ps) or abs(sum(ps)-1)>.00001:
                raise ValueError('Probabilidades devem estar em [0,1] e somar 1.')
            if v is not None and ps[v]<max(ps)-1e-8:
                raise ValueError('Classe prevista incompatível com probabilidades.')
        if r.get('threshold') is not None:
            if not numeric(r['threshold']) or not 0<=float(r['threshold'])<=1:raise ValueError('Limiar inválido na previsão.')
            r={**r,'threshold':float(r['threshold'])}
        if r.get('threshold') is None:r={k:v for k,v in r.items() if k!='threshold'}
        out.append({**r,'id':id,'dimension':dim,'predicted':v,'probs':ps})
    return out

def metrics(pairs,classes=None):
    cm=[[0]*3 for _ in range(3)]
    for r in pairs:
        cm[r['truth']][r['predicted']]+=1
    f=[]
    for k in range(3):
        tp=cm[k][k];fp=sum(row[k] for row in cm)-tp;fn=sum(cm[k])-tp
        f.append(2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0)
    classes=sorted(set(r['truth'] for r in pairs)) if classes is None else sorted(set(classes))
    prob=[r for r in pairs if r.get('probs') is not None]
    brier=mean([sum((v-int(k==r['truth']))**2 for k,v in enumerate(r['probs'])) for r in prob])
    ece=None
    if prob:
        ece=0.
        for k in range(10):
            group=[r for r in prob if min(9,math.floor(max(r['probs'])*10))==k]
            if group:
                ece+=len(group)/len(prob)*abs(mean([int(r['truth']==r['predicted']) for r in group])-mean([max(r['probs']) for r in group]))
    return dict(n=len(pairs),macro_f1=mean([f[k] for k in classes]) if pairs and classes else None,
                reference_classes=classes,f1_per_class={str(k):f[k] for k in classes},mae=mean([abs(r['truth']-r['predicted']) for r in pairs]),
                kappa=kappa([(r['truth'],r['predicted']) for r in pairs]),brier=brier,ece=ece,n_prob=len(prob),confusion=cm)

def bootstrap(pairs,n=500,seed=42):
    if any(not r.get('group') for r in pairs):
        return None
    groups=list(dict.fromkeys(r['group'] for r in pairs))
    if len(groups)<2:
        return None
    if type(n) is not int or n<1:
        raise ValueError('Bootstrap requer inteiro positivo.')
    values=[]
    for _ in range(n):
        sample=[]
        for _ in groups:
            seed=(1664525*seed+1013904223)&0xffffffff
            g=groups[math.floor(seed/4294967296*len(groups))]
            sample.extend(r for r in pairs if r['group']==g)
        values.append(metrics(sample,sorted(set(x['truth'] for x in pairs)))['macro_f1'])
    values.sort()
    return [values[math.floor(.025*(n-1))],values[math.floor(.975*(n-1))]]

def leakage(p):
    groups={}
    for r in p['records']:
        if not r.get('group') or r.get('split')=='piloto':
            continue
        groups.setdefault(r['group'],set()).add(r.get('split'))
    conflicts=[g for g,splits in groups.items() if len(splits)>1]
    for field in ('sourceId','parent_id','overlap_group'):
        values={}
        for r in p['records']:
            if r.get('split')=='piloto' or not r.get(field):continue
            values.setdefault(str(r[field]),set()).add(r.get('split'))
        conflicts.extend(field+':'+v for v,splits in values.items() if len(splits)>1)
    return conflicts

def evaluate(p):
    p={**p,'_annotation_index':build_annotation_index(p)}
    if leakage(p):
        raise ValueError('Vazamento por grupo entre partições: '+str(leakage(p)))
    out=[]
    for method in dict.fromkeys(r['method'] for r in p['predictions']):
        for k in range(6):
            eligible=[]
            for r in p['records']:
                if r.get('split')!='teste':
                    continue
                d=dimension(latest(p,r['id'],'final'),k)
                if d['value'] is not None:
                    # Math.round do JS para não negativos, não round bancário do Python.
                    eligible.append((r,math.floor(d['value']*2+.5)))
            if not eligible:
                continue
            pool={x['id']:x for x in p['predictions'] if x['method']==method and x['dimension']==DIMS[k][0]}
            paired=[]
            for r,truth in eligible:
                pred=pool.get(r['id'])
                if not pred or pred['predicted'] is None or (pred.get('probs') is not None and max(pred['probs'])<pred.get('threshold',p['config']['confidence'])):
                    continue
                paired.append({**pred,'truth':truth,'group':r.get('group') or None})
            out.append(dict(method=method,dimension=DIMS[k][0],eligible=len(eligible),coverage=len(paired)/len(eligible),
                            abstention=1-len(paired)/len(eligible),**metrics(paired,classes=sorted(set(truth for r,truth in eligible))),
                            ci95_macro_f1=bootstrap(paired,p['config']['bootstrap'],p['config']['seed'])))
    return out

def build_annotation_index(p):
    index={}
    for a in sorted(p['annotations'],key=lambda a:a['time']):
        index[(a['unit'],a['role'])]=a
    for (unit,role),a in list(index.items()):
        if role=='final' and a.get('parents'):
            current=[(index.get((unit,r)) or {}).get('id') for r in ('A','B')]
            if a['parents']!=current:index.pop((unit,role))
    return index

def research_readiness(p):
    declaration=p.get('research') or {}
    mode=declaration.get('mode','exploratory')
    if mode not in ('exploratory','confirmatory'):
        raise ValueError('research.mode: exploratory ou confirmatory.')
    pending=[]
    if not p['config'].get('gis_approved'):pending.append('Fórmula GIS candidata ainda não aprovada.')
    if declaration.get('reference_independent') is not True:pending.append('Referência independente não declarada.')
    if not str(declaration.get('reference_description') or '').strip():pending.append('Descrever origem e protocolo da referência.')
    if declaration.get('protocol_locked') is not True:pending.append('Protocolo/parâmetros não declarados como fixados antes do teste.')
    tests=[r for r in p['records'] if r.get('split')=='teste']
    if not tests:pending.append('Nenhum registro na partição teste.')
    if any(not r.get('group') for r in tests):pending.append('Registros de teste sem grupo espacial/fonte.')
    for r in tests:
        a,b,final=(latest(p,r['id'],role) for role in ('A','B','final'))
        if not a or not b or not final or a.get('evaluator')==b.get('evaluator') or final.get('evaluator') in (a.get('evaluator'),b.get('evaluator')) or final.get('parents')!=[a['id'],b['id']] or not str(final.get('reason') or '').strip():
            pending.append('Referência final sem adjudicação rastreável por dois avaliadores distintos: '+r['id'])
            break
        if any(str(x.get('value')) in ('0','1','2') and not str(x.get('evidence') or '').strip() for x in final['criteria']):
            pending.append('Critérios finais avaliados sem referência explícita à evidência: '+r['id'])
            break
    if not p['predictions']:pending.append('Sem previsões externas para comparação preditiva.')
    if any(not x.get('version') or not x.get('run_id') for x in p['predictions']):pending.append('Previsões sem version/run_id.')
    if leakage(p):pending.append('Grupo aparece em mais de uma partição.')
    return dict(mode=mode,status='requirements_declared' if not pending else 'pending',pending=pending,
                note='Verificação documental computável; não comprova independência real, qualidade dos rótulos ou validade científica.')

def weight_sensitivity(annotation,config):
    output=[];base=[float(w) for w in config['weights']]
    for k in range(5):
        for factor in config.get('weight_sensitivity_factors',[.75,1.25]):
            if not numeric(factor) or float(factor)<=0:raise ValueError('Fatores de sensibilidade devem ser positivos.')
            weights=base.copy();weights[k]*=float(factor);total=sum(weights)
            if not total:raise ValueError('Soma dos pesos deve ser positiva.')
            weights=[w/total for w in weights]
            v=scores(annotation,{**config,'weights':weights})
            output.append(dict(dimension=DIMS[k][0],factor=float(factor),weights=weights,shs=v['shs'],rmi=v['rmi']))
    return output

def report_project(p):
    p=dict(p)  # cache local e previsões normalizadas, sem duplicar geometrias/anexos
    for k in ['confidence','minCoverage','gis_min_coverage']:
        value=p['config'].get(k,.75 if k=='gis_min_coverage' else None)
        if not numeric(value) or not 0<=float(value)<=1:raise ValueError(k+' deve ser finito em [0,1].')
    for k in ['bootstrap','seed']:
        value=p['config'].get(k)
        if type(value) is not int or value<(1 if k=='bootstrap' else 0):raise ValueError(k+' deve ser inteiro válido.')
    ids=[r['id'] for r in p['records']]
    if len(ids)!=len(set(ids)):raise ValueError('IDs duplicados.')
    check_limit(len(ids),'features',p.get('limits'))
    p['_annotation_index']=build_annotation_index(p)
    valid_units=set(ids)|{'@source'}
    for a in p['annotations']:
        if a['unit'] not in valid_units or a['role'] not in ('A','B','final'):
            raise ValueError('Anotação com unidade ou papel inválido.')
        for k in range(6):
            dimension(a,k)
    p['predictions']=validate_predictions(p['predictions'],p)
    readiness=research_readiness(p)
    if readiness['mode']=='confirmatory' and readiness['pending']:
        raise ValueError('Avaliação confirmatória bloqueada: '+'; '.join(readiness['pending']))
    source=scores(latest(p,'@source','final'),p['config'])
    rows=[];sensitivity=[];weight_rows=[];gis_sensitivity=[]
    for r in p['records']:
        a=latest(p,r['id'],'final');s=scores(a,p['config']);g=gis_proposal(r,p['config'])
        rows.append(dict(id=r['id'],gis=g['value'],gis_candidate=g['candidate'],gis_formula=g['formula'],anomaly_alerts=g['anomaly_alerts'],gis_coverage=g['coverage'],
                         gis_observed_partial=g['observed_score'],gis_lower_bound=g['lower_bound'],gis_upper_bound=g['upper_bound'],
                         gis_status=g['status'],gis_missing=g['missing_tests'],gis_coverage_pattern=g['coverage_pattern'],
                         c2_unavailable_reason=r['properties'].get('c2_reason') or None,
                         gis_missing_reasons={test:(r['properties'].get('c2_reason') or (p.get('c2Manifest') or {}).get('methods',{}).get(test,{}).get('motivo') or 'Verificação ausente, topologia incompleta ou geometria não elegível; consultar C1/C2.') for test in g['missing_tests']},
                         shs=s['shs'],iii=s['rmi'],rmi=s['rmi'],
                         evidence_coverage=s['coverage'],source_shs=source['shs'],source_iii=source['rmi'],source_rmi=source['rmi'],
                         **{DIMS[k][0]:d['value'] for k,d in enumerate(s['ds'])}))
        base_weights=p['config'].get('gis_weights',[.25]*4)
        for component in range(4):
            for factor in (0.,.75,1.25):
                weights=list(base_weights);weights[component]*=factor
                if sum(weights)<=0:continue  # Omissão não pode deixar a fórmula sem componentes.
                scenario=gis_proposal(r,{**p['config'],'gis_weights':weights})
                gis_sensitivity.append(dict(id=r['id'],component=component,factor=factor,weights=weights,
                    candidate=scenario['candidate'],value=scenario['value'],lower_bound=scenario['lower_bound'],upper_bound=scenario['upper_bound'],coverage=scenario['coverage'],status=scenario['status']))
        if a is not None:
            weight_rows.extend(dict(id=r['id'],**w) for w in weight_sensitivity(a,p['config']))
        for k in (range(5) if a is not None else []):
            sensitivity.append(dict(id=r['id'],omitted=DIMS[k][0],shs=scores(a,p['config'],k)['shs'],
                                    type='sensibilidade de dimensão; não é ablação de modelo'))
    return dict(schema='camada3-python-result-v2',records=rows,source=source,agreement=agreement(p),
                evaluation=evaluate(p),gis_sensitivity=gis_sensitivity,sensitivity=sensitivity,weight_sensitivity=weight_rows,readiness=readiness,config=p['config'],
                pending=['Treinamento/inferência são executados com --experimentos ou previsões externas; evidências reais continuam necessárias.',
                         'GIS é fórmula piloto exploratória, não probabilidade calibrada.',
                         'Processamento de pixels no experimento não comprova alinhamento espacial/temporal nem independência da imagem.'])

def export_result(p,folder,report=None):
    folder=Path(folder);r=report if report is not None else report_project(p)
    save_json(folder/'projeto.json',p);save_json(folder/'resultado.json',r)
    for key,name in [('records','indicadores'),('agreement','concordancia'),('evaluation','avaliacao'),('sensitivity','sensibilidade'),('weight_sensitivity','sensibilidade_pesos')]:
        save_csv(folder/(name+'.csv'),r[key])
    save_csv(folder/'sensibilidade_gis.csv',r['gis_sensitivity'])
    save_json(folder/'rubrica.json',RUBRIC)
    save_json(folder/'pendencias_validacao.json',r['readiness'])
    return r


def read_config(path,layer):
    """Recusa chaves desconhecidas para não ignorar configurações por engano."""
    cfg=load_json(path) if path else {}
    allowed={f'camada{layer}','limits','dataset'} if layer<3 else {'camada3','research','limits','experiment'}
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



# Experimentos supervisionados: entradas explícitas, nenhum serviço externo.
def evidence_package(path,p):
    from PIL import Image
    root=Path(path).resolve().parent;obj=load_json(path)
    if obj.get('schema')!='geoaudit-evidence-v1':raise ValueError('schema de evidências inválido.')
    allowed={r['id'] for r in p['records']};out={};seen_images={};files=[]
    for row in obj.get('records',[]):
        e=deepcopy(row);id=str(e['id'])
        if id not in allowed or id in out:raise ValueError('ID de evidência repetido/desconhecido: '+id)
        if any(k in e for k in ('truth','label','annotations','final','predicted')):
            raise ValueError('Não inclua rótulos ou previsões nas entradas do modelo.')
        for key in ('text','metadata','provenance','references'):
            if not isinstance(e.get(key,''),str):raise ValueError(key+' deve ser texto.')
        image=e.get('image')
        if image:
            if image.get('independent') is not True or image.get('alignment_verified') is not True:
                raise ValueError('Imagem requer independência e alinhamento declarados: '+id)
            if any(not str(image.get(k,'')).strip() for k in ('source','date','license','alignment_note')):
                raise ValueError('Imagem requer source/date/license/alignment_note: '+id)
            file=(root/image['path']).resolve()
            if not file.is_relative_to(root):raise ValueError('Imagem fora da pasta das evidências: '+id)
            if image.get('sha256')!=digest(file):raise ValueError('Hash de imagem divergente: '+id)
            with Image.open(file) as im:
                if im.width*im.height>40_000_000:raise ValueError('Imagem muito grande; recorte previamente.')
                im.verify()
            e['image']={**image,'path':str(file)};files.append(str(file))
            seen_images.setdefault(image['sha256'],[]).append(id)
        out[id]=e
    records={r['id']:r for r in p['records']}
    for ids in seen_images.values():
        splits={records[id].get('split') for id in ids}
        if len({records[id].get('group') for id in ids})>1:raise ValueError('Imagem idêntica exige mesmo grupo: '+str(ids))
        if len(splits-{'piloto'})>1:raise ValueError('Imagem idêntica em partições diferentes: '+str(ids))
    for id,e in out.items():
        if e.get('derived_from_ground_truth') is not False:
            raise ValueError('Declare derived_from_ground_truth=false após verificar a origem: '+id)
    if not out:raise ValueError('Pacote de evidências vazio.')
    return out,files,obj.get('dataset_kind','unknown')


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


def spatial_views(im,image):
    from PIL import Image,ImageDraw
    context=im.convert('RGB');mask=Image.new('L',context.size,0)
    polygons=image.get('footprint_pixels') or []
    for polygon in polygons:
        if not polygon:raise ValueError('Pegada sem anel exterior.')
        for i,ring in enumerate(polygon):
            if len(ring)<4 or ring[0]!=ring[-1]:raise ValueError('Anel da pegada deve estar fechado.')
            if any(len(pt)!=2 or not all(numeric(x) for x in pt) or not (0<=pt[0]<im.width and 0<=pt[1]<im.height) for pt in ring):
                raise ValueError('Coordenadas de footprint_pixels fora da imagem.')
            ImageDraw.Draw(mask).polygon([tuple(pt) for pt in ring],fill=255 if i==0 else 0)
    if polygons and not mask.getbbox():raise ValueError('Máscara da pegada vazia.')
    return [context,Image.composite(context,Image.new('RGB',context.size),mask)]


def evidence_reason(e,dimension,channels,removed=None,cfg=None):
    """Matriz mínima por dimensão; limites numéricos serão aprovados no protocolo."""
    quality=(e.get('quality_by_dimension') or {}).get(dimension)
    if quality=='NA':return 'NA:dimensão declarada não aplicável.'
    if channels==['availability']:return None  # Controle diagnóstico; não valida evidência espacial.
    requirement=(cfg or {}).get('evidence_requirements',{}).get(dimension,{})
    for modality in requirement.get('required',[]):
        if modality==removed or not e.get(modality):return 'EI:modalidade obrigatória ausente: '+modality
    for key in requirement.get('required_metadata',[]):
        if not (e.get('image') or {}).get(key):return 'EI:metadado de imagem obrigatório ausente: '+key
    for key,limit in requirement.get('max_quality',{}).items():
        value=(e.get('quality_measurements') or {}).get(key)
        if not numeric(value) or value<0 or value>limit:return 'EI:qualidade insuficiente ou não medida: '+key
    if dimension=='D4':
        im=e.get('image') or {}
        if removed=='image' or 'image' not in channels:return 'EI:D4 requer modalidade visual espacial.'
        if not im.get('footprint_pixels'):return 'EI:D4 requer footprint_pixels alinhada ao recorte.'
        if im.get('context_verified') is not True:return 'EI:D4 requer contexto ao redor da pegada verificado.'
    quality=(e.get('quality_by_dimension') or {}).get(dimension)
    if quality=='NA':return 'NA:dimensão declarada não aplicável.'
    if quality=='insufficient':return 'EI:qualidade da evidência insuficiente.'
    return None


def encode_images(evidence,encoder,clip_dir=None):
    """CLIP congelado local ou descritor visual simples, sempre identificados."""
    import numpy as np
    from PIL import Image
    vectors={};manifest=dict(encoder=encoder)
    available=[(id,e['image']['path']) for id,e in evidence.items() if e.get('image')]
    if encoder=='clip':
        if not clip_dir or not Path(clip_dir).is_dir():raise ValueError('CLIP exige --clip-dir com pesos locais.')
        import torch,transformers
        from transformers import CLIPModel,CLIPImageProcessor
        major=int(transformers.__version__.split('.')[0])
        if major!=4:raise ValueError('Este adaptador exige transformers >=4.53,<5; consulte instalação.')
        torch.manual_seed(42)
        model=CLIPModel.from_pretrained(clip_dir,local_files_only=True,use_safetensors=True).cpu().eval()
        processor=CLIPImageProcessor.from_pretrained(clip_dir,local_files_only=True)
        manifest.update(version=transformers.__version__,torch=torch.__version__,device='cpu',frozen=True,
            weights={str(f.relative_to(clip_dir)):digest(f) for f in sorted(Path(clip_dir).rglob('*')) if f.is_file()},
            size_bytes=sum(f.stat().st_size for f in Path(clip_dir).rglob('*') if f.is_file()),
            note='CLIP codifica a imagem; texto usa TF-IDF. Cabeças ordinais supervisionadas locais.')
        for id,path in available:
            with Image.open(path) as im:views=spatial_views(im,evidence[id]['image'])
            batch=processor(images=views,return_tensors='pt')
            with torch.inference_mode():v=model.get_image_features(**batch).cpu().numpy()
            v=v/(np.linalg.norm(v,axis=1,keepdims=True)+1e-12)
            vectors[id]=v.ravel()
    elif encoder=='descritores':
        manifest.update(version='rgb-histogram-grid-v1',device='cpu',size_bytes=0,
            note='Baseline visual de baixo nível; não é CLIP/VLM nem compreensão semântica de imagem.')
        for id,path in available:
            with Image.open(path) as im:views=spatial_views(im,evidence[id]['image'])
            parts=[]
            for view in views:
                arr=np.asarray(view.resize((32,32)),dtype=float)/255
                hist=np.concatenate([np.histogram(arr[:,:,c],bins=8,range=(0,1),density=False)[0]/1024 for c in range(3)])
                grid=arr.reshape(4,8,4,8,3).mean(axis=(1,3)).ravel()
                parts.append(np.concatenate([hist,grid,arr.mean(axis=(0,1)),arr.std(axis=(0,1))]))
            vectors[id]=np.concatenate(parts)
    else:raise ValueError('Encoder: clip ou descritores.')
    manifest['spatial_representation']='context_then_masked_footprint_v1; missing footprint = black second view; D4 abstains'
    return vectors,manifest


def validate_dependency_groups(p,evidence):
    """Objetos derivados e recortes sobrepostos devem formar o mesmo grupo."""
    from shapely.geometry import box
    from shapely.strtree import STRtree
    identities={};images={}
    for r in p['records']:
        if r.get('split')=='piloto':continue
        e=evidence.get(r['id'],{})
        for key in ('sourceId','parent_id','overlap_group'):
            value=r.get(key) or e.get(key)
            if value:
                identity=(key,str(value));previous=identities.setdefault(identity,r['group'])
                if previous!=r['group']:raise ValueError('Dependência exige mesmo grupo: '+str(identity))
        im=e.get('image') or {};bounds=im.get('bounds');crs=im.get('crs')
        if bounds is not None:
            if not crs or len(bounds)!=4 or not all(numeric(x) for x in bounds) or bounds[0]>=bounds[2] or bounds[1]>=bounds[3]:raise ValueError('bounds/crs do recorte inválidos.')
            from pyproj import Transformer
            # Comparar recortes em um CRS comum; transformação densificada da caixa.
            common=Transformer.from_crs(crs,'EPSG:4326',always_xy=True).transform_bounds(*bounds,densify_pts=21)
            images.setdefault('EPSG:4326',[]).append((box(*common),r))
        elif p.get('research',{}).get('mode')=='confirmatory' and im:
            raise ValueError('Imagem confirmatória exige bounds e crs para verificar sobreposição.')
    for entries in images.values():
        tree=STRtree([g for g,r in entries])
        for i,(geom,r) in enumerate(entries):
            for j in tree.query(geom,predicate='intersects'):
                if j<=i:continue
                other,record=entries[j]
                if geom.intersection(other).area>0 and r['group']!=record['group']:
                    raise ValueError('Recortes sobrepostos exigem mesmo grupo: '+r['id']+' / '+record['id'])


def check_experiment(p,evidence,cfg):
    if leakage(p):raise ValueError('Vazamento entre grupos: '+str(leakage(p)))
    validate_dependency_groups(p,evidence)
    ids={r['id'] for r in p['records']};seen=set()
    for r in p['records']:
        if r['id'] in seen:raise ValueError('ID duplicado.')
        seen.add(r['id'])
        if r.get('split') not in ('piloto','treino','validacao','teste','externo'):raise ValueError('Partição inválida.')
        if r['split']!='piloto' and not r.get('group'):raise ValueError('Defina grupo de dependência para '+r['id'])
        if r['split']!='piloto' and r['id'] not in evidence:raise ValueError('Evidências ausentes: '+r['id'])
    for field in cfg['holdout_fields']:
        mapping={}
        for r in p['records']:
            if r['split']=='piloto':continue
            value=evidence[r['id']].get(field)
            if not isinstance(value,str) or not value.strip():raise ValueError('Campo de bloqueio ausente: '+field)
            mapping.setdefault(value,set()).add('desenvolvimento' if r['split'] in ('treino','validacao') else r['split'])
        if any(len(v)>1 for v in mapping.values()):raise ValueError('Vazamento por '+field+' entre partições.')
    if not any(r['split']=='treino' for r in p['records']) or not any(r['split']=='teste' for r in p['records']):
        raise ValueError('Experimento requer treino e teste declarados.')
    if p.get('research',{}).get('mode')=='confirmatory':
        if not cfg['evidence_requirements_approved']:raise ValueError('Aprove a matriz de evidências antes do experimento confirmatório.')
        if not p['config'].get('gis_approved'):raise ValueError('Aprove a fórmula GIS antes do experimento confirmatório.')
        if not p.get('research',{}).get('test_selection') or not p['research'].get('protocol_date'):
            raise ValueError('Documente test_selection e protocol_date antes do teste.')
        if not p['research'].get('protocol_locked'):raise ValueError('Congele o protocolo antes do teste.')
        if not cfg['holdout_fields']:raise ValueError('Declare holdout_fields (ex.: city) no modo confirmatório.')
        for r in p['records']:
            if r['split']=='piloto':continue
            a,b,f=(latest(p,r['id'],role) for role in ('A','B','final'))
            if not a or not b or not f or a['evaluator']==b['evaluator'] or f.get('evaluator') in (a['evaluator'],b['evaluator']) or f.get('parents')!=[a['id'],b['id']]:
                raise ValueError('Anotações A/B/final independentes necessárias: '+r['id'])
            if not str(f.get('reason','')).strip():raise ValueError('Adjudicação sem justificativa: '+r['id'])
            for c in f['criteria']:
                if str(c.get('value')) in ('0','1','2') and not str(c.get('evidence','')).strip():
                    raise ValueError('Anotação sem referência à evidência: '+r['id'])


def experiment_config(raw=None):
    cfg=dict(C=1.,max_iter=2000,max_features=3000,holdout_fields=['city'],
        require_all_classes=True,ablations=True,missing_scenarios=True,bootstrap=500,seed=42,threshold_grid=[0.,.4,.5,.6,.7,.8,.9],min_validation_coverage=.5,comparison_methods=['multimodal','completo','deterministica'],evidence_requirements_approved=False,
        evidence_requirements={d[0]:dict(required=['text','image','metadata'] if d[0]=='D4' else [],required_metadata=[],max_quality={}) for d in DIMS})
    if set(raw or {})-set(cfg):raise ValueError('Chave desconhecida em experiment.')
    cfg.update(raw or {})
    for key in ('max_iter','max_features','bootstrap'):
        if type(cfg[key]) is not int or cfg[key]<1:raise ValueError(key+' deve ser inteiro positivo.')
    if type(cfg['seed']) is not int or cfg['seed']<0:raise ValueError('seed inválida.')
    if not numeric(cfg['C']) or cfg['C']<=0:raise ValueError('C deve ser positivo.')
    for key in ('require_all_classes','ablations','missing_scenarios'):
        if type(cfg[key]) is not bool:raise ValueError(key+' deve ser booleano.')
    if not isinstance(cfg['holdout_fields'],list) or any(x not in ('city','source','period','region') for x in cfg['holdout_fields']):
        raise ValueError('holdout_fields: lista de city/source/period/region.')
    if not isinstance(cfg['threshold_grid'],list) or not cfg['threshold_grid'] or any(not numeric(x) or not 0<=x<=1 for x in cfg['threshold_grid']):raise ValueError('threshold_grid inválida.')
    if not numeric(cfg['min_validation_coverage']) or not 0<cfg['min_validation_coverage']<=1:raise ValueError('min_validation_coverage inválida.')
    if not isinstance(cfg['comparison_methods'],list) or len(set(cfg['comparison_methods']))<2:raise ValueError('comparison_methods requer ao menos dois métodos distintos.')
    if type(cfg['evidence_requirements_approved']) is not bool:raise ValueError('Aprovação da matriz deve ser booleana.')
    if not isinstance(cfg['evidence_requirements'],dict) or set(cfg['evidence_requirements'])!={d[0] for d in DIMS}:raise ValueError('Matriz requer D1–D6.')
    for dimension,rule in cfg['evidence_requirements'].items():
        if set(rule)-{'required','required_metadata','max_quality'}:raise ValueError('Chave desconhecida na matriz.')
        if any(x not in ('text','image','metadata','provenance','references') for x in rule.get('required',[])):raise ValueError('Modalidade inválida na matriz.')
        if any(not numeric(v) or v<0 for v in rule.get('max_quality',{}).values()):raise ValueError('Limite de qualidade inválido.')
    return cfg


def deterministic_prediction(e,k):
    """Regras fixas sobre observações documentadas, nunca sobre rótulos humanos.

    observations: D1..D6, três itens com value=0/1/2/EI/NA, note, evidence.
    Devem ser aferições independentes das anotações usadas como referência.
    Esta baseline agrega observações; não simula extração semântica automática.
    """
    cs=(e.get('observations') or {}).get(DIMS[k][0])
    if not cs:return None,'Observações independentes ausentes.'
    if len(cs)!=3:raise ValueError('Observações: três critérios por dimensão.')
    if any(str(x.get('value')) in ('0','1','2') and not x.get('evidence') for x in cs):
        raise ValueError('Observação da baseline sem evidência.')
    ann=dict(criteria=[dict(value='EI',note='') for _ in range(18)])
    ann['criteria'][k*3:k*3+3]=cs;d=dimension(ann,k)
    return (math.floor(d['value']*2+.5) if d['value'] is not None else None),'Agregação fixa dos três critérios observados.'


def select_threshold(validation,cfg):
    if not validation:return dict(threshold=None,status='no_validation',n=0)
    classes=sorted(set(x['truth'] for x in validation));candidates=[]
    for threshold in sorted(set(cfg['threshold_grid'])):
        accepted=[x for x in validation if x['confidence']>=threshold]
        coverage=len(accepted)/len(validation)
        if accepted and coverage>=cfg['min_validation_coverage']:
            candidates.append(dict(threshold=threshold,coverage=coverage,macro_f1=metrics(accepted,classes)['macro_f1']))
    if not candidates:return dict(threshold=None,status='no_feasible_threshold',n=len(validation))
    best=max(candidates,key=lambda x:(x['macro_f1'],x['coverage'],-x['threshold']))
    return dict(**best,n=len(validation),status='validation_selected',candidates=candidates,
        criterion='Maior macro-F1 sob cobertura mínima; empate: maior cobertura e menor limiar. Seleção antes das previsões de teste.')


def fit_predict_models(p,evidence,vectors,encoder,cfg,folder):
    import numpy as np,time,joblib,warnings
    from scipy import sparse
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.exceptions import ConvergenceWarning
    records=p['records'];train=[i for i,r in enumerate(records) if r['split']=='treino']
    targets=[i for i,r in enumerate(records) if r['split'] in ('validacao','teste','externo')]
    configs={'textual':['text'],'multimodal':['text','image'],
        'completo':['text','image','metadata','provenance','references','checks'],
        'disponibilidade':['availability']}
    if cfg['ablations']:
        for channel in configs['completo']:
            configs['sem_'+channel]=[x for x in configs['completo'] if x!=channel]
    run_id=str(uuid4());predictions=[];costs=[];feature_index=[]
    for method,channels in configs.items():
        with ResourceMonitor() as monitor:
            started=time.perf_counter();blocks=[];names=[];encoders={};fail=None
            for channel in channels:
                if channel in ('text','metadata','provenance','references'):
                    texts=[evidence.get(r['id'],{}).get(channel,'') for r in records]
                    vectorizer=TfidfVectorizer(analyzer='char',ngram_range=(2,4),max_features=cfg['max_features'],sublinear_tf=True)
                    try:
                        vectorizer.fit([texts[i] for i in train]);block=vectorizer.transform(texts)
                    except ValueError:
                        fail='Canal sem vocabulário no treino: '+channel;break
                    encoders[channel]=vectorizer;blocks.append(block)
                    names.extend(channel+':'+str(x) for x in vectorizer.get_feature_names_out())
                else:
                    if channel=='availability':
                        values=np.array([[float(bool(evidence.get(r['id'],{}).get(c))) for c in ('text','image','metadata','provenance','references')] for r in records])
                        names.extend('availability:'+c for c in ('text','image','metadata','provenance','references'))
                    elif channel=='image':
                        width=len(next(iter(vectors.values()))) if vectors else 0
                        if not width:fail='Nenhuma imagem disponível.';break
                        values=np.array([vectors.get(r['id'],np.zeros(width)) for r in records])
                        names.extend('image:'+str(i) for i in range(width))
                    else:
                        keys=['c2_area_m2','c2_score_z_area','c2_score_iqr_area','c2_score_lof','c2_score_complexidade']
                        values=[]
                        for r in records:
                            raw=[x.get('value') for x in (r.get('c1Checks') or [dict(value=None)]*4)]
                            raw += [r['properties'].get(k) for k in keys]
                            vals=[float(v) if numeric(v) else 0. for v in raw]
                            values.append(vals+[float(not numeric(v)) for v in raw])
                        values=np.array(values);names.extend('checks:'+str(i) for i in range(values.shape[1]))
                    scaler=StandardScaler();scaler.fit(values[train]);values=scaler.transform(values)
                    blocks.append(sparse.csr_matrix(values));encoders[channel]=scaler
            X=sparse.hstack(blocks,format='csr') if not fail else None
            extraction=time.perf_counter()-started;models={};pending={};thresholds={}
            def missing(i,removed=None):
                e=evidence.get(records[i]['id'],{})
                for channel in channels:
                    if channel in ('checks','availability'):continue
                    present=bool(vectors.get(records[i]['id']) is not None) if channel=='image' else bool(e.get(channel,''))
                    if channel==removed or not present:return 'Modalidade essencial ausente: '+channel
                return None
            for k in range(6):
                d=DIMS[k][0];ix=[];y=[]
                for i in train:
                    dim=dimension(latest(p,records[i]['id'],'final'),k)
                    if dim['value'] is not None and not missing(i) and not evidence_reason(evidence.get(records[i]['id'],{}),d,channels,cfg=cfg):ix.append(i);y.append(math.floor(dim['value']*2+.5))
                reason=fail or ('Treino sem três classes.' if cfg['require_all_classes'] and set(y)!={0,1,2} else 'Treino sem duas classes.' if len(set(y))<2 else None)
                model=None;fit_time=0
                if not reason:
                    model=LogisticRegression(C=cfg['C'],max_iter=cfg['max_iter'],random_state=cfg['seed'],solver='lbfgs')
                    t=time.perf_counter()
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter('always',ConvergenceWarning);model.fit(X[ix],y)
                    fit_time=time.perf_counter()-t
                    if any(issubclass(w.category,ConvergenceWarning) for w in caught):reason='Modelo não convergiu; ajuste em desenvolvimento.';model=None
                if model is not None:models[d]=model
                else:pending[d]=reason
                threshold=None
                if model is not None:
                    validation=[]
                    for j,rj in enumerate(records):
                        if rj['split']!='validacao' or missing(j) or evidence_reason(evidence.get(rj['id'],{}),d,channels,cfg=cfg):continue
                        truth=dimension(latest(p,rj['id'],'final'),k)['value']
                        if truth is None:continue
                        ps=model.predict_proba(X[j])[0]
                        validation.append(dict(truth=math.floor(truth*2+.5),predicted=int(model.classes_[int(np.argmax(ps))]),confidence=float(max(ps))))
                    calibration=select_threshold(validation,cfg)
                    threshold=calibration['threshold'];thresholds[d]=calibration
                    if threshold is None:reason='Sem validação elegível para calibrar abstenção.'
                scenarios=[None]+(['image','metadata','provenance','references','text'] if cfg['missing_scenarios'] and method=='completo' else [])
                t=time.perf_counter()
                for removed in scenarios:
                    for i in targets:
                        r=records[i];why=evidence_reason(evidence.get(r['id'],{}),d,channels,removed,cfg) or reason or missing(i,removed);probs=None;value=None;contributions=[]
                        if not why:
                            ps=model.predict_proba(X[i])[0];probs=[0.,0.,0.]
                            for label,prob in zip(model.classes_,ps):probs[int(label)]=float(prob)
                            value=int(np.argmax(probs))
                            if max(probs)<threshold:value=None;why='LOW_CONFIDENCE:abaixo do limiar calibrado na validação.'
                            if value is not None:
                                rowidx=list(model.classes_).index(value)
                                coeff=model.coef_[rowidx] if len(model.classes_)>2 else model.coef_[0]*(1 if rowidx else -1)
                                contribution=X[i].multiply(coeff).tocoo();order=np.argsort(np.abs(contribution.data))[-8:][::-1]
                                contributions=[dict(feature=names[int(contribution.col[j])],contribution=float(contribution.data[j])) for j in order]
                        predictions.append(dict(id=r['id'],dimension=d,method=method+('_ausencia_'+removed if removed else ''),
                            predicted=value,probs=probs,threshold=threshold,abstention_status=('predicted' if value is not None else 'not_applicable' if str(why).startswith('NA:') else 'low_confidence' if str(why).startswith('LOW_CONFIDENCE:') else 'insufficient_evidence' if str(why).startswith('EI:') or 'Modalidade' in str(why) else 'model_unavailable'),version='geoaudit-supervised-v3.1',run_id=run_id,
                            reason=why or 'Predição supervisionada; contribuições não comprovam causalidade ou verdade.',
                            explanation=contributions,evidence_id=r['id'],encoder=encoder,train_n=len(ix)))
                prediction_time=time.perf_counter()-t
                costs.append(dict(method=method,dimension=d,train_n=len(ix),fit_seconds=fit_time,
                    inference_seconds=prediction_time,inference_records=len(targets)*len(scenarios),
                    seconds_per_prediction=prediction_time/(len(targets)*len(scenarios)) if targets else None,
                    status='trained' if model is not None else 'abstained',reason=reason))
            target=folder/'modelos'/(method+'.joblib');target.parent.mkdir(parents=True,exist_ok=True)
            joblib.dump(dict(encoders=encoders,models=models,channels=channels,features=names,config=cfg,pending=pending,thresholds=thresholds),target)
        costs.append(dict(method=method,dimension='ALL',feature_extraction_seconds=extraction,
            artifact_bytes=target.stat().st_size,**monitor.result))
        feature_index.append(dict(method=method,channels=channels,pending=pending,thresholds=thresholds,
            model=str(target.relative_to(folder)),sha256=digest(target)))
    for i in targets:
        r=records[i]
        for k in range(6):
            value,reason=deterministic_prediction(evidence[r['id']],k)
            predictions.append(dict(id=r['id'],dimension=DIMS[k][0],method='deterministica',predicted=value,
                probs=None,version='fixed-observations-v1',run_id=run_id,reason=reason,evidence_id=r['id']))
    return predictions,costs,feature_index


def clustered_intervals(units,iterations=500,seed=42):
    """Reamostra TODOS os elegíveis, inclusive abstidos; grupos equiprováveis."""
    import numpy as np
    groups={}
    for unit in units:groups.setdefault(unit['group'],[]).append(unit)
    if len(groups)<2 or any(not k for k in groups):return dict(status='insufficient_groups',ci95=None)
    classes=sorted(set(x['truth'] for x in units))
    rng=np.random.default_rng(seed);keys=sorted(groups);samples={k:[] for k in ('macro_f1','mae','kappa','brier','ece','coverage','abstention')}
    for _ in range(iterations):
        draw=[x for i in rng.integers(0,len(keys),size=len(keys)) for x in groups[keys[i]]]
        known=[x for x in draw if x['predicted'] is not None];m=metrics(known,classes)
        m['coverage']=len(known)/len(draw);m['abstention']=1-m['coverage']
        for key in samples:
            if m.get(key) is not None:samples[key].append(m[key])
    return dict(status='computed',groups=len(groups),iterations=iterations,
        ci95={k:list(map(float,np.quantile(v,[.025,.975]))) if v else None for k,v in samples.items()},
        valid_replicates={k:len(v) for k,v in samples.items()})


def experiment_evaluation(p,cfg):
    rows=[];methods=list(dict.fromkeys(x['method'] for x in p['predictions']))
    pool={(x['method'],x['id'],x['dimension']):x for x in validate_predictions(p['predictions'],p)}
    for split in ('validacao','teste','externo'):
        for method in methods:
            for k in range(6):
                units=[]
                for r in p['records']:
                    if r['split']!=split:continue
                    d=dimension(latest(p,r['id'],'final'),k)
                    if d['value'] is None:continue
                    pred=pool.get((method,r['id'],DIMS[k][0]),{})
                    value=pred.get('predicted');probs=pred.get('probs')
                    if probs is not None and max(probs)<pred.get('threshold',p['config']['confidence']):value=None
                    units.append(dict(id=r['id'],group=r['group'],truth=math.floor(d['value']*2+.5),predicted=value,probs=probs))
                if not units:continue
                known=[x for x in units if x['predicted'] is not None]
                rows.append(dict(split=split,method=method,dimension=DIMS[k][0],eligible=len(units),
                    coverage=len(known)/len(units),abstention=1-len(known)/len(units),**metrics(known,classes=sorted(set(x["truth"] for x in units))),
                    bootstrap=clustered_intervals(units,cfg['bootstrap'],cfg['seed'])))
    common_rows=[]
    compare=cfg['comparison_methods']
    for split in ('validacao','teste','externo'):
        for k in range(6):
            eligible=[];shared=[]
            for r in p['records']:
                if r['split']!=split:continue
                truth=dimension(latest(p,r['id'],'final'),k)['value']
                if truth is None:continue
                eligible.append(r)
                preds=[pool.get((method,r['id'],DIMS[k][0]),{}) for method in compare]
                if all(x.get('predicted') is not None and (x.get('probs') is None or max(x['probs'])>=x.get('threshold',p['config']['confidence'])) for x in preds):shared.append((r,truth,preds))
            if not eligible:continue
            classes=sorted(set(math.floor(dimension(latest(p,r['id'],'final'),k)['value']*2+.5) for r in eligible))
            for j,method in enumerate(compare):
                units=[dict(id=r['id'],group=r['group'],truth=math.floor(truth*2+.5),predicted=preds[j]['predicted'],probs=preds[j].get('probs')) for r,truth,preds in shared]
                common_rows.append(dict(split=split,method=method,dimension=DIMS[k][0],scope='common',comparison_methods=compare,
                    eligible=len(eligible),coverage=len(units)/len(eligible),abstention=1-len(units)/len(eligible),**metrics(units,classes),bootstrap=clustered_intervals(units,cfg['bootstrap'],cfg['seed'])))
    for row in rows:row['scope']='total'
    for row in rows+common_rows:row['endpoint']='primary' if row['dimension']=='D4' else 'secondary' if row['dimension']=='D6' else 'exploratory'
    return rows+common_rows


def paired_comparisons(p,cfg):
    """IC por bloco pareado; permutação de métodos por bloco e Holm por partição/dimensão."""
    import numpy as np
    from itertools import combinations
    pool={(x['method'],x['id'],x['dimension']):x for x in validate_predictions(p['predictions'],p)}
    output=[]
    for split in ('validacao','teste','externo'):
        for k in range(6):
            family=[]
            for method_a,method_b in combinations(cfg['comparison_methods'],2):
                blocks={};eligible=0;classes=set()
                for r in p['records']:
                    if r['split']!=split:continue
                    truth=dimension(latest(p,r['id'],'final'),k)['value']
                    if truth is None:continue
                    truth=math.floor(truth*2+.5);classes.add(truth);eligible+=1
                    a=pool.get((method_a,r['id'],DIMS[k][0]),{});b=pool.get((method_b,r['id'],DIMS[k][0]),{})
                    if a.get('predicted') is None or b.get('predicted') is None:continue
                    if any(x.get('probs') is not None and max(x['probs'])<x.get('threshold',p['config']['confidence']) for x in (a,b)):continue
                    if not r.get('group'):continue
                    blocks.setdefault(r['group'],[]).append((dict(truth=truth,predicted=a['predicted']),dict(truth=truth,predicted=b['predicted'])))
                pairs=[x for g in sorted(blocks) for x in blocks[g]]
                row=dict(split=split,dimension=DIMS[k][0],method_a=method_a,method_b=method_b,n=len(pairs),eligible=eligible,
                    coverage=len(pairs)/eligible if eligible else None,groups=len(blocks),difference=None,ci95=None,p_value=None,p_holm=None,
                    status='insufficient_groups',metric='macro_f1',family='all method pairs within split and dimension')
                def delta(values):return metrics([a for a,b in values],classes)['macro_f1']-metrics([b for a,b in values],classes)['macro_f1']
                if pairs:row['difference']=delta(pairs)
                if len(blocks)>=2:
                    rng=np.random.default_rng(cfg['seed']);keys=sorted(blocks);samples=[];extreme=0
                    for _ in range(cfg['bootstrap']):
                        draw=[x for j in rng.integers(len(keys),size=len(keys)) for x in blocks[keys[j]]];samples.append(delta(draw))
                        perm=[]
                        for key in keys:
                            swap=bool(rng.integers(2));perm.extend((b,a) if swap else (a,b) for a,b in blocks[key])
                        extreme+=abs(delta(perm))>=abs(row['difference'])-1e-12
                    row.update(status='computed',ci95=list(map(float,np.quantile(samples,[.025,.975]))),p_value=(extreme+1)/(cfg['bootstrap']+1))
                family.append(row)
            valid=sorted([r for r in family if r['p_value'] is not None],key=lambda r:r['p_value']);previous=0.
            for i,row in enumerate(valid):
                previous=max(previous,min(1.,(len(valid)-i)*row['p_value']));row['p_holm']=previous
            output.extend(family)
    return output


def predicted_indicators(p):
    pool={}
    for r in validate_predictions(p['predictions'],p):pool.setdefault((r['method'],r['id']),{})[r['dimension']]=r
    result=[]
    for (method,id),dimensions in pool.items():
        values=[]
        for k in range(6):
            d=dimensions.get(DIMS[k][0],{});value=d.get('predicted');probs=d.get('probs')
            if probs is not None and max(probs)<d.get('threshold',p['config']['confidence']):value=None
            values.append(None if value is None else value/2)
        for omit in [None,0,1,2,3,4,5]:
            applicable=[i for i in range(5) if i!=omit];known=[i for i in applicable if values[i] is not None]
            coverage=len(known)/len(applicable);weights=p['config']['weights'];den=sum(weights[i] for i in known)
            shs=sum(weights[i]*values[i] for i in known)/den if den and coverage>=p['config']['minCoverage'] else None
            result.append(dict(id=id,method=method,omitted_dimension=None if omit is None else DIMS[omit][0],
                shs=shs,iii=values[5] if omit!=5 else None,rmi=values[5] if omit!=5 else None,coverage=coverage,
                interpretation='Indicadores previstos; retirada de dimensão é sensibilidade da agregação, não retreinamento.'))
    return result


def run_experiments(p,path,encoder,clip_dir,raw,folder):
    cfg=experiment_config(raw);evidence,files,kind=evidence_package(path,p)
    if kind not in ('OSM','CAR','synthetic_software_test'):raise ValueError('dataset_kind deve ser OSM ou CAR (execuções separadas), ou synthetic_software_test.')
    check_experiment(p,evidence,cfg)
    with ResourceMonitor() as monitor:
        vectors,manifest=encode_images(evidence,encoder,clip_dir)
    predictions,costs,index=fit_predict_models(p,evidence,vectors,encoder,cfg,folder)
    p['predictions']=predictions;p['evidence']=evidence
    save_json(folder/'previsoes.json',predictions);save_csv(folder/'previsoes.csv',predictions)
    save_json(folder/'experimentos.json',dict(schema='geoaudit-experiment-v3',dataset_kind=kind,config=cfg,
        encoder=manifest,encoder_resources=monitor.result,models=index,
        endpoints={'primary':'D4','secondary':['D6'],'exploratory':['D1','D2','D3','D5']},
        indicator={'name':'Índice de Indícios de Inconsistência','field':'iii','legacy_alias':'rmi','intent_inference':False},
        independent_evidence='Independência/alinhamento são declarações auditáveis; revisão humana continua necessária.',
        calibration='Brier/ECE avaliam probabilidades; este motor não faz ajuste posterior de calibração.',
        unit='Classificação ordinal D1–D6: média dos três critérios, arredondada half-up; score previsto = classe/2.',
        performance_scope='Somente dados desta execução; não presume superioridade nem equivalência ao artigo antigo.'))
    save_csv(folder/'custos.csv',costs)
    evaluation=experiment_evaluation(p,cfg)
    save_json(folder/'avaliacao_experimentos.json',evaluation);save_csv(folder/'avaliacao_experimentos.csv',evaluation)
    save_csv(folder/'indicadores_previstos.csv',predicted_indicators(p))
    save_csv(folder/'comparacoes_pareadas.csv',paired_comparisons(p,cfg))
    save_csv(folder/'referencia_concordancia_humana.csv',agreement_dimensions(p))
    import shutil
    for e in evidence.values():
        if e.get('image'):
            original=Path(e['image']['path']);target=folder/'evidencias_imagens'/(e['image']['sha256']+original.suffix)
            target.parent.mkdir(exist_ok=True)
            if not target.exists():shutil.copy2(original,target)
            e['image']['path']=str(target.relative_to(folder))
    save_json(folder/'evidencias_resolvidas.json',dict(schema='geoaudit-evidence-v1',dataset_kind=kind,records=list(evidence.values())))
    return []


def prepare_templates(p,folder):
    examples=[];annotations=[];parts=[]
    for r in p['records']:
        examples.append(dict(id=r['id'],city='',region='',period='',source='',derived_from_ground_truth=False,
            text='',metadata='',provenance='',references='',image=None,
            observations={d[0]:[dict(value='EI',note='',evidence='') for _ in range(3)] for d in DIMS}))
        annotations.extend(annotation_template(r['id'],role,'PREENCHER') for role in ('A','B'))
        parts.append(dict(id=r['id'],group='',split='piloto'))
    annotations.extend(annotation_template('@source',role,'PREENCHER') for role in ('A','B'))
    save_json(folder/'evidencias_modelo.json',dict(schema='geoaudit-evidence-v1',dataset_kind='OSM',records=examples))
    save_json(folder/'anotacoes_modelo.json',dict(project_id=p['id'],annotations=annotations))
    save_csv(folder/'particoes_modelo.csv',parts)
    save_json(folder/'config_experimento_modelo.json',dict(experiment=experiment_config(),camada3=p['config'],research=p['research']))
    save_json(folder/'imagem_modelo.json',dict(path='imagens/recorte.png',sha256='PREENCHER',source='PREENCHER',
        date='AAAA-MM-DD',license='PREENCHER',independent=False,alignment_verified=False,alignment_note='PREENCHER',
        footprint_pixels=[],context_verified=False,bounds=None,crs=None))


def demo_experiment(folder):
    """Fixture sintética identificada; testa execução, não validade empírica."""
    import numpy as np
    from PIL import Image
    folder=prepare_output(folder);p=new_project();p['config']['confidence']=.4;p['config']['bootstrap']=10
    records=[];evidence=[];rng=np.random.default_rng(10)
    for split,n in [('treino',12),('validacao',3),('teste',6),('externo',3)]:
        for i in range(n):
            label=i%3;id=split+str(i);group=split+str(i//3)
            records.append(dict(id=id,properties={},geometry=None,split=split,group=group,c1Checks=None))
            a=annotation_template(id,'A','sintetico_A');b=annotation_template(id,'B','sintetico_B');f=annotation_template(id,'final','sintetico_final')
            for ann in (a,b,f):ann['criteria']=[dict(value=str(label),note='Fixture artificial.',evidence='sintetico:'+id) for _ in range(18)]
            f.update(parents=[a['id'],b['id']],reason='Referência artificial de teste.');p['annotations'].extend([a,b,f])
            image=folder/'imagens'/(id+'.png');image.parent.mkdir(exist_ok=True)
            arr=rng.integers(0,20,(32,32,3),dtype=np.uint8);arr[:,:,label]+=210;Image.fromarray(arr).save(image)
            text=['ausente problema conflito','parcial limitado ambiguo','completo consistente documentado'][label]
            evidence.append(dict(id=id,city=split,source='sintetica',period='fixture',region=split,
                derived_from_ground_truth=False,text=text,metadata=text,provenance=text,references=text,
                image=dict(path=str(image.resolve()),sha256=digest(image),source='fixture gerada',date='2000-01-01',license='teste sintético',
                    independent=True,alignment_verified=True,context_verified=True,footprint_pixels=[[[[8,8],[23,8],[23,23],[8,23],[8,8]]]],alignment_note='Somente fixture; não referência geográfica real.'),
                observations={d[0]:[dict(value=str(label),note='Fixture.',evidence='fixture') for _ in range(3)] for d in DIMS}))
    p['records']=records;path=folder/'evidencias_demo.json'
    save_json(path,dict(schema='geoaudit-evidence-v1',dataset_kind='synthetic_software_test',records=evidence))
    run_experiments(p,path,'descritores',None,dict(bootstrap=10),folder)
    export_result(p,folder);save_csv(folder/'concordancia_dimensoes.csv',agreement_dimensions(p));save_json(folder/'AVISO.json',dict(status='software_test_only',note='Dados artificiais; nunca usar como resultado do artigo.'))
    finish(folder,[path],dict(autoteste=True),dict(layer=3,dataset_kind='synthetic_software_test'))
    print('Autoteste sintético: '+str(folder.resolve()))



def agreement_dimensions(p):
    """Kappa quadrático por dimensão/unidade; não agrega critérios como réplicas."""
    rows=[]
    for level,units in [('record',[r['id'] for r in p['records']]),('source',['@source'])]:
        for k in range(6):
            pairs=[]
            for unit in units:
                a,b=latest(p,unit,'A'),latest(p,unit,'B')
                if not a or not b or a['evaluator']==b['evaluator']:continue
                x,y=dimension(a,k),dimension(b,k)
                if x['value'] is not None and y['value'] is not None:
                    pairs.append((math.floor(x['value']*2+.5),math.floor(y['value']*2+.5)))
            rows.append(dict(level=level,dimension=DIMS[k][0],paired_units=len(pairs),
                eligible_units=len(units),coverage=len(pairs)/len(units) if units else None,
                weighted_kappa=kappa(pairs),mae=mean([abs(x-y) for x,y in pairs]),
                protocol='Dois avaliadores; categorias dimensionais 0/1/2; pesos quadráticos.'))
    return rows


def sampling_plan(p,evidence,groups_per_stratum,seed=42):
    """Seleção reproduzível de grupos inteiros por fonte/cidade/período."""
    import random
    if groups_per_stratum<1:raise ValueError('Número de grupos por estrato deve ser positivo.')
    strata={}
    for r in p['records']:
        e=evidence.get(r['id'],{});keys=[e.get(k) for k in ('source','city','period')]
        if not all(keys) or not r.get('group'):raise ValueError('Amostragem requer source/city/period e group.')
        strata.setdefault(tuple(keys),{}).setdefault(r['group'],[]).append(r['id'])
    rng=random.Random(seed);selected=[]
    for key,groups in sorted(strata.items()):
        choices=rng.sample(sorted(groups),min(groups_per_stratum,len(groups)))
        for group in choices:
            for id in groups[group]:selected.append(dict(id=id,group=group,source=key[0],city=key[1],period=key[2],
                probability_group=min(groups_per_stratum,len(groups))/len(groups),
                note='Seleção de grupos, sem inferência populacional automática; não altera as partições.'))
    return selected


def main():
    p=argparse.ArgumentParser(description='Camada 3: pasta da C2 ou projeto JSON existente.')
    p.add_argument('--manual',action='version',version=__doc__,help='Mostra instruções completas')
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument('--autoteste',action='store_true',help='Experimento artificial de software; não usar no artigo')
    source.add_argument('--entrada',help='Pasta de saída da camada 2')
    source.add_argument('--projeto',help='projeto.json para continuar avaliações')
    p.add_argument('--experimentos',action='store_true');p.add_argument('--evidencias')
    p.add_argument('--encoder',choices=['clip','descritores'],default='clip');p.add_argument('--clip-dir')
    p.add_argument('--amostra-grupos',type=int)
    p.add_argument('--avaliar',action='store_true',help='Avalia previsões existentes contra anotações finais na partição teste; não treina modelos.')
    p.add_argument('--preparar',action='store_true',help='Exporta modelos de evidências/anotações/partições para todos os IDs')
    p.add_argument('--anotacoes');p.add_argument('--particoes');p.add_argument('--previsoes')
    p.add_argument('--config');p.add_argument('--saida',default='resultados/c3')
    a=p.parse_args()
    if sum([a.preparar,a.avaliar,a.experimentos])>1:p.error('Escolha preparar, avaliar ou experimentos.')
    if a.autoteste:
        demo_experiment(a.saida);return
    cfg={}
    if a.entrada:
        c2,inputs=read_previous(a.entrada,2)
        project=new_project();project['limits']=c2['limits']
        project['records']=normalize_records(c2['output']['features'],'c2_id',project['limits'])
        project['dataset']=c2.get('dataset',{})
        project['c2Manifest']=dict(schema='camada2-python-v2',parameters=c2['result']['params'],methods=c2['result']['meta'])
        if c2.get('c1Evidence'):
            project['c1']=c2['c1Evidence'];link_c1(project)
    else:
        project=load_json(a.projeto);inputs=[a.projeto]
    if a.config:
        cfg=read_config(a.config,3)
        project['config'].update(cfg.get('camada3',{}))
        project['research']=cfg.get('research',project.get('research',{}))
        project['limits']=resolved_limits(cfg.get('limits',project.get('limits')))
    if a.anotacoes:
        obj=load_json(a.anotacoes)
        if isinstance(obj,dict) and obj.get('project_id') not in (None,project['id']):
            raise ValueError('Anotações pertencem a outro projeto.')
        anns=obj if isinstance(obj,list) else obj['annotations']
        seen={ann['id']:ann for ann in project['annotations']}
        for ann in anns:
            if ann['id'] in seen and ann!=seen[ann['id']]:
                raise ValueError('ID de anotação reutilizado com conteúdo diferente; gere nova versão.')
            if ann['id'] not in seen:
                project['annotations'].append(ann);seen[ann['id']]=ann
    if a.particoes:
        import csv
        records={r['id']:r for r in project['records']};seen=set()
        with open(a.particoes,encoding='utf-8-sig',newline='') as f:
            for row in csv.DictReader(f):
                id=row['id']
                if id not in records or id in seen or row['split'] not in ('piloto','treino','validacao','teste','externo'):
                    raise ValueError('Partição inválida, ID repetido ou desconhecido.')
                seen.add(id);records[id].update(group=row['group'],split=row['split'])
    if a.previsoes:
        import csv
        with open(a.previsoes,encoding='utf-8-sig',newline='') as f:
            project['predictions']=list(csv.DictReader(f))

    if a.experimentos and (not a.evidencias or a.previsoes):
        raise ValueError('--experimentos exige --evidencias e não aceita --previsoes simultaneamente.')
    folder=prepare_output(a.saida)
    experiment_inputs=[]
    if a.experimentos:
        experiment_inputs=run_experiments(project,a.evidencias,a.encoder,a.clip_dir,cfg.get('experiment'),folder)
    report=report_project(project)
    if a.avaliar and not any(row.get('n',0)>0 for row in report['evaluation']):
        raise ValueError('Avaliar exige previsões e anotações finais pareadas na partição teste; nenhuma avaliação válida disponível.')
    export_result(project,folder,report)
    save_csv(folder/'concordancia_dimensoes.csv',agreement_dimensions(project))
    if a.amostra_grupos:
        if not a.evidencias:raise ValueError('Amostragem exige --evidencias.')
        ev,_,_=evidence_package(a.evidencias,project)
        save_csv(folder/'amostra_planejada.csv',sampling_plan(project,ev,a.amostra_grupos,project['config']['seed']))
    if a.preparar:prepare_templates(project,folder)
    # Um modelo inicial, explicitamente incompleto, sem criar notas artificiais.
    unit=project['records'][0]['id'] if project['records'] else '@source'
    save_json(folder/('anotacoes_primeiro_id.json' if a.preparar else 'anotacoes_modelo.json'),dict(project_id=project['id'],
        escopo='Modelo apenas para a primeira unidade; não é amostra científica.',
        annotations=[annotation_template(unit,role,'PREENCHER') for role in ('A','B')]))
    finish(folder,inputs+[a.config,a.anotacoes,a.particoes,a.previsoes,a.evidencias]+experiment_inputs,vars(a),dict(layer=3))
    print('SHS/III exigem anotações com evidências. Consulte pendencias_validacao.json.')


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

