import sys,tempfile,unittest,json,zipfile,shutil
from pathlib import Path
APP=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(APP))
import laboratorio as lab
class TestDesktop(unittest.TestCase):
 def setUp(self):self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
 def tearDown(self):self.temp.cleanup()
 def config(self,input=None):
  return dict(input=str(input or APP/'amostras/amostra_sintetica.geojson'),output=str(self.root/'out'),source_name='Qualquer fonte',dataset_stage='unknown',params1={},params2={},c3_mode='preparar')
 def test_pipeline_and_export(self):
  plan=lab.make_plan(self.config(),'all',APP);lab.run_headless(plan)
  self.assertEqual(plan['status'],'completed');self.assertEqual(len(plan['completed']),3)
  exported=lab.export_package(plan['run'],self.root/'pacote.zip')
  self.assertTrue(exported['files']>20)
  with zipfile.ZipFile(exported['path']) as z:
   manifest=json.loads(z.read('EXPORT_MANIFEST.json'));self.assertIn('camada3/projeto.json',manifest['files'])
   self.assertEqual(manifest['status'],'completed')
  moved=self.root/'movido';shutil.copytree(plan['run'],moved)
  lab.export_package(moved,self.root/'movido.zip')
  Path(plan['run'],'camada1/metricas.csv').write_text('alterado')
  with self.assertRaises(ValueError):lab.export_package(plan['run'],self.root/'invalido.zip')
 def test_shapefile_other_source(self):
  import geopandas as gpd
  from shapely.geometry import box
  path=self.root/'parcelas.shp'
  gpd.GeoDataFrame({'codigo':['A','B'],'classe':['urbano','ambiental']},geometry=[box(300000,7400000,300010,7400010),box(300020,7400000,300030,7400010)],crs='EPSG:31983').to_file(path)
  cfg=self.config(path);cfg['id_col']='codigo';cfg['dataset_stage']='raw'
  plan=lab.make_plan(cfg,'all',APP);lab.run_headless(plan)
  self.assertEqual(plan['status'],'completed')
  conv=lab.read_json(Path(plan['run'])/'preparacao/base/conversao.json');self.assertEqual(conv['features'],2)
  ids={f['id'] for f in lab.read_json(Path(plan['run'])/'camada1/base_limpa.geojson')['features']}
  self.assertEqual(ids,{'A','B'})
  self.assertGreaterEqual(len(conv['inputs']),4)
 def test_shapefile_requires_crs(self):
  import geopandas as gpd
  from shapely.geometry import box
  p=self.root/'sem_crs.shp';gpd.GeoDataFrame({'id':[1]},geometry=[box(1,2,3,4)]).to_file(p)
  with self.assertRaisesRegex(ValueError,'sem CRS'):lab.convert_shp(p,self.root/'converted/entrada.geojson')
 def test_gpkg_layer_selection(self):
  import geopandas as gpd
  from shapely.geometry import box
  p=self.root/'duas.gpkg';g=gpd.GeoDataFrame({'id':[1]},geometry=[box(300000,7400000,300010,7400010)],crs='EPSG:31983')
  g.to_file(p,layer='urbana');g.to_file(p,layer='ambiental')
  cfg=self.config(p);cfg['vector_layer']='ambiental';plan=lab.make_plan(cfg,'all',APP);lab.run_headless(plan)
  self.assertEqual(lab.read_json(Path(plan['run'])/'camada1/manifesto.json')['metadata']['input']['layer'],'ambiental')
 def test_independent_c2_preserves_c1(self):
  p=lab.make_plan(self.config(),'c1',APP);lab.run_headless(p)
  cfg=self.config();cfg['c2_input']=p['layers']['c1'];p2=lab.make_plan(cfg,'c2',APP);lab.run_headless(p2)
  self.assertTrue(Path(p2['run'],'entradas/c2_input/entradas').is_dir())
 def test_audit_only_blocks_pipeline(self):
  cfg=self.config();cfg['audit_only']=True
  with self.assertRaises(ValueError):lab.make_plan(cfg,'all',APP)
 def test_failed_run_is_explicit(self):
  cfg=self.config();cfg['source_crs']='EPSG:999999999';cfg['confirm_crs_override']=True;p=lab.make_plan(cfg,'all',APP)
  with self.assertRaises(RuntimeError):lab.run_headless(p)
  self.assertEqual(p['status'],'failed');self.assertEqual(p['completed'],[])
  e=lab.export_package(p['run'],self.root/'parcial.zip');self.assertEqual(e['status'],'failed')
 def test_no_silent_overrides(self):
  cfg=self.config();cfg['params1']={'minArea':10};f=self.root/'param.json';lab.write_json(f,{'camada1':{'minArea':5},'limits':{'features':1000}});cfg['advanced1']=str(f)
  resolved=lab.config_for(cfg,1);self.assertEqual(resolved['camada1']['minArea'],5);self.assertEqual(resolved['limits']['features'],1000)
if __name__=='__main__':unittest.main(verbosity=2)
