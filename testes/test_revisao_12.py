"""Regressões de infraestrutura, stdlib; motores sintéticos, sem validade científica."""
import unittest,tempfile,sys,shutil,json,zipfile
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import laboratorio as lab

class Regression(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name);self.app=self.root/'app'
  (self.app/'motores').mkdir(parents=True);shutil.copyfile(lab.__file__,self.app/'laboratorio.py')
  for layer in (1,2,3):
   (self.app/'motores'/f'camada{layer}.py').write_text("import sys,json,hashlib\nfrom pathlib import Path\na=sys.argv;out=Path(a[a.index('--saida')+1]);out.mkdir()\np=out/'resultado.json';p.write_text('{}')\n(out/'manifesto.json').write_text(json.dumps({'metadata':{'layer':"+str(layer)+"},'files':{'resultado.json':hashlib.sha256(p.read_bytes()).hexdigest()}}))")
  source=self.root/'source.geojson';source.write_text('{}')
  self.s=dict(input=str(source),output=str(self.root/'runs'),c3_mode='preparar')
 def tearDown(self):self.tmp.cleanup()
 def plan(self,mode='all'):return lab.make_plan(self.s,mode,self.app)
 def test_unused_fields(self):
  self.s.update(c2_input='/missing',c3_input='/missing',clip_dir='/missing');p=self.plan();lab.run_headless(p)
  self.assertNotIn('c2_input',p['settings'])
 def test_locked_files_never_read(self):
  p=self.plan();lab.run_headless(p);original=lab.sha256
  def checked(path):
   if Path(path).name in ('.exec.lock','.worker.lock'):raise PermissionError('Windows lock simulation')
   return original(path)
  with patch.object(lab,'sha256',checked):r=lab.export_package(p['run'],self.root/'r.zip')
  with zipfile.ZipFile(r['path']) as z:self.assertFalse(any(lab.ignored_path(n) for n in z.namelist()))
 def test_cache_and_os_metadata(self):
  p=self.plan();lab.run_headless(p);root=Path(p['run']);(root/'codigo/__pycache__').mkdir();(root/'codigo/__pycache__/x.pyc').write_bytes(b'cache')
  for name in ('.DS_Store','Thumbs.db'):(root/'camada1'/name).write_text('OS')
  with self.assertRaisesRegex(ValueError,'Bytecode'):lab.verify_frozen(p)
  shutil.rmtree(root/'codigo/__pycache__')
  lab.verify_frozen(p);lab.export_package(root,self.root/'r.zip')
  (root/'camada1/extra.txt').write_text('x')
  with self.assertRaises(ValueError):lab.export_package(root,self.root/'bad.zip')
 def test_image_paths(self):
  for value in ('/secret.png','../secret.png','C:\\secret.png','C:secret.png','..\\secret.png','x.txt','\\\\host\\share\\x.png'):
   with self.subTest(value=value),self.assertRaises(ValueError):lab.safe_image_path(self.root,value)
  (self.root/'ok.png').write_bytes(b'x');self.assertEqual(lab.safe_image_path(self.root,'ok.png'),self.root/'ok.png')
  outside=self.root.parent/(self.root.name+'outside.png');outside.write_bytes(b'x')
  try:
   (self.root/'link.png').symlink_to(outside)
   with self.assertRaises(ValueError):lab.safe_image_path(self.root,'link.png')
  finally:outside.unlink()
 def test_read_only_load(self):
  p=self.plan();before=lab.inventory(p['run'])
  with patch.object(lab.RunLock,'acquire',side_effect=AssertionError('no lock')):self.assertEqual(lab.load_run(p['run'])['status'],'prepared')
  self.assertEqual(before,lab.inventory(p['run']))
 def test_replay_comparison(self):
  p=self.plan();lab.run_headless(p);q=lab.replay(p['run'],self.root/'again',comparar=True)
  self.assertEqual(q['comparison']['status'],'idêntico')
  (Path(q['run'])/'camada1/resultado.json').write_text('changed')
  self.assertEqual(lab.compare_runs(p['run'],q['run'])['layers']['c1']['differences'][0]['file'],'resultado.json')
 def test_anonymous_export_and_replay(self):
  p=self.plan();lab.run_headless(p);r=lab.export_package(p['run'],self.root/'anon.zip',True)
  moved=self.root/'moved'
  with zipfile.ZipFile(r['path']) as z:
   session=z.read('sessao.json').decode();self.assertNotIn(str(self.root),session);z.extractall(moved)
  q=lab.replay(moved,self.root/'again',comparar=True);self.assertEqual(q['status'],'completed')
 def test_clip_reference(self):
  weights=self.root/'weights';weights.mkdir();(weights/'model.safetensors').write_bytes(b'weights')
  run=self.root/'freeze';run.mkdir()
  settings,origins,_=lab.freeze_settings(dict(clip_dir=str(weights),clip_reference=True),run)
  self.assertEqual(origins[0]['kind'],'external');self.assertFalse((run/'entradas/clip_dir').exists())
  p=dict(run=str(run),frozen={'codigo':{}},origins=origins);lab.verify_frozen(p)
  (weights/'model.safetensors').write_bytes(b'changed')
  with self.assertRaises(ValueError):lab.verify_frozen(p)

if __name__=='__main__':unittest.main(verbosity=2)
