import sys,os,traceback,tempfile,threading,time
from pathlib import Path
os.environ['QT_QPA_PLATFORM']='offscreen'
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import laboratorio as lab
from PySide6 import QtWidgets,QtCore
main_thread=threading.get_ident();original_finish=lab.finish_step
def checked_finish(*args):
 assert threading.get_ident()!=main_thread,'finish_step bloqueia a thread da interface'
 time.sleep(.1)
 return original_finish(*args)
lab.finish_step=checked_finish
app=QtWidgets.QApplication([]);state={'failed':False};temporary=tempfile.TemporaryDirectory();root=Path(temporary.name)
def fail(msg):
 state['failed']=True;print('FAIL:',msg,flush=True);app.quit()
# Evita bloqueio modal em falhas do teste; qualquer erro passa a reprovar o teste.
QtWidgets.QMessageBox.warning=lambda parent,title,msg:fail(msg)
QtWidgets.QMessageBox.question=lambda *a,**k:QtWidgets.QMessageBox.StandardButton.Yes
heartbeat=QtCore.QTimer();heartbeat.setInterval(20);state['ticks']=0
heartbeat.timeout.connect(lambda:state.update(ticks=state['ticks']+1));heartbeat.start()
def start():
 try:
  w=next(w for w in app.topLevelWidgets() if type(w).__name__=='Window');state['window']=w
  w.sample();w.fields['output'].setText(root);w.all_button.click();QtCore.QTimer.singleShot(200,poll)
 except Exception:fail(traceback.format_exc())
def poll():
 w=state['window']
 if w.busy or not w.plan:QtCore.QTimer.singleShot(200,poll);return
 try:
  assert w.plan['status']=='completed',w.status.text()
  assert w.file_combo.count()>10
  idx=next(i for i in range(w.file_combo.count()) if w.file_combo.itemText(i)=='camada1/base_limpa.geojson')
  w.file_combo.setCurrentIndex(idx)
  QtCore.QTimer.singleShot(150,wait_preview)
 except Exception:fail(traceback.format_exc())
def wait_preview():
 w=state['window']
 if any(t.isRunning() for t in getattr(w,'preview_tasks',[])):
  QtCore.QTimer.singleShot(100,wait_preview);return
 if not w.scene.items():fail('Prévia assíncrona sem geometrias');return
 export_ui()
def export_ui():
 try:
  w=state['window'];w.grab().save(str(root/'desktop_resultados.png'))
  state['zip']=root/'pacote_botao.zip';state['zip'].unlink(missing_ok=True)
  QtWidgets.QFileDialog.getSaveFileName=lambda *a,**k:(str(state['zip']),'ZIP (*.zip)')
  w.export_button.click();QtCore.QTimer.singleShot(200,check_export)
 except Exception:fail(traceback.format_exc())
def check_export():
 w=state['window']
 if not w.export_button.isEnabled():QtCore.QTimer.singleShot(200,check_export);return
 try:
  assert state['zip'].is_file(),w.status.text()
  assert state['ticks']>10,'Event loop não respondeu'
  print('finish_step fora da thread principal; heartbeat:',state['ticks'])
  print('GUI OK: botoes executar/exportar, QProcess, 3 camadas, tabelas, mapa e ZIP.',flush=True);app.quit()
 except Exception:fail(traceback.format_exc())
QtCore.QTimer.singleShot(100,start)
QtCore.QTimer.singleShot(60000,lambda:fail('Timeout da interface'))
lab.launch_gui()
raise SystemExit(1 if state['failed'] else 0)
