from pathlib import Path
import json,os,signal,socket,sys
folder=Path(__file__).resolve().parent
control=json.loads((folder/'CONTROLLER.json').read_text())
assert control['host']==socket.gethostname().split('.')[0],(control,socket.gethostname())
proc=Path('/proc')/str(control['pid'])/'cmdline'
if proc.exists():
 assert b'systems.b339_complete_model_suite.workflow' in proc.read_bytes()
 os.kill(control['pid'],signal.SIGTERM)
print('Stopped verified controller',control['pid'])
