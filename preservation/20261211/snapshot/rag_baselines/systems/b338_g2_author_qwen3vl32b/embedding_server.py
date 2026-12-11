"""OpenAI-compatible local BGE service for unchanged upstream embedding calls."""
import argparse,json,threading,time
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path

def main():
 p=argparse.ArgumentParser();p.add_argument('--port',type=int,required=True);a=p.parse_args()
 from systems.b334_bge7.retrieval import Encoder
 encoder=Encoder();lock=threading.Lock()
 class Handler(BaseHTTPRequestHandler):
  def log_message(self,*args):pass
  def do_GET(self):self.send_response(200);self.end_headers();self.wfile.write(b'OK')
  def do_POST(self):
   try:
    request=json.loads(self.rfile.read(int(self.headers['Content-Length'])));texts=request['input'];texts=[texts] if isinstance(texts,str) else texts
    with lock:vectors=encoder.encode(texts,query=False);tokens=sum(len(encoder.tokenizer.encode(t,truncation=True,max_length=512)) for t in texts)
    result=dict(object='list',data=[dict(object='embedding',index=i,embedding=v.tolist()) for i,v in enumerate(vectors)],model='BAAI/bge-base-en-v1.5',usage=dict(prompt_tokens=tokens,total_tokens=tokens));body=json.dumps(result).encode();self.send_response(200);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
   except Exception as e:
    body=json.dumps(dict(error=str(e))).encode();self.send_response(500);self.end_headers();self.wfile.write(body)
 print('Local BGE embeddings ready',flush=True);ThreadingHTTPServer(('127.0.0.1',a.port),Handler).serve_forever()
if __name__=='__main__':main()
