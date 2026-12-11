"""Local OpenAI-compatible generation transport with explicit cost/provenance."""
import base64,io,json,time,urllib.request,hashlib,copy,os,threading,uuid
from pathlib import Path
from PIL import Image
from functools import lru_cache
from systems.b340_global_content_graph.bootstrap import HERE


@lru_cache(maxsize=128)
def image_b64(path):
    im=Image.open(path).convert('RGB')
    if im.width*im.height>1003520:
        scale=(1003520/(im.width*im.height))**.5
        im=im.resize((max(1,int(im.width*scale)),max(1,int(im.height*scale))))
    output=io.BytesIO();im.save(output,format='JPEG',quality=95)
    return base64.b64encode(output.getvalue()).decode()


class Runtime:
    def __init__(self,endpoint,family):
        self.endpoint=endpoint;self.family=family;self.trace=[];self.salt='';self.encoder=None
        self.graph_pool=os.environ.get('G2_GRAPH_SERVER_POOL')=='1'
        self.pool_port_base=int(os.environ.get('G2_SERVER_PORT_BASE','8600'))
        self.pool_lock=threading.Lock();self.pool_index=int(os.environ.get('SLURM_LOCALID','0'))

    def embed(self,texts,query=False):
        if self.encoder is None:
            from systems.b334_bge7.retrieval import Encoder
            self.encoder=Encoder()
        return self.encoder.encode(texts,query=query)

    def call(self,prompt='',images=None,cap=2048,schema=None,messages=None,stage='g2',temperature=0,seed=0):
        endpoint=self.endpoint
        if self.graph_pool and stage.startswith('graph_'):
            with self.pool_lock:
                endpoint=self.endpoint.rsplit(':',1)[0]+':'+str(self.pool_port_base+self.pool_index%4)
                self.pool_index+=1
        if messages is None:
            content=[dict(type='text',text=prompt)]
            content += [dict(type='image_url',image_url=dict(url='data:image/jpeg;base64,'+image)) for image in images or []]
            messages=[dict(role='system',content=''),dict(role='user',content=content)]
        # Preserve image inputs and the beginning/end of long graph instructions
        # while fitting the same local 32k model context used by the baseline runs.
        import tiktoken
        tokenizer=tiktoken.get_encoding('o200k_base');text_truncated=False
        messages=copy.deepcopy(messages)
        for message in messages:
            if isinstance(message['content'],str):
                parts=[dict(type='text',text=message['content'])];is_string=True
            else:parts=message['content'];is_string=False
            for part in parts:
                if part.get('type')!='text':continue
                tokens=tokenizer.encode(part['text'])
                if len(tokens)>8000:
                    part['text']=tokenizer.decode(tokens[:4000]+tokens[-4000:]);text_truncated=True
            if is_string:message['content']=parts[0]['text']
        payload=dict(model='scope-generator',messages=messages,temperature=temperature,seed=seed,max_tokens=cap,
            chat_template_kwargs=dict(enable_thinking=False),cache_salt=self.salt,skip_special_tokens=True)
        if schema is not None:payload['response_format']=schema
        for attempt in range(3):
            tick=time.perf_counter()
            if schema is not None and attempt:
                # Retry malformed/truncated structured outputs with upstream graph
                # evolution temperature. Never use answer labels to choose a retry.
                payload['temperature']=0.7
                payload['seed']=attempt
                payload['cache_salt']=self.salt+':json_retry_'+str(attempt)
            try:
                req=urllib.request.Request(endpoint+'/v1/chat/completions',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
                with urllib.request.urlopen(req,timeout=1800 if self.graph_pool and stage.startswith('graph_') else 600) as response:value=json.load(response)
                choice=value['choices'][0]
                entry=dict(stage=stage,server_endpoint=endpoint,text_truncated=text_truncated,attempt=attempt,temperature=payload['temperature'],seed=payload['seed'],wall_seconds=time.perf_counter()-tick,**value['usage'],finish_reason=choice['finish_reason'],max_tokens=cap,
                    image_count=sum(c.get('type')=='image_url' for m in messages for c in (m['content'] if isinstance(m['content'],list) else [])))
                self.trace.append(entry)
                if stage.startswith('graph_'):
                    folder=HERE/'generation_calls'/os.environ.get('SLURM_JOB_ID','local');folder.mkdir(parents=True,exist_ok=True)
                    path=folder/(uuid.uuid4().hex+'.json');path.write_text(json.dumps(dict(**entry,unix=time.time(),salt=self.salt)))
                body=(choice['message'].get('content') or '').strip()
                if schema is None:return body
                if choice['finish_reason']=='stop':
                    try:return json.loads(body)
                    except json.JSONDecodeError:pass
                folder=HERE/'generation_errors'/self.family;folder.mkdir(parents=True,exist_ok=True)
                key=hashlib.sha256((self.salt+stage+str(time.time_ns())).encode()).hexdigest()
                (folder/(key+'.json')).write_text(json.dumps(dict(stage=stage,salt=self.salt,cap=cap,finish_reason=choice['finish_reason'],partial_response=body,attempt=attempt)))
                if attempt==2:raise RuntimeError('Structured graph response invalid or truncated after three recorded attempts')
            except Exception:
                if attempt==2:raise
                time.sleep(2**attempt)
        raise RuntimeError('No successful model response')
