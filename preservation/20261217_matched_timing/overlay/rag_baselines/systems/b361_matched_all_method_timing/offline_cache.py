"""Prime the unchanged G2 tokenizers from validated local files, without network fallback."""
import hashlib,json,os
from pathlib import Path
CACHE=Path(__file__).resolve().parents[2]/'experiments/b333_g2_reader/tiktoken_cache'

def prime():
    from systems.b340_global_content_graph import bootstrap
    import tiktoken
    import tiktoken.load
    path=Path(os.environ.get('TIKTOKEN_CACHE_DIR',str(CACHE)))
    if not path.is_dir():raise FileNotFoundError('Missing offline tiktoken cache: '+str(path))
    os.environ['TIKTOKEN_CACHE_DIR']=str(path)
    def missing(location):
        raise RuntimeError('Uncached tokenizer requested; network fallback is disabled: '+location)
    tiktoken.load.read_file=missing
    for name in ['cl100k_base','o200k_base']:
        encoding=tiktoken.get_encoding(name)
        text='Offline tokenizer verification: table 12, figure 3.'
        assert encoding.decode(encoding.encode(text))==text
    return dict(cache=str(path),network_fallback=False,encodings=['cl100k_base','o200k_base'],
                files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(path.iterdir()) if p.is_file()})

if __name__=='__main__':print(json.dumps(prime()),flush=True)
