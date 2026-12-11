"""Choose one free, shared eight-port block for a node's reader servers."""
import fcntl,os,socket,sys
from pathlib import Path


def block_available(base):
    sockets=[]
    try:
        for port in range(base,base+8):
            stream=socket.socket();sockets.append(stream);stream.bind(('127.0.0.1',port))
        return True
    except OSError:return False
    finally:
        for stream in sockets:stream.close()


def choose(job_id,folder=None):
    assert str(job_id).isdigit()
    folder=Path(folder) if folder else Path('/tmp')/('g2_ports_'+str(os.getuid())+'_'+str(job_id))
    folder.mkdir(parents=True,exist_ok=True,mode=0o700)
    with (folder/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        saved=folder/'base'
        if saved.exists():return int(saved.read_text())
        first=int(job_id)%2000
        for offset in range(2000):
            base=10000+((first+offset)%2000)*8
            if block_available(base):
                temporary=folder/'base.tmp';temporary.write_text(str(base));temporary.replace(saved)
                return base
        raise RuntimeError('No free eight-port reader block')


if __name__=='__main__':print(choose(sys.argv[1]))
