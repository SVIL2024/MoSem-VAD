"""Record sample counts directly from the motion-cache headers for checking fit weights."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def inspect(route):
    out={}
    for name in ('ucf','xd','sh'):
        path = route/'splits'/('admitted_train_'+name+'.json')
        data = path.read_bytes()
        rows = json.loads(data)['rows']
        root = route/'dual_stream/videomaev2_features'/(name+'_train'+('_reencoded' if name=='sh' else ''))
        counts=[]
        for row in rows:
            k=row['id']
            # This reproduces the archive's cache-file naming convention.
            if name=='xd':
                prefix=hashlib.sha1(k.encode('utf8')).hexdigest()[:12]
                k=prefix+'__'+''.join(c if c.isalnum() or c in "._-" else "_" for c in k)[:80]
            x=np.load(root/(k+'.npy'),mmap_mode='r',allow_pickle=False)
            assert x.ndim==2 and x.shape[1]==768 and len(x)>0
            counts.append(len(x))
            if name!='xd':
                assert len(row['indices'])==len(x)
        y=[int(row['label']) for row in rows]
        negative=sum(n for n,label in zip(counts,y) if label==0)
        out[name]=dict(manifest=hashlib.sha256(data).hexdigest(),lengths=counts,labels=y,
                       ids_hash=hashlib.sha256(json.dumps([r['id'] for r in rows]).encode()).hexdigest())
        print(name,len(counts),sum(counts),negative,min(counts),max(counts),flush=True)
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('route',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    data=inspect(args.route)
    with args.output.open('x') as f:
        json.dump(data,f)
