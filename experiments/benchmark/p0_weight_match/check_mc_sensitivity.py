"""Post hoc Monte Carlo sensitivity only. Does not replace the locked 3,000 draws."""
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
import analyze_weight_match as m

# One sorted pass per replicate. Zero-weight groups create no fictitious positives.
SOURCE = r"""
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif
typedef struct { int32_t group, positive, total, end; } Clip;
int main(void) {
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    int32_t d[3];
    if (fread(d,4,3,stdin)!=3) return 1;
    const int n=d[0], g=d[1], draws=d[2];
    Clip *x=malloc(n*sizeof(*x));
    uint8_t *w=malloc(g);
    if (!x || !w || fread(x,sizeof(*x),n,stdin)!=(size_t)n) return 2;
    for (int j=0; j<draws; ++j) {
        if (fread(w,1,g,stdin)!=(size_t)g) return 3;
        int tp=0, seen=0, last=0;
        double acc=0;
        for (int i=0; i<n; ++i) {
            int count=w[x[i].group];
            tp+=count*x[i].positive;
            seen+=count*x[i].total;
            if (x[i].end && tp>last) {
                acc+=(double)(tp-last)*tp/seen;
                last=tp;
            }
        }
        if (!tp) return 4;
        double ap=100*acc/tp;
        if (fwrite(&ap,sizeof(ap),1,stdout)!=1) return 5;
    }
    free(x);
    free(w);
    return 0;
}
"""


def check(exe,tag):
    training={r['group'] for r in m.train_rows('xd')}
    tasks,labels=[],[]
    for bb in m.BBS:
        z,g=m.panel('xd',bb,True)
        use=np.array([k not in training for k in g]) if tag=='xd267' else np.ones(len(g),bool)
        groups,gi=np.unique(g[use],return_inverse=True)
        n=len(groups)
        cols=np.repeat(gi,z['clip_counts'][use])
        if bb==m.BBS[0]:
            expected=cols
        assert np.array_equal(cols,expected)
        select=np.repeat(use,z['clip_counts'])
        p,neg=z['positive_frames'][select],z['negative_frames'][select]
        for k in 'DMR':
            s=z[k][select]
            o=np.argsort(-s)
            ends=np.r_[np.diff(s[o])!=0,True]
            tasks.append(np.column_stack([cols[o],p[o],(p+neg)[o],ends]).astype(np.int32))
        labels.extend((tag,bb,k,'AP') for k in ('D-R','R-M','D-M'))
    assert n=={'xd267':263,'xd':447}[tag]
    generator=np.random.default_rng(20261222)
    weights=np.empty((50001,n),dtype=np.uint8)
    weights[0,:]=1
    for start in range(1,len(weights),1000):
        batch=generator.multinomial(n,np.ones(n)/n,size=1000)
        assert batch.max()<256
        weights[start:start+1000]=batch
    blob=weights.tobytes()
    def evaluate(arr):
        header=np.array([len(arr),n,len(weights)],dtype=np.int32).tobytes()
        output=subprocess.run([str(exe)],input=header+arr.tobytes()+blob,stdout=subprocess.PIPE,check=True)
        return np.frombuffer(output.stdout,dtype=np.float64)
    with ThreadPoolExecutor(max_workers=5) as pool:
        scores=list(pool.map(evaluate,tasks))
    data=[]
    for j in range(0,len(scores),3):
        d,q,r=scores[j:j+3]
        data.extend([d-r,r-q,d-q])
    x=np.column_stack(data)
    with (m.OUT/('P0_1_'+tag+'_ci.csv')).open(encoding='utf8') as f:
        old=list(csv.DictReader(f))
    new=list(m.interval_rows(labels,x[0],x[1:3001],'validation'))
    err=max(abs(float(v[k])-float(u[k])) for v,u in zip(old,new)
            for k in ['estimate_pp','se_pp','low95_pp','high95_pp'])
    assert err<1e-7,err
    print(tag,'first 3000 maximum error',err,flush=True)
    return list(m.interval_rows(labels,x[0],x[1:],'posthoc_mc_'+tag))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError("Enable assertions")
    with tempfile.TemporaryDirectory(prefix='mosem_mc_') as folder:
        src,exe=Path(folder)/'ap.c',Path(folder)/'ap.exe'
        src.write_text(SOURCE,encoding='ascii')
        subprocess.run(['gcc','-O3','-std=c11',str(src),'-o',str(exe)],check=True)
        for tag in ('xd267','xd'):
            rows=check(exe,tag)
            m.dump(m.OUT/('P0_1_'+tag+'_MC50000.csv'),rows)
            for r in rows:
                print(tag,r['backbone'],r['contrast'],round(r['low95_pp'],6),round(r['high95_pp'],6),flush=True)
