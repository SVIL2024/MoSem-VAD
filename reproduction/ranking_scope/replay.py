"""Descriptive decomposition of XD-800 frame AUC and recall from fixed predictions.
Run python replay.py [path to p1_controls] [output directory]. No refitting.
"""
from pathlib import Path
import csv
import hashlib
import sys
import numpy as np

here = Path(__file__).resolve().parent
base = Path(sys.argv[1]) if len(sys.argv) > 1 else here.parent / 'p1_controls'
out = Path(sys.argv[2]) if len(sys.argv) > 2 else here / 'recomputed'
out.mkdir(parents=True, exist_ok=True)
xd = base / 'inputs/xd.npz'
reference = base / 'expected/points.csv'
for f, h in [(xd, '7cef91d3c2a6269a5c99bbb55537ccfc614679ed88d7406451d6a9b26020f4cc'),
             (reference,'03c0e99b51f87268625af703b2d325f089030f76f2f9deb1df0f07e96b7c051e')]:
    if hashlib.sha256(f.read_bytes()).hexdigest() != h:
        raise ValueError(f'P1 input differs from the release reference: {f}')
with reference.open(encoding='utf8') as fp:
    points = {(r['backbone'],r['model']): r for r in csv.DictReader(fp) if r['scope']=='XD'}
with np.load(xd,allow_pickle=False) as f:
    z = dict(f)
p, n = [z[k].astype(np.int64) for k in ['positive_frames','negative_frames']]
edges = np.r_[0, np.cumsum(z['clip_counts'])]
P,N = [np.add.reduceat(v,edges[:-1]) for v in (p,n)]
total = int(p.sum()*n.sum())
same = int(P@N)
cross = total-same
assert len(P)==800 and (P*N>0).sum()==500
print('same / cross / total',same,cross,total,'cross share %',100*cross/total)

def stats(score):
    # Correctly ordered pairs, doubled so that ties contribute one.
    index = np.argsort(-score)
    starts = np.r_[0,np.flatnonzero(np.diff(score[index]))+1]
    pos,neg = [np.add.reduceat(v[index],starts) for v in (p,n)]
    cum_p,cum_n = pos.cumsum(),neg.cumsum()
    twice = int(neg @ (2*cum_p-pos))
    r1 = 100*np.interp(.01, np.r_[0,cum_n]/n.sum(),np.r_[0,cum_p]/p.sum())
    ap = 100*pos.dot(cum_p/(cum_p+cum_n))/p.sum()
    within = 0
    aucs = []
    for i,(a,b) in enumerate(zip(edges[:-1],edges[1:])):
        if P[i]*N[i]==0:continue
        # Explicit local comparison using positive and negative frame counts
        # in each clip, including ties of the two classes in a boundary clip.
        v=score[a:b]
        order=np.sign(v[:,None]-v[None,:]).astype(np.int64)+1
        correct=int(p[a:b]@order@n[a:b])
        within += correct
        aucs.append(50*correct/(P[i]*N[i]))
    # Independent check by binary searches against all sorted negatives.
    order = np.argsort(score)
    sorted_scores = score[order]
    neg_prefix = np.r_[0,n[order].cumsum()]
    counts = [neg_prefix[np.searchsorted(sorted_scores,score,side=side)] for side in ('left','right')]
    assert twice==int(p@(counts[0]+counts[1]))
    assert 0 <= within <= 2*same and 0 <= twice-within <= 2*cross
    d = dict(Within=np.mean(aucs),Same=50*within/same,Cross=50*(twice-within)/cross,
             AUC=50*twice/total,AP=ap,R1=r1)
    assert abs((same*d['Same']+cross*d['Cross'])/total-d['AUC'])<1e-10
    return d

rows=[]; body=[]
for bb,label in [('qwen','Qwen'),('internvl3','IVL3'),('internvl25','IVL2.5')]:
    if body:body.append(r'\midrule')
    scores={}
    for name,key in [('Single','single'),('Full','D')]:
        d=stats(z[bb+'_'+key])
        for k in ['Within','AUC','AP','R1']:
            np.testing.assert_allclose(d[k],float(points[bb,name][k]),rtol=0,atol=1e-8)
        scores[name]=d
    scores['Difference']={k:scores['Full'][k]-scores['Single'][k] for k in scores['Full']}
    for model,d in scores.items():
        rows.append(dict(encoder=bb,model=model,same_pairs=same,cross_pairs=cross,**d))
        fields=[label if model=='Single' else '',model if model!='Difference' else r'Full $-$ Single']
        fields.extend((f'$' + format(value,'+.3f') + '$' if model=='Difference' else f'{value:.3f}') for value in d.values())
        body.append(' & '.join(fields)+r' \\')
with (out/'pairs.csv').open('w',encoding='utf8',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
(out/'pairs.tex').write_text('\n'.join(body)+'\n',encoding='utf8',newline='\n')
print('\n'.join(body))
# Hold every fitted parameter fixed and replace softmax(-s) by uniform weights.
# Verify the original subtraction direction using the six published AP changes.
import json
raw_rows=[]; effect_rows=[]
off=np.array(z['clip_counts'],dtype=np.int64)
kernel=np.exp(-.5*(np.arange(-4,5)/.4)**2)
kernel/=kernel.sum()
def smooth(a):
    return np.concatenate([np.convolve(1/(1+np.exp(-v)),kernel,'full')[4:-4]
                           for v in np.split(a,edges[1:-1])])
for bb,label,checks in [('qwen','Qwen',(1.194,1.205)),('internvl3','IVL3',(.427,.429)),('internvl25','IVL2.5',(.540,.542))]:
    f=json.loads(str(z[bb+'_meta']))
    sem,mot,full = (z[bb+'_'+suffix] for suffix in ('sem','mot','D_raw'))
    u=np.exp(np.repeat(np.minimum.reduceat(sem,edges[:-1]),off)-sem)
    cv=np.add.reduceat(u*mot,edges[:-1])/np.add.reduceat(u,edges[:-1])
    mu=np.add.reduceat(mot,edges[:-1])/off
    s=(sem-f['mu_s'])/f['sd_s']
    m=(mot-f['mu_m'])/f['sd_m']
    agree=np.maximum(np.minimum(s-f['q95_s'],m-f['q95_m']),0.)
    def raw(c):
        r=(mot-np.repeat(c,off)-f['mu_r'])/f['sd_r']
        return np.stack([s,m,r,agree],axis=1)@np.array(f['w'])+f['b']
    np.testing.assert_allclose(raw(cv),full,rtol=0,atol=1e-10)
    fixed=raw(mu)
    np.testing.assert_allclose(full-fixed,np.repeat((mu-cv)*f['w'][2]/f['sd_r'],off),rtol=0,atol=1e-10)
    np.testing.assert_allclose(smooth(full),z[bb+'_D'],rtol=0,atol=1e-11)
    for a,b in zip(edges[:-1],edges[1:]):
        ii=np.argsort(full[a:b])
        d=np.diff(fixed[a:b][ii])
        assert np.all(d>=0) and np.array_equal(d==0,np.diff(full[a:b][ii])==0)
    vals=[]
    for step,lhs,rhs,expected_ap in [('raw',full,fixed,checks[0]),('smoothed',smooth(full),smooth(fixed),checks[1])]:
        one=stats(lhs);other=stats(rhs)
        diff={k:one[k]-other[k] for k in one}
        assert round(diff['AP'],3)==expected_ap
        if step=='raw':assert diff['Within']==diff['Same']==0
        for name,d in [('Full',one),('Uniform replacement',other),('Difference',diff)]:
            effect_rows.append(dict(encoder=bb,stage=step,model=name,**d))
        vals.extend(diff[k] for k in ('Within','Cross','AP','R1'))
    raw_rows.append(' & '.join([label]+[f'$' + format(v,'+.3f') + '$' for v in vals])+r' \\')
with (out/'reference.csv').open('w',encoding='utf8',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(effect_rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(effect_rows)
(out/'reference.tex').write_text('\n'.join(raw_rows)+'\n',encoding='utf8',newline='\n')
print('\n'.join(raw_rows))
expected=here/'expected'
digests=(expected/'rendered.sha256').read_text('utf8').splitlines()
if len(digests)!=2:
    raise ValueError('Incomplete digest list')
for line in digests:
    digest,name=line.split('  ',1)
    if hashlib.sha256((out/name).read_text('utf8').encode('utf8')).hexdigest()!=digest:
        raise ValueError('Rounded output differs: '+name)
    filename=Path(name).with_suffix('.csv')
    def read_rows(folder):
        with (folder/filename).open(encoding='utf8',newline='') as stream:
            return list(csv.reader(stream))
    for a,b in zip(read_rows(expected),read_rows(out),strict=True):
        for x,y in zip(a,b,strict=True):
            if x!=y:
                np.testing.assert_allclose(float(x),float(y),atol=1e-7,rtol=0)
print('Both CSV files and formatted row digests match.')
