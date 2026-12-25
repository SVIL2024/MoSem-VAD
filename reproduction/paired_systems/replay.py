"""XD-800 retrospective, conditional on the saved fits. Python 3.10+, NumPy."""
from pathlib import Path
import csv, tempfile, shutil, subprocess, os, argparse
import numpy as np
here=Path(__file__).resolve().parent
src=here/'inputs'
ap=argparse.ArgumentParser()
ap.add_argument('--out',type=Path,default=here/'recomputed')
ap.add_argument('--numpy-only',action='store_true')
args=ap.parse_args()
args.out.mkdir(exist_ok=True,parents=True)
def write(name,rows):
    with (args.out/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
        t=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        t.writeheader()
        for r in rows: t.writerow({k:'%.9f'%v if isinstance(v,(np.floating,float)) else v for k,v in r.items()})
def read(name):
    with (src/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
z=np.load(src/'xd.npz',allow_pickle=False)
ix,counts,pos,neg=[z[x].astype(np.int64) for x in ('group','clip_counts','positive_frames','negative_frames')]
g=np.repeat(ix,counts)
parts=np.r_[0,counts.cumsum()]
mixed=(np.add.reduceat(pos,parts[:-1])>0)&(np.add.reduceat(neg,parts[:-1])>0)
assert len(ix)==800 and mixed.sum()==500 and np.unique(ix[mixed]).size==303
assert np.array_equal(np.unique(ix),np.arange(447))
assert len(g)==len(pos)==len(neg)==97895 and np.all((pos+neg<=24)&(pos+neg>0))
assert (pos.sum(),neg.sum())==(538324,1797477)
B=50000
w=np.empty((B+1,447),dtype=np.uint16)
w[0]=1
w[1:]=np.random.default_rng(20261225).multinomial(447,np.ones(447)/447,size=B)
den=w@np.bincount(ix[mixed],minlength=447).astype(float)
assert den.min()>0
def brute(order,weights):
    m=weights[g[order]].astype(np.int64)
    rows=order[m>0]
    wp=pos[rows]*m[m>0]
    cp=np.cumsum(wp)
    cn=np.cumsum(neg[rows]*m[m>0])
    return [100*((cp/(cp+cn))@wp)/cp[-1],
            100*np.interp(.01,np.r_[0,cn/cn[-1]],np.r_[0,cp/cp[-1]])]
def metrics(s,exe):
    # All clip scores in these fixed arrays are distinct. Frames belonging
    # to the same clip are treated as one tie block, including boundary clips.
    assert np.isfinite(s).all() and np.unique(s).size==len(g)
    order=np.argsort(-s)
    if exe:
        clips=np.stack([g[order],pos[order],neg[order]],axis=1).astype(np.uint16)
        y=subprocess.run([str(exe),str(B+1),'447',str(len(order))],check=True,
                         input=w.tobytes()+clips.tobytes(),stdout=subprocess.PIPE)
        raw=np.frombuffer(y.stdout,dtype=np.float64).reshape(B+1,2)
        for i in (0,1,2,7,22,45,100,1438,12931,49321,50000):
            np.testing.assert_allclose(raw[i],brute(order,w[i]),rtol=0,atol=1e-9)
    else:
        raw=np.array([brute(order,v) for v in w])
    within=np.zeros(447)
    for v in np.flatnonzero(mixed):
        a,b=parts[v:v+2]
        t=np.argsort(-s[a:b])+a
        positive,negative=pos[t],neg[t]
        within[ix[v]]+=100*((positive.cumsum()-.5*positive)@negative)/(positive.sum()*negative.sum())
    return np.column_stack([raw[:,0],(w@within)/den,raw[:,1]])
def flips(b,d,r):
    assert np.unique(r).size==len(r)
    x=[]
    for v in np.flatnonzero(mixed):
        a,c=parts[v:v+2]
        pi=np.flatnonzero(pos[a:c])+a
        ni=np.flatnonzero(neg[a:c])+a
        wd=d[pi,None]>d[ni]
        wr=r[pi,None]>r[ni]
        wt=pos[pi,None]*neg[ni]
        up=wt[wd & ~wr].sum()
        down=wt[wr & ~wd].sum()
        x.append((up,down,wt.sum()))
        video.append(dict(backbone=b,video_index=v,source_index=ix[v],corrected=up,introduced=down,pairs=wt.sum()))
    u,l,t=np.array(x).T
    return dict(backbone=b,improve=(u>l).sum(),equal=(u==l).sum(),decline=(u<l).sum(),
                any_flip=((u+l)>0).sum(),corrected=np.mean(100*u/t),introduced=np.mean(100*l/t),
                gross=np.mean(100*(u+l)/t),net=np.mean(100*(u-l)/t))
backbones=('qwen','internvl3','internvl25')
labels=('AP','Within-AUC','recall_at_fpr')
byname=('pooled','within','fpr')
cols=('pooled_ap','within_auc','rec_at_1fpr')
pred={}
video=[]; local=[]
with tempfile.TemporaryDirectory() as tmp:
    exe=None
    if not args.numpy_only and shutil.which('g++'):
        exe=Path(tmp)/('rank.exe' if os.name=='nt' else 'rank')
        cmd=['g++','-O3','-std=c++11',str(here/'rank.cpp'),'-o',str(exe)]
        if os.name=='nt': cmd.append('-static')
        if os.name=='nt' or subprocess.run(cmd+['-fopenmp']).returncode:
            subprocess.run(cmd,check=True)
        os.environ.setdefault('OMP_NUM_THREADS','4')
    for b in backbones:
        for name in ('Full','Single','Joint','P_gated','P_ungated','G_ungated'):
            pred[b,name]=metrics(z[b+'_'+name],exe)
            print(b,name,pred[b,name][0],flush=True)
        local.append(flips(b,z[b+'_Full'],z[b+'_R']))
write('paired_flips',local)
write('video_counts',video)
deltas={(b,c,j):pred[b,'Full'][:,j]-pred[b,c][:,j] for b in backbones for c in ('Single','Joint') for j in range(3)}
ds=np.stack(list(deltas.values()))
se=ds[:,1:].std(axis=1,ddof=1)
assert np.all(np.isfinite(ds)) and se.min()>0
crit=np.quantile(np.max(np.abs((ds[:,1:]-ds[:,:1])/se[:,None]),axis=0),.9875)
print('18-contrast 98.75% critical value',crit)
points=read('exp1_exp3_point_scores')
arch=[read('exp3_'+f+'_50k') for f in byname]
def point(b,arm):
    [row]=[r for r in points if r['scope']=='xd' and r['backbone']==b and r['arm']==arm]
    return np.array([float(row[k]) for k in cols])
def archived(b,arm,j):
    [r]=[r for r in arch[j] if r['scope']=='xd' and r['backbone']==b and r['contrast']=='G_gated-'+arm
         and r['metric']==labels[j] and (j!=2 or float(r['budget_pct'])==1)]
    assert int(r['valid_draws'])==B
    np.testing.assert_allclose(float(r['estimate_pp']),point(b,'G_gated')[j]-point(b,arm)[j],atol=1e-9,rtol=0)
    return float(r['sim9875_lo']),float(r['sim9875_hi'])
scores=[]
for b in backbones:
    np.testing.assert_allclose(pred[b,'Full'][0],point(b,'G_gated'),rtol=0,atol=1e-8)
    for m in ('Single','Joint','Full','G_ungated','P_gated','P_ungated'):
        a=pred[b,m][0]
        if m in ('P_gated','P_ungated','G_ungated'):
            np.testing.assert_allclose(a,point(b,m),rtol=0,atol=1e-8)
        scores.append(dict(backbone=b,arm=m,AP=a[0],Within_AUC=a[1],recall1=a[2],source='replayed'))
write('point_scores',scores)
rows=[]
for i,((b,ref,j),d) in enumerate(deltas.items()):
    lo,hi=d[0]-crit*se[i],d[0]+crit*se[i]
    rows.append(dict(backbone=b,reference=ref,metric=labels[j],arm='Full',delta=d[0],lower=lo,upper=hi,method='paired',se=se[i],critical=crit))
    for arm in ('P_gated','P_ungated'):
        l,u=archived(b,arm,j)
        diff=point(b,arm)[j]-pred[b,ref][0,j]
        rows.append(dict(backbone=b,reference=ref,metric=labels[j],arm=arm,delta=diff,lower=lo-u,upper=hi-l,method='projected',se='',critical=''))
# Retain the historical, less precise projections as a sensitivity check.
write('projection_sensitivity',rows)
paired={(b,arm,ref,j):pred[b,arm][:,j]-pred[b,ref][:,j]
        for b in backbones for arm in ('Full','P_gated','P_ungated')
        for ref in ('Single','Joint') for j in range(3)}
ds=np.stack(list(paired.values()))
se=ds[:,1:].std(axis=1,ddof=1)
assert ds.shape==(54,B+1) and np.isfinite(ds).all() and se.min()>0
crit=np.quantile(np.max(np.abs(ds[:,1:]-ds[:,:1])/se[:,None],axis=0),.95)
previous={(r['backbone'],r['arm'],r['reference'],r['metric']):r for r in rows}
direct=[]
for i,((b,arm,ref,j),d) in enumerate(paired.items()):
    old=previous[b,arm,ref,labels[j]]
    np.testing.assert_allclose(d[0],old['delta'],rtol=0,atol=1e-8)
    direct.append(dict(backbone=b,reference=ref,metric=labels[j],arm=arm,
        delta=d[0],lower=d[0]-crit*se[i],upper=d[0]+crit*se[i],
        method='paired',se=se[i],critical=crit))
write('contrasts',direct)
print('54-contrast 95% critical value',crit)
# At each model's own training threshold. These are descriptive, not ROC points.
import json
thresholds=json.loads((src/'thresholds.json').read_text('utf8'))
rates=[]
for b in backbones:
    for name in ('Single','Full','G_ungated','P_gated','P_ungated'):
        if name in ('Full','Single'):
            item=thresholds[b][name]
            tau=item['tau99']
        else:
            [item]=[r for r in points if r['scope']=='xd' and r['backbone']==b and r['arm']==name]
            tau=float(item['tau99'])
        mask=z[b+'_'+name]>=tau
        vf=100*np.logical_or.reduceat(mask,parts[:-1])[~mixed].mean()
        fr=100*pos[mask].sum()/pos.sum()
        fp=100*neg[mask].sum()/neg.sum()
        np.testing.assert_allclose((vf,fr),(float(item['vFAR_99']),float(item['fRec_99'])),rtol=0,atol=1e-9)
        if 'fFPR_99' in item: np.testing.assert_allclose(fp,float(item['fFPR_99']),atol=1e-9,rtol=0)
        rates.append(dict(backbone=b,arm=name,tau99=tau,videoFAR=vf,frame_recall=fr,frame_FPR=fp,source='replayed'))
write('threshold_rates',rates)
print('All checks passed.')
