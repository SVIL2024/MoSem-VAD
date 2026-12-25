"""Resample the offline matched and factorial panels. Python 3.11 + NumPy.
Run in the checkout. Results are conditional on fitted scores, not on new fits.
"""
import hashlib
import sys
import json
import zipfile
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parents[2]
RESULT = BASE/'results'
R = RESULT/'revision_20261222'
bb = ['qwen','internvl3','internvl25']
order = ['D-M','D-B','D-C','D-C-B+A']
def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

def rank(s,p,n):
    """Tie-aware ROC-AUC and step AP, in points, using integer frame counts."""
    o=np.argsort(-s)
    j=np.r_[np.flatnonzero(np.diff(s[o])),len(o)-1]
    tp=np.cumsum(p[o],dtype=float)[j]
    fp=np.cumsum(n[o],dtype=float)[j]
    dp=np.diff(tp,prepend=0)
    return [100*(1-np.dot(dp,fp+np.r_[0,fp[:-1]])/(2*tp[-1]*fp[-1])),
            100*np.sum(dp*tp/(tp+fp))/tp[-1]]

def within(s,p,n,ct):
    bounds=np.r_[0,np.cumsum(ct)]
    return float(np.mean([rank(s[a:b],p[a:b],n[a:b])[0] for a,b in zip(bounds,bounds[1:])
                          if p[a:b].any() and n[a:b].any()]))

def bootstrap(s,p,n,idx,reps,auc):
    o=np.argsort(-s)
    cut=np.r_[np.flatnonzero(np.diff(s[o])),len(o)-1]
    g,pr,nr=idx[o],p[o].astype(float),n[o].astype(float)
    unique=len(cut)==len(s)
    values=[]
    for lo in range(0,len(reps),12):
        w=reps[lo:lo+12,g]
        dp=w*pr
        x=dp.cumsum(1)
        y=(w*nr).cumsum(1)
        if not unique:
            x,y=x[:,cut],y[:,cut]
            dp=np.diff(x,axis=1,prepend=0)
        if auc:
            f=y-.5*np.diff(y,axis=1,prepend=0)
            result=1-(dp*f).sum(1)/(x[:,-1]*y[:,-1])
        else:
            result=(dp*x/np.maximum(x+y,1)).sum(1)/x[:,-1]
        values.extend(100*result)
    assert np.isfinite(values).all()
    return np.array(values)

def analyze(tag):
    design=json.loads((R/'design.json').read_text())
    path=RESULT/'asym_normalization_ablation_scores.npz'
    assert sha(path)==design['reference']
    ds={'ucf_source':'ucf','sh_video':'sh_reencoded','xd267':'xd'}.get(tag,tag)
    if ds=='xd':
        a=json.loads((RESULT/'benchmark/replay/xd_axis.json').read_bytes())
        with zipfile.ZipFile(RESULT/'benchmark/refit_inputs.zip') as z:
            train=json.loads(z.read('benchmark/splits/admitted_train_xd.json'))['rows']
        sources={v['group'] for v in train}
    ref=np.load(path,allow_pickle=False)
    out=dict(seed=20261222,draws=3000,metric='AUC' if ds=='ucf' else 'AP',cells={})
    all_d=[]
    for backbone in bb:
        key=backbone+'__'+ds
        f=R/(key+'.npz')
        meta=json.loads(f.with_suffix('.json').read_bytes())
        assert meta['archive']==sha(f)
        assert meta['inputs']['design.json']==sha(R/'design.json')
        assert meta['inputs']['run_revision_controls.py']==sha(Path(__file__).with_name('run_revision_controls.py'))
        assert len(meta['folds'])==4 and sorted(sum(meta['folds'],[]))==list(range(meta['train']))
        z=np.load(f,allow_pickle=False)
        ids,ct,p,n=(z[k] for k in ('ids','clip_counts','positive_frames','negative_frames'))
        for name in ('ids','clip_counts','positive_frames','negative_frames'):
            assert np.array_equal(z[name],ref[key+'/'+name])
        assert max(abs(z['D']-ref[key+'/AsymPublished'])) < 1.e-5
        assert meta['max_center_shift_error']<1e-10 and all(x['converged'] for x in meta['fits'].values())
        assert max(max(x['stream_gradients']) for x in meta['fits'].values())<1.e-5
        if ds=='xd':
            gp=np.array([a[i]['group'] for i in ids])
        elif tag=='ucf_source':
            ua=json.loads((RESULT/'benchmark/replay/ucf_axis.json').read_bytes())
            gp=np.array([ua[i]['group'] for i in ids])
        elif tag=='sh_reencoded':
            gp=np.array([i.split('_')[0] for i in ids])
        else:
            gp=ids
        take=np.array([i not in sources for i in gp]) if tag=='xd267' else np.ones(len(ids),bool)
        names,gi=np.unique(gp[take],return_inverse=True)
        keep=np.repeat(take,ct)
        p,n,ct=p[keep],n[keep],ct[take]
        assert len(names)=={'ucf_source':289,'ucf':290,'xd':447,'xd267':263,'sh_reencoded':13,'sh_video':196}[tag]
        if backbone==bb[0]:
            first=ids[take]
            out.update(groups=len(names),videos=len(ct))
            g=len(names)
            reps=np.random.default_rng(20261222).multinomial(g,np.ones(g)/g,size=3000)
        else:
            assert np.array_equal(first,ids[take])
        it=np.repeat(gi,ct)
        samples={}
        cell=dict(archive=meta['archive'],metrics={},contrasts={})
        for arm in ('D','M','B','C','A','fixed','BagOnly'):
            s=(z[arm] if arm!='BagOnly' else ref[key+'/BagOnly'])[keep]
            auc,ap=rank(s,p,n)
            cell['metrics'][arm]=q=dict(auc=auc,ap=ap,within=within(s,p,n,ct))
            if arm!='BagOnly':
                raw=z[arm+'_raw'][keep]
                q.update(raw_within=within(raw,p,n,ct),raw_ap=rank(raw,p,n)[1])
                thresh=meta['fits']['D' if arm=='fixed' else arm]['tau99']
                fire=s>=thresh
                starts=np.r_[0,np.cumsum(ct)[:-1]]
                normal=np.add.reduceat(p,starts,dtype=np.int64)==0
                q.update(tau=thresh,fRec=float(100*p[fire].sum()/p.sum()),
                         vFAR=float(100*np.maximum.reduceat(fire,starts)[normal].mean()))
            if arm in ('D','M','B','C','A'):
                point=auc if ds=='ucf' else ap
                values=bootstrap(s,p,n,it,np.vstack((np.ones(g),reps)),ds=='ucf')
                assert abs(values[0]-point)<1e-7
                samples[arm]=values
            elif tag=='xd267' and arm=='BagOnly':
                v=bootstrap(s,p,n,it,np.vstack((np.ones(g),reps)),False)
                diff=samples['D']-v
                cell['bag_nominal']=[diff[0],*np.percentile(diff[1:],[2.5,97.5])]
        d,m,b,c,a0=(samples[k] for k in ('D','M','B','C','A'))
        all_d.extend([d-m,d-b,d-c,d-c-b+a0])
        out['cells'][backbone]=cell
        print(key,tag,'D M B C A',np.round([d[0],m[0],b[0],c[0],a0[0]],5),flush=True)
        z.close()
    x=np.stack(all_d)
    se=x[:,1:].std(1,ddof=1)
    use=se>0
    zmax=np.max(np.abs((x[use,1:]-x[use,:1])/se[use,None]),axis=0)
    crit=float(np.quantile(zmax,.95))
    out.update(max_critical=crit)
    for i,row in enumerate(x):
        est=row[0]
        out['cells'][bb[i//4]]['contrasts'][order[i%4]]=dict(
           estimate=est,nominal=np.percentile(row[1:],[2.5,97.5]).tolist(),
           simultaneous=[est-crit*se[i],est+crit*se[i]],se=se[i])
    (R/(tag+'_analysis.json')).write_text(json.dumps(out,indent=2,allow_nan=False)+'\n',encoding='utf8')

if __name__=='__main__':
    for tag in sys.argv[1:] or ('ucf','xd','sh_reencoded','xd267','sh_video','ucf_source'):
        analyze(tag)
