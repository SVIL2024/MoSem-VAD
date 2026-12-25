"""Read-only validation. Independent point estimates via scikit-learn and checks on CI files."""
import csv
import json
import sys
import numpy as np
import sklearn
from sklearn.metrics import average_precision_score, roc_auc_score
import analyze_weight_match as a


def rows(name):
    with (a.OUT/(name+'.csv')).open(encoding='utf8') as f:
        return list(csv.DictReader(f))


def frame_metrics(s,p,n,expand=False):
    # Split every clip into two tied observations. On individual videos, explicitly
    # expand both types of frames. On entire datasets use integer sample weights.
    w=np.r_[p,n].astype(np.int64)
    y=np.r_[np.ones(len(p)),np.zeros(len(n))]
    scores=np.tile(s,2)
    if expand:
        y,scores,w=np.repeat(y,w),np.repeat(scores,w),None
    return 100*np.array([roc_auc_score(y,scores,sample_weight=w),
                         average_precision_score(y,scores,sample_weight=w)])


def check_ci(name,count,draws):
    values=rows(name)
    assert len(values)==count
    assert len(set(tuple(r[i] for i in ('dataset','backbone','contrast','metric')) for r in values))==count
    for r in values:
        assert int(r['draws'])==draws and int(r['tests'])==count
        estimate=float(r['estimate_pp'])
        half=float(r['se_pp'])*float(r['critical'])
        assert abs(estimate-half-float(r['low95_pp']))<1.e-9
        assert abs(estimate+half-float(r['high95_pp']))<1.e-9
        assert float(r['nominal_high_pp'])>=float(r['nominal_low_pp'])
    return values


def keys(row):
    return tuple(row[k] for k in ['dataset','backbone','contrast','metric'])


def check_within(new):
    name='P0_1_secondary' if new else 'P0_3'
    table=rows(name+'_per_video')
    assert len(table)==2043
    metrics=rows(name+'_scores')
    comparison={keys(r):r for r in rows(name+'_aggregation')}
    ci=check_ci(name+'_within_ci',36 if new else 54,50000)
    if not new:
        ci+=check_ci('P0_2_within_auc',9,50000)
    for r in ci:
        assert abs(float(r['estimate_pp'])-float(comparison[keys(r)]['video_equal_pp']))<1.e-9
    errors=[]
    per=0
    for ds in a.SETS:
        for bb in a.BBS:
            z,groups=a.panel(ds,bb,new)
            ids,ct,p,n=(z[k] for k in a.AXIS)
            starts=np.r_[0,ct.cumsum()]
            indices=[i for i,(l,h) in enumerate(zip(starts,starts[1:])) if
                     p[l:h].sum()>0 and n[l:h].sum()>0]
            sel=np.repeat(np.isin(np.arange(len(ct)),indices),ct)
            sub=[r for r in table if r['dataset']==ds and r['backbone']==bb]
            assert list(ids[indices])==[r['video'] for r in sub] and list(groups[indices])==[r['group'] for r in sub]
            recs=[r for r in metrics if r['dataset']==ds and r['backbone']==bb]
            by_arm={}
            for arm in (['D','M','R'] if new else ['D','M','B','C','fixed','D_raw','fixed_raw']):
                s=z[arm]
                full=frame_metrics(s,p,n)
                pooled=frame_metrics(s[sel],p[sel],n[sel])
                va=[]
                for r,i in zip(sub,indices):
                    l,h=starts[i:i+2]
                    assert int(r['positives'])==p[l:h].sum() and int(r['negatives'])==n[l:h].sum()
                    # Expand even raw-score controls so a tie or indexing error is visible.
                    obs=frame_metrics(s[l:h],p[l:h],n[l:h],True)
                    va.append(obs)
                    errors.append(max(abs(obs-np.array([float(r[arm+'_AUC']),float(r[arm+'_AP'])]))))
                    per+=1
                vals=np.stack([full,pooled,np.mean(va,axis=0)])
                by_arm[arm]=vals
                for j,met in enumerate(['AUC','AP']):
                    row,=[r for r in recs if r['arm']==arm and r['metric']==met]
                    expected=[float(row[k]) for k in ['full','pooled_mixed','video_equal']]
                    errors.append(max(abs(vals[:,j]-expected)))
            for (d,b,k,m),r in comparison.items():
                if (d,b)!=(ds,bb):
                    continue
                l,h=k.split('-')
                expected=[float(r[t]) for t in ['full_pp','pooled_mixed_pp','video_equal_pp']]
                errors.append(max(abs((by_arm[l]-by_arm[h])[:,int(m=='AP')]-expected)))
            assert np.max(errors)<1.e-7
        print(name,ds,'complete',flush=True)
    return {'video_arm_pairs':per,'max_error_pp':float(np.max(errors))}


def check_new():
    fits,weightlog,err=[],[],[]
    for ds in a.SETS:
        for bb in a.BBS:
            key=bb+'__'+ds
            r=a.read(a.OUT/'scores'/(key+'.json'))
            weightlog.extend(a.verify_weights(key))
            fits.append(r)
            assert max(r['replay'][k]['max_abs'] for k in 'DM')==0
            for arm in 'DM':
                for field in ['tau99','q95','weights','b','mu_r','sd_r']:
                    old=a.read(a.OLD/(key+'.json'))
                    assert np.allclose(old['fits'][arm][field],r['fits'][arm][field],rtol=0,atol=1e-10)
    assert len(weightlog)==99
    out=rows('P0_1_training_weights')
    assert out==[{k:str(v) for k,v in w.items()} for w in weightlog]
    # Verify all nine receipts directly. Console output is not needed for replay.
    assert len(fits)==9 and len({row['archive'] for row in fits})==9
    assert all(row['inputs']['protocol']==a.sha(a.OUT/'protocol.json') for row in fits)
    assert all(fit['converged'] for row in fits for fit in row['fits'].values())
    for tag in a.SETS+['xd267']:
        ds='xd' if tag=='xd267' else tag
        raw=rows('P0_1_'+tag+'_pooled')
        ci=check_ci('P0_1_'+tag+'_ci',9,3000)
        assert len(raw)==3
        for row in raw:
            bb=row['backbone']
            z,g=a.panel(ds,bb,True)
            ids,ct,p,n=(z[k] for k in a.AXIS)
            if tag=='xd267':
                train={r['group'] for r in a.train_rows(ds)}
                mask=np.repeat(np.array([i not in train for i in g]),ct)
                assert sum(i not in train for i in g)==267
            else:
                mask=np.ones(len(p),bool)
            scores={k:frame_metrics(z[k][mask],p[mask],n[mask])[int(ds!='ucf')] for k in 'DMR'}
            for k,v in scores.items():
                err.append(abs(v-float(row[k])))
            for k in ['D-R','D-M','R-M']:
                x,=[r for r in ci if r['contrast']==k and r['backbone']==bb]
                err.append(abs(float(x['estimate_pp'])-float(row[k])))
                err.append(abs(scores[k[0]]-scores[k[2]]-float(row[k])))
    assert max(err)<1e-7
    for suffix in ['pooled','ci']:
        assert rows('P0_1_'+suffix)==sum([rows('P0_1_'+t+'_'+suffix) for t in a.SETS+['xd267']],[])
    return dict(panels=len(fits),R_weight_checks=len(weightlog),
                stream_fits=sum(len(f['stream_gradients']) for r in fits for f in r['fits'].values()),
                fusion_fits=sum(len(r['fits']) for r in fits),
                max_grad=max(max(f['stream_gradients']) for r in fits for f in r['fits'].values()),
                max_autograd_error=float(np.max([r['autograd'] for r in fits])),
                max_pooled_point_error_pp=max(err), exact_control_arrays=2*len(fits))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Do not disable validation')
    mode=sys.argv[1] if len(sys.argv)>1 else 'all'
    assert mode in ('prior','new','all')
    checks=dict(python=sys.version.split()[0],numpy=np.__version__,sklearn=sklearn.__version__)
    if mode in ('prior','all'):
        checks['prior']=check_within(False)
    if mode in ('new','all'):
        checks['new']=check_new()
        checks['secondary']=check_within(True)
    print('PASS',json.dumps(checks,sort_keys=True))
