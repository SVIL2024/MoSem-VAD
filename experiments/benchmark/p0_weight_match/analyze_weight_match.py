"""CPU analysis of fixed test predictions. Run --part prior before the new fits finish."""
from pathlib import Path
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import sys
from zipfile import ZipFile
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import analyze_revision as legacy

CODE = HERE.parents[2]
ROOT = CODE/'results'
OLD = ROOT/'revision_20261222'
OUT = ROOT/'p0_weight_match_20261222'
BENCH = ROOT/'benchmark'
read = lambda p: json.loads(p.read_bytes())
sha = legacy.sha
SPEC = read(OUT/'protocol.json')
SETS, BBS = SPEC['panels'], SPEC['backbones']
AXIS = ('ids','clip_counts','positive_frames','negative_frames')
COUNTS = {'ucf':(290,140,140),'xd':(800,500,303),'sh_reencoded':(196,41,10)}
METRIC = {'ucf':'AUC','xd':'AP','sh_reencoded':'AP','xd267':'AP'}


def dump(path, rows):
    rows = list(rows)
    assert rows
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def train_rows(ds):
    suffix = 'sh' if ds == 'sh_reencoded' else ds
    with ZipFile(BENCH/'refit_inputs.zip') as zp:
        return json.loads(zp.read(f'benchmark/splits/admitted_train_{suffix}.json'))['rows']


def panel(ds, bb, new=False):
    key = bb+'__'+ds
    meta = read(OLD/(key+'.json'))
    f = OLD/(key+'.npz')
    assert sha(f) == meta['archive']
    assert meta['inputs']['design.json']==sha(OLD/'design.json')==SPEC['reference_inputs_sha256']
    assert meta['inputs']['run_revision_controls.py']==sha(HERE.parent/'run_revision_controls.py')
    with np.load(f, allow_pickle=False) as ar:
        z = {k:ar[k] for k in (*AXIS,'D','M','B','C','fixed','fixed_raw','D_raw')}
    ids,ct,p,n = (z[k] for k in AXIS)
    assert len(np.unique(ids))==len(ids)==len(ct)==COUNTS[ds][0]
    assert np.all(ct>0) and sum(ct)==len(p)==len(n)
    assert min(p)>=0 and min(n)>=0 and min(p+n)>0
    if ds=='sh_reencoded':
        with np.load(BENCH/'sh196_h264_replay_bundle.npz', allow_pickle=False) as sh:
            assert np.array_equal(ids,sh['ids']) and np.array_equal(ct,sh['clip_counts'])
            assert np.array_equal(p+n,sh['spans_concat'])
            assert np.array_equal(np.add.reduceat(p+n,np.r_[0,ct.cumsum()[:-1]]),sh['mask_lens'])
            starts=np.r_[0,np.cumsum(p+n,dtype=np.int64)[:-1]]
            assert np.array_equal(p,np.add.reduceat(sh['mask_concat'].astype(int),starts))
        groups = np.array([i.split('_')[0] for i in ids])
    else:
        axis = read(BENCH/'replay'/(ds+'_axis.json'))
        groups = np.array([axis[i]['group'] for i in ids])
        total, positive = [], []
        for i,count in zip(ids,ct):
            r = axis[i]
            t = np.arange(count)*24
            total.extend(np.minimum(24, r['frames']-t))
            positive.extend(sum((np.maximum(0,np.minimum(t+24,b)-np.maximum(t,a))
                                 for a,b in r['intervals']),np.zeros(count,dtype=int)))
        assert np.array_equal(p,positive) and np.array_equal(p+n,total)
    if new:
        file = OUT/'scores'/(key+'.npz')
        rec = read(file.with_suffix('.json'))
        assert rec['archive']==sha(file) and rec['prior_archive']==meta['archive']
        assert rec['inputs']['protocol']==sha(OUT/'protocol.json')
        assert rec['inputs']['trainer']==sha(HERE/'run_weight_match.py')
        assert rec['inputs']['solver']==SPEC['solver_sha256']
        assert all(rec['inputs'][k]==v for k,v in meta['inputs'].items())
        assert all(rec[k]==meta[k] for k in ['folds','training_manifest','layer','train','test','bank'])
        assert np.max(rec['autograd'])<1e-10 and len(rec['weights'])==11
        assert rec['replay_max_error']<=1e-5
        for arm in 'DMR':
            ft = rec['fits'][arm]
            assert ft['converged'] and len(ft['stream_gradients'])==10 and max(ft['stream_gradients'])<1e-5
            assert np.isfinite(ft['weights']).all() and 0<=ft['tau99']<=1
        with np.load(file,allow_pickle=False) as a:
            for k in AXIS:
                assert np.array_equal(z[k],a[k])
            for arm in 'DM':
                delta = np.max(abs(z[arm]-a[arm]))
                # Reuse of arms across analyses requires exact equality in this dataset.
                assert delta==rec['replay'][arm]['max_abs']==0,(key,arm,delta)
            z['R'] = a['R']
            z['R_raw'] = a['R_raw']
    for k in z.keys()-set(AXIS):
        assert z[k].shape==p.shape and np.isfinite(z[k]).all()
        if not k.endswith('_raw'):
            assert z[k].min()>=0 and z[k].max()<=1
    return z,groups


def ranking(s,p,n):
    """Grouped ties. Mann-Whitney with half credit, plus non-interpolated step AP."""
    order=np.argsort(-s,kind='stable')
    end=np.r_[np.flatnonzero(np.diff(s[order])),len(s)-1]
    tp=np.cumsum(p[order],dtype=np.float64)[end]
    fp=np.cumsum(n[order],dtype=np.float64)[end]
    dp=np.diff(tp,prepend=0.)
    dn=np.diff(fp,prepend=0.)
    assert tp[-1] and fp[-1]
    return np.array([((tp-.5*dp)*dn).sum()/(tp[-1]*fp[-1]),(dp*tp/(tp+fp)).sum()/tp[-1]])*100.


def interval_rows(labels,points,samples,name):
    std=samples.std(axis=0,ddof=1)
    good=std>0
    assert len(samples)>1 and np.isfinite(samples).all() and good.any()
    t=np.abs((samples[:,good]-points[good])/std[good])
    crit=np.quantile(t.max(axis=1),.95)
    lo,hi=np.quantile(samples,[.025,.975],axis=0)
    for i,(tag,bb,k,metric) in enumerate(labels):
        yield dict(dataset=tag,backbone=bb,contrast=k,metric=metric,estimate_pp=points[i],
                   low95_pp=points[i]-crit*std[i],high95_pp=points[i]+crit*std[i],
                   nominal_low_pp=lo[i],nominal_high_pp=hi[i],se_pp=std[i],
                   family=name,tests=len(labels),critical=crit,draws=len(samples))


def within_rows(samples,groups,rng,draws):
    labels,inv=np.unique(groups,return_inverse=True)
    mat=np.zeros((len(labels),samples.shape[1]+1))
    np.add.at(mat,inv,np.c_[samples,np.ones(len(groups))])
    chunks=[]
    for start in range(0,draws,500):
        take=rng.integers(0,len(mat),size=(min(500,draws-start),len(mat)))
        sums=mat[take].sum(axis=1)
        chunks.append(sums[:,:-1]/sums[:,[-1]])
    return np.vstack(chunks)


def within_analysis(folder,new):
    opt=SPEC['P0_2_3']
    rng=np.random.default_rng(opt['seed'])
    labels,points,samples,per_video,comparison,scores=[],[],[],[],[],[]
    arms=['D','R','M'] if new else ['D','M','B','C','fixed','D_raw','fixed_raw']
    contrasts=['D-R','R-M'] if new else ['D-M','D-B','D-C','D-fixed','D_raw-fixed_raw']
    for ds in SETS:
        columns=[]
        for bb in BBS:
            z,groups=panel(ds,bb,new)
            ids,ct,p,n=(z[k] for k in AXIS)
            edges=np.r_[0,ct.cumsum()]
            pv,nv=(np.add.reduceat(a.astype(int),edges[:-1]) for a in (p,n))
            which=(pv>0)&(nv>0)
            mix=np.repeat(which,ct)
            group=groups[which]
            if bb==BBS[0]:
                reference=(ids,group)
            assert np.array_equal(ids,reference[0]) and np.array_equal(group,reference[1])
            assert (len(ids),which.sum(),len(np.unique(group)))==COUNTS[ds]
            full,pooled,local={},{},{}
            base=dict(dataset=ds,backbone=bb)
            for arm in arms:
                s=z[arm]
                full[arm]=ranking(s,p,n)
                pooled[arm]=ranking(s[mix],p[mix],n[mix])
                local[arm]=np.vstack([ranking(s[a:b],p[a:b],n[a:b])
                                      for a,b,yes in zip(edges,edges[1:],which) if yes])
                if arm in 'DMBC' and len(arm)==1:
                    known=read(OLD/(ds+'_analysis.json'))['cells'][bb]['metrics'][arm]
                    assert np.max(np.abs(full[arm]-[known['auc'],known['ap']]))<1e-7
                    assert abs(local[arm][:,0].mean()-known['within'])<1e-7
                for j,met in enumerate(['AUC','AP']):
                    scores.append(dict(**base,arm=arm,metric=met,full=full[arm][j],
                                       pooled_mixed=pooled[arm][j],video_equal=local[arm][:,j].mean(),
                                       videos=len(ct),mixed=len(group),mixed_groups=len(set(group))))
            if not new:
                assert np.max(abs(local['D_raw']-local['fixed_raw']))<1e-7
            for pos,i in enumerate(np.flatnonzero(which)):
                row=dict(**base,video=ids[i],group=groups[i],positives=int(pv[i]),negatives=int(nv[i]))
                for arm in arms:
                    row[arm+'_AUC'],row[arm+'_AP']=local[arm][pos]
                per_video.append(row)
            for metric in ['AP','AUC']:
                j=int(metric=='AP')
                for k in contrasts:
                    lhs,rhs=k.split('-')
                    dif=local[lhs][:,j]-local[rhs][:,j]
                    comparison.append(dict(**base,contrast=k,metric=metric,
                           full_pp=full[lhs][j]-full[rhs][j],pooled_mixed_pp=pooled[lhs][j]-pooled[rhs][j],
                           video_equal_pp=dif.mean(),mixed=len(dif),groups=len(set(group))))
                    if 'fixed' not in k:
                        columns.append(dif)
                        labels.append((ds,bb,k,metric))
        mat=np.column_stack(columns)
        points.extend(mat.mean(axis=0))
        assert '50000 draws' in opt['sample']
        samples.append(within_rows(mat,reference[1],rng,50000))
    scores_arr=np.column_stack(samples)
    delta=np.array(points)
    assert len(labels)==(36 if new else 54)
    if not new:
        ix=[i for i,l in enumerate(labels) if l[2:]==('D-M','AUC')]
        assert len(ix)==9
        dump(folder/'P0_2_within_auc.csv',interval_rows([labels[i] for i in ix],delta[ix],
                                                      scores_arr[:,ix],'P0-2_D-M_across_9'))
    name='P0_1_secondary' if new else 'P0_3'
    dump(folder/(name+'_within_ci.csv'),interval_rows(labels,delta,scores_arr,name))
    dump(folder/(name+'_per_video.csv'),per_video)
    dump(folder/(name+'_aggregation.csv'),comparison)
    dump(folder/(name+'_scores.csv'),scores)
    print('OK',name,len(per_video),'mixed video/backbone pairs;',len(labels),'simultaneous comparisons',flush=True)


def verify_weights(key):
    ds=key.split('__')[1]
    rows=train_rows(ds)
    r=read(OUT/'scores'/(key+'.json'))
    train=set(range(len(rows)))
    assert sorted(sum(r['folds'],[]))==list(range(len(rows)))
    labels=np.array([int(i['label']) for i in rows])
    groups=np.array([i.get('scene',i['group']) for i in rows])
    cache=read(OUT/'train_counts.json')['sh' if ds=='sh_reencoded' else ds]
    assert cache['manifest']==r['training_manifest']
    assert cache['ids_hash']==hashlib.sha256(json.dumps([i['id'] for i in rows]).encode()).hexdigest()
    assert np.array_equal(labels,cache['labels'])
    lengths=np.array(cache['lengths'])
    assert len(lengths)==len(rows) and np.all(lengths>0)
    assert len(rows)==r["train"]
    subsets=[train]+[train-set(hold) for hold in r['folds']]+[train]
    for k,sub in enumerate(subsets):
        ii=sorted(sub)
        assert not set(groups[ii]) & set(groups[sorted(train-sub)])
        normal=[i for i in ii if labels[i]==0]
        for j in range(k*2,min(k*2+2,11)):
            w=r['weights'][j]
            assert w['stage']==('fusion' if j==10 else 'head')
            assert w['n']==len(ii) and w['n0']==len(normal)
            assert abs(w['extra']-.25)<1e-12
            assert abs(w['total_normal']-(.25+.75*len(normal)/len(ii)))<1e-12
            assert w['clips']==lengths[ii].sum() and w['normal_clips']==lengths[normal].sum()
            if ds!='xd':
                assert w['clips']==sum(len(rows[i]['indices']) for i in ii)
                assert w['normal_clips']==sum(len(rows[i]['indices']) for i in normal)
            assert 0<w['normal_clips']<w['clips']
            yield dict(key=key,fit=['full','fold1','fold2','fold3','fold4','oof'][k],
                       branch='fusion' if j==10 else ['semantic','motion'][j%2],**w)


def pooled_panel(tag,folder):
    """Resample the entire split, including normal-only videos. Paired across all arms."""
    ds='xd' if tag=='xd267' else tag
    training={r['group'] for r in train_rows(ds)}
    opt=SPEC['P0_1']
    assert '3000 paired' in opt['inference']
    cols,labels,table=[],[],[]
    for bb in BBS:
        z,source=panel(ds,bb,True)
        ids,ct,p,n=(z[k] for k in AXIS)
        take=np.ones(len(ids),bool)
        if tag=='xd267':
            take=np.array([i not in training for i in source])
            with ZipFile(BENCH/'refit_inputs.zip') as zp:
                expected=zp.read('benchmark/splits/xd267_source_disjoint_ids.txt').decode().splitlines()
            assert len(expected)==267 and set(ids[take])==set(expected)
        sample_id=ids if ds=='ucf' else source
        groups,gi=np.unique(sample_id[take],return_inverse=True)
        selected=np.repeat(take,ct)
        cluster=np.repeat(gi,ct[take])
        p,n=p[selected],n[selected]
        count=len(groups)
        assert count=={'ucf':290,'xd':447,'sh_reencoded':13,'xd267':263}[tag]
        if bb==BBS[0]:
            align=(ids.copy(),cluster)
            draws=np.random.default_rng(opt['seed']).multinomial(count,np.ones(count)/count,size=3000)
            draws=np.vstack((np.ones(count),draws))
        assert np.array_equal(ids,align[0]) and np.array_equal(cluster,align[1])
        def resample(arm):
            scores=z[arm][selected]
            point=ranking(scores,p,n)[int(ds!='ucf')]
            vals=legacy.bootstrap(scores,p,n,cluster,draws,ds=='ucf')
            assert abs(point-vals[0])<1e-8
            return vals
        # All arms read the same, already generated group counts.
        with ThreadPoolExecutor(max_workers=3) as pool:
            samples=dict(zip('DMR',pool.map(resample,'DMR')))
        delta={k:samples[k[0]]-samples[k[2]] for k in ['D-R','R-M','D-M']}
        assert np.max(np.abs(delta['D-R']+delta['R-M']-delta['D-M']))<1e-10
        orig=read(OLD/(tag+'_analysis.json'))['cells'][bb]['contrasts']['D-M']
        assert abs(orig['estimate']-delta['D-M'][0])<1e-7
        assert abs(orig['se']-delta['D-M'][1:].std(ddof=1))<1e-7
        row=dict(dataset=tag,backbone=bb,videos=int(take.sum()),groups=count,metric=METRIC[tag],
                 **{k:a[0] for k,a in samples.items()},**{k:a[0] for k,a in delta.items()})
        table.append(row)
        for name,x in delta.items():
            labels.append((tag,bb,name,METRIC[tag]))
            cols.append(x)
        print('POOLED',tag,bb,'D-R R-M D-M',np.round([v[0] for v in delta.values()],6),flush=True)
    arr=np.column_stack(cols)
    rows=list(interval_rows(labels,arr[0],arr[1:],'P0-1_'+tag))
    assert len(rows)==9
    dump(folder/('P0_1_'+tag+'_pooled.csv'),table)
    dump(folder/('P0_1_'+tag+'_ci.csv'),rows)


def combine(folder):
    for suffix in ['pooled','ci']:
        rows=[]
        for ds in SETS+['xd267']:
            with (folder/('P0_1_'+ds+'_'+suffix+'.csv')).open(encoding='utf8') as h:
                rows.extend(csv.DictReader(h))
        dump(folder/('P0_1_'+suffix+'.csv'),rows)
    def load(name):
        with (folder/(name+'.csv')).open(encoding='utf8') as f:
            return list(csv.DictReader(f))
    table=[]
    ci=load('P0_1_ci')
    sec=load('P0_1_secondary_within_ci')+load('P0_2_within_auc')
    for r in load('P0_1_pooled'):
        ds,bb=r['dataset'],r['backbone']
        for contrast in ('D-R','R-M','D-M'):
            def pick(records,metric):
                x,=[v for v in records if (v['dataset'],v['backbone'],v['contrast'],v['metric'])==
                    (ds,bb,contrast,metric)]
                return x
            primary=pick(ci,r['metric'])
            row=dict(dataset=ds,backbone=bb,metric=r['metric'],contrast=contrast,
                     left=r[contrast[0]],right=r[contrast[-1]])
            for prefix,item in [('pooled',primary),
                                ('within_auc',pick(sec,'AUC') if ds!='xd267' else None)]:
                for field in ('estimate_pp','low95_pp','high95_pp','family'):
                    row[prefix+'_'+field]=item[field] if item else ''
            table.append(row)
    dump(folder/'P0_1_paired_summary.csv',table)


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    p=argparse.ArgumentParser()
    p.add_argument('--part',choices=['prior','new','pooled','combine','all'],default='all')
    p.add_argument('--panel',choices=SETS+['xd267'])
    p.add_argument('--out',type=Path,default=OUT)
    args=p.parse_args()
    folder=args.out
    folder.mkdir(exist_ok=True,parents=True)
    if args.part in ['prior','all']:
        within_analysis(folder,False)
    if args.part in ['new','all']:
        dump(folder/'P0_1_training_weights.csv',
             (r for ds in SETS for bb in BBS for r in verify_weights(bb+'__'+ds)))
        within_analysis(folder,True)
    if args.part in ['pooled','all']:
        for tag in ([args.panel] if args.panel else SETS+['xd267']):
            pooled_panel(tag,folder)
    if args.part in ['combine','all']:
        combine(folder)


if __name__=='__main__':
    main()
