"""Check the archived controls, alignment, contrasts and timing on CPU."""
from pathlib import Path
import csv, hashlib, json, re, zipfile
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

base=Path(__file__).resolve().parents[2]
res=base/'results'
r=res/'revision_20261222'
names=('qwen','internvl3','internvl25')
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):
    return json.loads(p.read_bytes())
def metrics(s,p,n):
    y=np.repeat([1,0],len(s))
    weights=np.r_[p,n]
    return [100*fn(y,np.tile(s,2),sample_weight=weights) for fn in (roc_auc_score,average_precision_score)]
def stamp(k):
    m=re.fullmatch(r'[^#]+#(\d+)-(\d+)-(\d+)_(\d+)-(\d+)-(\d+)_label_.*',k)
    if not m:return
    a,b,c,d,e,f=map(int,m.groups())
    if max(b,c,e,f)<60:return a*3600+b*60+c,d*3600+e*60+f
def verify():
    assert __debug__, 'Run without Python -O'
    inputs=base/'reproduction/paired_systems/inputs'
    with (inputs/'exp4a_crossed_50k.csv').open(encoding='utf-8-sig') as stream:
        crossed={(row['scope'],row['backbone'],row['contrast']):row for row in csv.DictReader(stream)}
    assert len(crossed)==48
    with zipfile.ZipFile(res/'benchmark/refit_inputs.zip') as f:
        train=json.loads(f.read('benchmark/splits/admitted_train_xd.json'))['rows']
    ax=load(res/'benchmark/replay/xd_axis.json')
    sources={x['group'] for x in train}
    overlaps=[]
    for name,v in ax.items():
        if not stamp(name):continue
        start,end=stamp(name)
        for x in train:
            if x['group']!=v['group'] or not stamp(x['id']):continue
            left,right=stamp(x['id'])
            duration=min(end,right)-max(start,left)
            if duration>0:overlaps.append((name,duration))
    assert sorted(t for _,t in overlaps)==[11,17]
    archive=res/'asym_normalization_ablation_scores.npz'
    z=np.load(archive,allow_pickle=False)
    assert sha(archive)==load(r/'design.json')['reference']
    threshold_checks=changed=total=0
    tested=0
    for ds in ('ucf','xd','sh_reencoded','xd267'):
        report=load(r/(ds+'_analysis.json'))
        assert report['seed']==20261222 and report['draws']==3000
        for i,bb in enumerate(names):
            tag=bb+'__'+('xd' if ds=='xd267' else ds)
            ck=load(r/(tag+'.json'))
            vals=report['cells'][bb]
            assert sha(r/(tag+'.npz'))==ck['archive']==vals['archive']
            for f,h in ck['inputs'].items():
                if f.endswith('.py'):
                    src=base/('src/mosem_vad' if f=='ms_asymlasp.py' else 'experiments/benchmark')/f
                    assert sha(src)==h,(f,h)
                elif f=='design.json':assert sha(r/f)==h
                elif f==archive.name:assert sha(archive)==h
                else:assert sha(res/'benchmark'/f)==h
            npz=np.load(r/(tag+'.npz'),allow_pickle=False)
            ids,ct,p,n=(npz[k] for k in ('ids','clip_counts','positive_frames','negative_frames'))
            assert all(np.array_equal(npz[k],z[tag+'/'+k]) for k in ('ids','clip_counts','positive_frames','negative_frames'))
            assert np.array_equal(npz['D'],z[tag+'/AsymNormal'])
            assert max(abs(npz['D']-z[tag+'/AsymPublished']))<2e-15
            assert ck['max_center_shift_error']<5e-15
            assert sorted(sum(ck['folds'],[]))==list(range(ck['train']))
            assert len(ck['folds'])==4 and all(v['converged'] and max(v['stream_gradients'])<1e-5 for v in ck['fits'].values())
            keep=np.ones(len(p),bool)
            if ds=='xd267':
                unseen=np.array([ax[v]['group'] not in sources for v in ids])
                pref=np.array([v.startswith('v=') for v in ids])
                assert unseen.sum()==267 and pref[unseen].all() and pref[~unseen].sum()==156
                keep=np.repeat(unseen,ct)
                st=np.r_[0,ct.cumsum()[:-1]]
                norm=(np.add.reduceat(p,st,dtype=np.int64)==0)&unseen
                assert norm.sum()==92
                dual=np.load(res/'p1_experiments_20261207/dual_highcap/predictions'/(tag+'_dual_highcap.npz'),allow_pickle=False)
                assert np.array_equal(ids,dual['ids']) and np.array_equal(ct,dual['clip_counts'])
                for col,arr in enumerate([npz['D'],dual['Dual_MLP_AsymMIL_Ens'],dual['Dual_Conv1D_AsymMIL_Ens']],1):
                    vmax=np.maximum.reduceat(arr,st)
                    thresholds=[np.quantile(np.repeat(arr[v],p[v]),.2) for v in (keep,np.ones_like(p,bool))]
                    rates=[round(100*np.mean(vmax[norm]>=tau),2) for tau in thresholds]
                    assert all(0 <= rate <= 100 for rate in rates)
                    threshold_checks+=1
                    changed+=int(rates[0]!=rates[1])
                    if i==1 and col==1:
                        assert np.round(thresholds,6).tolist()==[.962651,.931997] and rates==[1.09,3.26]
                dual.close()
            if ds=='xd':
                safe=np.repeat(~np.isin(ids,[x for x,_ in overlaps]),ct)
                def apdiff(k):
                    return metrics(npz['D'][k],p[k],n[k])[1]-metrics(z[tag+'/Sym'][k],p[k],n[k])[1]
                assert abs(apdiff(safe)-apdiff(keep))<.001
            scores=[]
            for arm in 'ABCDM':
                q=metrics(npz[arm][keep],p[keep],n[keep])
                v=vals['metrics'][arm]
                assert np.allclose(q,[v['auc'],v['ap']],rtol=0,atol=1.e-8)
                scores.append(q[0 if ds=='ucf' else 1])
                tested+=2
            u,v,w,x,y=scores
            diffs=[x-y,x-v,x-w,x-w-v+u]
            for name,delta in zip(('D-M','D-B','D-C','D-C-B+A'),diffs):
                stat=vals['contrasts'][name]
                width=report['max_critical']*stat['se']
                pair=[delta-width,delta+width]
                assert np.allclose(pair,stat['simultaneous'],rtol=0,atol=1e-8)
                entry=crossed[ds,bb,name]
                assert int(entry['valid_draws'])==50000 and int(entry['family_size'])==12
                assert abs(float(entry['estimate_pp'])-delta)<1e-8
                assert float(entry['sim95_lo']) <= delta <= float(entry['sim95_hi'])
                total+=1
            npz.close()
    assert changed==6 and threshold_checks==9
    print('XD-267 diagnostics',threshold_checks,'different if XD-800 test quantile used',changed)
    print('Archived full fit reproduced bit for bit on all 9 panels. Cross-checked AUC/AP values',tested)
    iso=load(r/'msad_iso.json')
    for file,h in iso['hashes'].items():assert sha(base/file)==h
    assert total==48 and tested==120
    for name in ('Single_MLLM_AsymLASP','CRG_NoRelMot','Dual_SymMIL','BagOnly_MIL','Dual_Conv1D_AsymMIL'):
        for bb in names:
            estimate,lo,hi=iso['msad'][bb]['iso']['delta_full_minus_reference'][name]
            assert np.isfinite([estimate,lo,hi]).all() and lo<=hi
    al=load(r/'alert_timing.json')
    for file,h in al['hashes'].items():assert sha(res/file)==h
    assert len(al['runs'])==5
    for run in al['runs'].values():
        for mode in ('instant','median','p95'):
            v=run[mode]
            assert 0<=v['hits']<=v['reachable']<=v['events']
            assert abs(100*v['hits']/v['events']-v['recall'])<1e-8
    print('Verified 48 crossed contrasts, MSAD input hashes and five timing records.')

if __name__=='__main__':
    verify()
