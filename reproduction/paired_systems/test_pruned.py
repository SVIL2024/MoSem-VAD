"""Check three-feature readout against real guided-head control D and test synthetic refits."""
import numpy as np
import argparse, json
from pathlib import Path
from pruned import fit_three,predict_three,from_cache
here=Path(__file__).resolve().parent
ap=argparse.ArgumentParser()
ap.add_argument('--archives',type=Path,help='Optional directory containing alignment/ and branches/ for all nine panels')
ap.add_argument('--synthetic',action='store_true',help='Also exercise both unguided cached-feature variants using the base code')
ap.add_argument('--save-example',action='store_true')
args=ap.parse_args()
def check(name,x,d,tau):
    result=fit_three(x['oof_sem'],x['oof_mot'],x['lengths'],x['labels'])
    score=predict_three(result,x['sem'],x['mot'],x['clip_counts'])
    error=np.abs(score-d).max()
    threshold_error=abs(result['tau99']-tau)
    print(name,'max |delta score|',error,'|delta threshold|',threshold_error,flush=True)
    np.testing.assert_allclose(score,d,rtol=0,atol=1e-6)
    np.testing.assert_allclose(result['tau99'],tau,rtol=0,atol=1e-6)
if args.save_example and not args.archives:
    ap.error('--save-example requires --archives')
if args.archives:
    a=args.archives/'alignment'
    b=args.archives/'branches'
    panels=[a/f'{bb}__{ds}.npz' for bb in ('qwen','internvl3','internvl25')
            for ds in ('ucf','xd','sh_reencoded')]
    for f in panels:
        x=np.load(f,allow_pickle=False)
        t=np.load(b/f.name,allow_pickle=False)
        assert all(np.array_equal(x[k],t[k]) for k in ('ids','clip_counts'))
        j=json.loads((b/(f.stem+'.json')).read_text('utf8'))['fits']['D']
        check(f.stem,x,t['D'],j['tau99_oof'])
        if args.save_example and f.stem=='qwen__xd':
            data={k:x[k] for k in ('lengths','labels','oof_sem','oof_mot','sem','mot','clip_counts')}
            np.savez_compressed(here/'inputs'/'guided_control.npz',**data,expected=t['D'],tau99=j['tau99_oof'])
else:
    z=np.load(here/'inputs'/'guided_control.npz',allow_pickle=False)
    check('qwen__xd',z,z['expected'],z['tau99'])
if args.synthetic:
    import torch
    torch.set_num_threads(1)
    rng=np.random.default_rng(46)
    lengths=np.full(16,8)
    n=lengths.sum()
    counts=np.array([5,12,3])
    y=np.arange(16)%2
    s=rng.normal(size=(n,24))+.18*np.repeat(y,lengths)[:,None]
    m=rng.normal(size=(n,14))+.08*np.repeat(y,lengths)[:,None]
    fixture=dict(lengths=lengths,clip_counts=counts,labels=y,groups=np.arange(16),
                 train_sem=s,train_mot=m,test_sem=rng.normal(size=(20,24)),
                 test_mot=rng.normal(size=(20,14)),bank=rng.normal(size=(6,24)))
    out=from_cache(fixture,'cpu')
    assert set(out['folds'])==set(range(4))
    alt=from_cache(dict(fixture,folds=out['folds'],test_mot=fixture['test_mot']*-1),'cpu')
    for mode in ('g','u'):
        assert (out[mode+'_beta'].shape==(3,) and np.all((out['P_'+mode]>=0)&(out['P_'+mode]<=1)))
        np.testing.assert_array_equal(out['test_'+mode],alt['test_'+mode])
        np.testing.assert_array_equal(out[mode+'_beta'],alt[mode+'_beta'])
    assert not np.allclose(out['test_g'],out['test_u'])
    print('Synthetic check passed for unguided semantic/prior propagation, fold replay and two gate policies.')
