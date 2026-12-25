"""Build a portable score archive from the original project without media, identifiers or paths."""
import numpy as np, hashlib, json
from pathlib import Path
from argparse import ArgumentParser
parser=ArgumentParser()
parser.add_argument('repository',type=Path,help='MoSem-VAD root containing results and splits')
parser.add_argument('archives',type=Path,help='Original records in alignment/, branches/ and layer_scan/')
args=parser.parse_args()
src=args.repository.resolve()
archives=args.archives.resolve()
dest=Path(__file__).resolve().parent/'inputs'
dest.mkdir(exist_ok=True)
results=src/'results'
base=archives/'alignment'
branches=archives/'branches'
manifest={}
def track(f):
    if f.is_relative_to(results) or f.is_relative_to(src/'splits'):
        key=f.relative_to(src)
    else:
        key=f.relative_to(archives)
    manifest[key.as_posix()]=hashlib.sha256(f.read_bytes()).hexdigest()
    return f
def read(f):return np.load(track(f),allow_pickle=False)
def js(f):return json.loads(track(f).read_text(encoding='utf-8-sig'))
transfer=read(results/'benchmark/replay/cross_transfer_preds.npz')
receipt=js(results/'benchmark/replay/cross_transfer_receipt.json')
assert manifest['results/benchmark/replay/cross_transfer_preds.npz']==receipt['npz_sha256']
sys=read(results/'symmetric_tau99_calibration_scores.npz')
meta=js(results/'symmetric_tau99_calibration.json')
assert manifest['results/symmetric_tau99_calibration_scores.npz']==meta['scores_sha256']
sel=js(results/'benchmark/selector_replay.json')
for scope,label in [('xd','xd'),('ucf','ucf'),('sh_reencoded','sh')]:
    out={}
    for b in ('qwen','internvl3','internvl25'):
        k=b+'__'+scope
        z=read(base/(k+'.npz'));info=js(base/(k+'.json'))
        fit=info['fits']['D']
        pair=read(results/f'p0_weight_match_20261222/scores/{k}.npz')
        simple=read(branches/(k+'.npz'))
        assert info['layer']==sel[k]['layer']
        for c in ('ids','clip_counts','positive_frames','negative_frames'):
            assert np.array_equal(z[c],sys[k+'/'+c]) and np.array_equal(z[c],pair[c])
            if c in simple.files:assert np.array_equal(z[c],simple[c])
        for c in ('clip_counts','positive_frames','negative_frames','labels','lengths'):
            assert np.array_equal(out.setdefault(c,z[c]),z[c])
        np.testing.assert_allclose(z['D'],sys[k+'/M4_MS_AsymLASP_Full'],rtol=0,atol=1e-10)
        np.testing.assert_allclose(z['D'],pair['D'],rtol=0,atol=1e-10)
        for c in ('sem','mot','oof_sem','oof_mot','D','D_raw'):
            out[b+'_'+c]=z[c]
        out[b+'_meta']=np.array(json.dumps(fit))
        out[b+'_R']=pair['R']
        out[b+'_A']=simple['A']
        out[b+'_single']=sys[k+'/Single_MLLM_AsymLASP']
        if label!='sh':
            pre=b+'__'+('ucf_to_xd' if label=='xd' else 'xd_to_ucf')+'/'
            for c in ('ids','clip_counts','positive_frames','negative_frames'):
                assert np.array_equal(transfer[pre+c],z[c])
            groups=transfer[pre+'groups']
            out[b+'_xFull']=transfer[pre+'M4_MS_AsymLASP_Full']
            out[b+'_xSingle']=transfer[pre+'Single_MLLM_AsymLASP']
        else:
            groups=[v.split('_')[0] for v in z['ids']]
        ix=np.unique(groups,return_inverse=True)[1]
        assert np.array_equal(out.setdefault('group',ix),ix)
        if label=='xd':
            key=lambda v:v.split('__#')[0].lower()
            assert np.array_equal(groups,[key(v) for v in z['ids']])
            seen=np.isin(groups,[key(v) for v in z['train_ids']])
            assert seen.sum()==533 and len(np.unique(ix[~seen]))==263
            assert np.array_equal(out.setdefault('seen',seen),seen)
            g=read(results/f'refit/attribution/{k}_scores.npz')
            for col in ['ids','clip_counts']:assert np.array_equal(z[col],g[col])
            for col in g.files:
                if col.startswith('Gate_'):out[b+'_'+col]=g[col]
    assert np.unique(ix).size=={'xd':447,'ucf':289,'sh':13}[label]
    np.savez_compressed(dest/(label+'.npz'),**out)
    print(label,len(ix),np.unique(ix).size,len(out['positive_frames']))
scan=js(archives/'layer_scan/xd_all28_layers_results.json')
assert scan['train_videos']==400 and scan['test_videos']==80 and len(scan['layers'])==28
scan.pop('test_video_ids',None)
scan['full_train_selector']=sel['qwen__xd']['scores']
(dest/'layer_scan.json').write_text(json.dumps(scan,indent=2)+'\n',encoding='utf8')
msad=js(results.parent/'splits/msad_test_sensitivity.json')['rows']
m={r['id']:r for r in msad}
root=results/'p1_experiments_20261207/msad_eval'
e=js(root/'msad_mosem_evaluation.json')
out={}
for b in ('qwen','internvl3','internvl25'):
    f=next(root.rglob(b+'__msad_mosem_preds.npz'))
    a=read(f)
    assert hashlib.sha256(f.read_bytes()).hexdigest() in str(e['verified_prediction_npz_sha256'])
    rows=[m[v] for v in a['ids']]
    assert len(rows)==len(m)==240 and np.array_equal(a['frames'],[r['frames'] for r in rows])
    lengths=a['clip_counts']
    assert np.array_equal(lengths,[len(r['positive_frames_per_clip']) for r in rows])
    for key,val in [('frames',a['frames']),('clip_counts',lengths),('iso',np.array([r['container']=='ISO-BMFF' for r in rows])),('pos',np.concatenate([r['positive_frames_per_clip'] for r in rows]))]:
        assert np.array_equal(out.setdefault(key,val),val)
    out[b+'_Full']=a['M4_MS_AsymLASP_Full']
    out[b+'_Single']=a['Single_MLLM_AsymLASP']
np.savez_compressed(dest/'msad.npz',**out)
(dest/'sources.json').write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n',encoding='utf8')
