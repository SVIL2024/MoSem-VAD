"""Rebuild the compact inputs from the immutable project archives."""
import argparse, hashlib, json, shutil
from pathlib import Path
import numpy as np
ap=argparse.ArgumentParser()
ap.add_argument("results",type=Path,help="code/results")
ap.add_argument("followups",type=Path,help="Step 10 folder containing analysis_50k")
ap.add_argument('--categories',type=Path,help='Optional replacement six-class summary')
args=ap.parse_args()
p=args.results.resolve()
dest=Path(__file__).resolve().parent/"inputs"
dest.mkdir(exist_ok=True)
manifest={}
def fingerprint(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f):
    manifest[str(f.relative_to(p).as_posix())]=fingerprint(f)
    return np.load(f,allow_pickle=False)
f=p/'symmetric_tau99_calibration_scores.npz'
assert fingerprint(f)==json.loads((p/'symmetric_tau99_calibration.json').read_text('utf8'))['scores_sha256']
z=read(f)
ref=p/'symmetric_tau99_calibration.json'
manifest[ref.name]=fingerprint(ref)
saved=json.loads(ref.read_text('utf8'))['cells']
thr={b:{a:{t:saved[b+'__xd']['points']['inner_head_oof'][k][t] for t in ('tau99','vFAR_99','fRec_99')} for a,k in [('Single','S-MLLM'),('Full','M4')]} for b in ('qwen','internvl3','internvl25')}
(dest/'thresholds.json').write_text(json.dumps(thr,indent=2,sort_keys=True)+'\n',encoding='utf8')
out={}
for b in ('qwen','internvl3','internvl25'):
    k=b+'__xd'
    a=read(p/'benchmark/replay'/f'{k}_preds.npz')
    h=read(p/'p0_weight_match_20261222/scores'/f'{k}.npz')
    for u in ('ids','clip_counts','positive_frames','negative_frames'):
        v=z[k+'/'+u]
        assert np.array_equal(v,h[u])
        if u in ('ids','clip_counts'): assert np.array_equal(v,a[u])
        if u=='ids':
            # Use the published source grouping. The compact replay contains
            # no video names or file paths.
            v=np.unique([str(i).split('__#')[0].lower() for i in v],return_inverse=True)[1]
            u='group'
        assert np.array_equal(out.setdefault(u,v),v)
    for u,c in [('Single','Single_MLLM_AsymLASP'),('Joint','M2_Joint_MSFTAP_FP64'),('Full','M4_MS_AsymLASP_Full')]:
        if u!='Joint': np.testing.assert_allclose(a[c],z[k+'/'+c],rtol=0,atol=1e-11)
        out[b+'_'+u]=a[c]
    np.testing.assert_allclose(h['D'],out[b+'_Full'],rtol=0,atol=1e-11)
    assert np.array_equal(np.argsort(h['D']),np.argsort(out[b+'_Full']))
    out[b+'_R']=h['R']
    follow=args.followups/'ucf_xd_sh'/f'{k}.npz'
    previous=args.followups/'inputs'/'p10_preds'/f'{k}.npz'
    for file in (follow,previous):
        manifest[file.relative_to(args.followups).as_posix()]=fingerprint(file)
    with np.load(follow,allow_pickle=False) as q, np.load(previous,allow_pickle=False) as prev:
        for u in ('ids','clip_counts','positive_frames','negative_frames'):
            np.testing.assert_array_equal(h[u],q[u])
        for u in ('ids','clip_counts'):
            np.testing.assert_array_equal(h[u],prev[u])
        np.testing.assert_allclose(out[b+'_Full'],q['G_gated'],rtol=0,atol=1e-11)
        for u in ('P_gated','P_ungated','G_ungated','A_mot','B_gated'):
            out[b+'_'+u]=q[u]
        out[b+'_F']=prev['F']
np.savez_compressed(dest/'xd.npz',**out)
from msad_iso import compact
compact(args.followups/'msad',manifest)
for f in sorted((args.followups/'analysis_50k').glob('*.csv')):
    manifest['analysis_50k/'+f.name]=fingerprint(f)
    shutil.copyfile(f,dest/f.name)
categories=args.categories or dest/'xd_6class_summary.json'
if not categories.exists():
    raise FileNotFoundError(categories)
manifest['xd_6class_summary.json']=fingerprint(categories)
if categories.resolve()!=(dest/'xd_6class_summary.json').resolve():
    shutil.copyfile(categories,dest/'xd_6class_summary.json')
for f in [args.followups/'msad_step10_summary.json',args.followups/'analysis_50k/exp4c_skewness_summary.json']:
    if not f.exists() and f.name=='msad_step10_summary.json': f=f.parent/'msad'/f.name
    manifest[f.name]=fingerprint(f)
    shutil.copyfile(f,dest/f.name)
(dest/'sources.json').write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n',encoding='utf8')
print('Validated all XD-800 source, video, clip, label and ranking alignments.')
