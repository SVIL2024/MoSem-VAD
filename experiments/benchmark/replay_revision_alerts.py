"""SH-196 retrospective timing sensitivity. Cached alarms, no new threshold selection."""
from pathlib import Path
import hashlib, json
import numpy as np
res=Path(__file__).resolve().parents[2]/'results'
p1=res/'p1_experiments_20261207/streaming_p1'
base=res/'benchmark'
files=[p1/'replicate_padding_ablation.json',p1/'multi_video_raw_streaming.json',
       base/'sh196_h264_replay_bundle.npz']
pad=json.loads(files[0].read_bytes())['cells']
runs=json.loads(files[1].read_bytes())['runs']
with np.load(files[2],allow_pickle=False) as bundle:
    masks=dict(zip(bundle['ids'].tolist(),np.split(bundle['mask_concat'],np.cumsum(bundle['mask_lens'])[:-1])))
assert len(masks)==196
out=dict(method='25 frames/s, last-frame timestamps, half-open frame events, single FIFO server reset per recording, constant service scenarios, cached predictions, no startup',runs={})
for key,run in runs.items():
    name=key.split('__')[0]+'__sh_reencoded'
    tau=pad[name]['tau99_zero_ckpt']
    assert np.isclose(tau,run['tau99_cau'],atol=1e-10,rtol=0)
    f=base/'replay'/(name+'_preds.npz')
    files.append(f)
    with np.load(f,allow_pickle=False) as preds:
        scores=dict(zip(preds['ids'].tolist(),np.split(preds['M5_MS_AsymLASP_Causal'], np.cumsum(preds['clip_counts'])[:-1])))
    row={}
    for label,cost in [('instant',0.),('median',run['pooled_warm_p50_ms']),('p95',run['pooled_warm_p95_ms'])]:
        hits,lag,wait,ceiling=[],[],[],[]
        normal=[]
        for vid,mask in masks.items():
            n=len(mask)
            fire=scores[vid]>=tau
            last=np.minimum(24*np.arange(1,len(fire)+1),n)-1
            assert len(last)==(n+23)//24
            finish=-1.
            times=[]
            for frame in last:
                start=max(frame*40.,finish)
                wait.append(start-frame*40.)
                finish=start+cost
                times.append(finish)
            tt=np.array(times)
            if not mask.any():normal.append(bool(fire.any()))
            for a,b in np.flatnonzero(np.diff(np.r_[False,mask>0,False])).reshape(-1,2):
                allowed=(last>=a)&(last<b)&(tt<40*b)
                ceiling.append(bool(allowed.any()))
                det=tt[allowed&fire]
                hits.append(bool(det.size))
                if det.size:lag.append(float(det[0]-40*a))
        assert len(hits)==74
        if cost==0:
            assert sum(hits)=={'qwen':49,'internvl3':50,'internvl25':53}[key.split('__')[0]]
            assert sum(ceiling)==60
        row[label]=dict(service_ms=cost,hits=sum(hits),events=len(hits),reachable=sum(ceiling),
                        recall=100*np.mean(hits),median_hit_delay_ms=float(np.median(lag)),
                        vFAR=100*np.mean(normal),max_wait_ms=max(wait))
    print(key,[(s,x['hits'],x['reachable'],round(x['median_hit_delay_ms'])) for s,x in row.items()])
    out['runs'][key]=row
out['hashes']={f.relative_to(res).as_posix():hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
(res/'revision_20261222/alert_timing.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n',encoding='utf-8')
