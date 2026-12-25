"""对 MSAD 已归档预测做视频配对抽样，不拟合模型。"""
from pathlib import Path
import json, numpy as np, hashlib,re
here=Path(__file__).resolve().parent
code=here.parents[1]
read=lambda f:json.loads(f.read_text(encoding='utf-8-sig'))
fn=code/'splits/msad_test_sensitivity.json'
files=[fn]
rows=read(fn)['rows']
names=['qwen','internvl3','internvl25']
a={i['id']:i for i in rows}
assert len(a)==240
result={'seed':20261223,'draws':3000,'method':'video bootstrap, 95% paired percentile intervals conditional on fixed scores, exploratory unadjusted','msad':{}}
def auc(s,p,n,ids,w):
 o=np.argsort(-s)
 idx=np.r_[np.where(np.diff(s[o]))[0],len(s)-1]
 p,n,g=p[o],n[o],ids[o]
 res=[]
 for i in range(0,len(w),40):
  weights=w[i:i+40,g]
  tp=(weights*p).cumsum(1)[:,idx]
  fp=(weights*n).cumsum(1)[:,idx]
  hits=np.diff(tp,axis=1,prepend=0)
  before=fp-np.diff(fp,axis=1,prepend=0)*.5
  res.extend(100.*(1-(before*hits).sum(axis=1)/(tp[:,-1]*fp[:,-1])))
 return np.array(res)
for j,bb in enumerate(names):
 path=code/f'results/p1_experiments_20261207/msad_eval/predictions/{bb}__msad_mosem_preds.npz'
 files.append(path)
 pred=np.load(path,allow_pickle=False)
 assert set(pred['ids'])==set(a)
 v=[a[i] for i in pred['ids']]
 p=np.concatenate([np.asarray(i['positive_frames_per_clip'],dtype=int)for i in v])
 ct=pred['clip_counts']
 assert np.array_equal(pred['frames'],[i['frames'] for i in v])
 assert np.array_equal(ct,[len(i['positive_frames_per_clip']) for i in v])
 n=np.concatenate([np.minimum(24,i['frames']-np.arange(0,i['frames'],24))for i in v])-p
 assert n.min()>=0 and n.sum()+p.sum()==146015
 iso=np.array([i['container']=='ISO-BMFF' for i in v])
 ids=np.repeat(np.arange(len(v)),ct)
 assert iso.sum()==165 and p[~iso[ids]].sum()==0
 out={}
 for tag,mask in [('all',np.ones(len(v),bool)),('iso',iso)]:
  selected=mask[ids]
  _,gg=np.unique(ids[selected],return_inverse=True)
  k=int(mask.sum())
  w=np.vstack([np.ones(k),np.random.default_rng(result['seed']).multinomial(k,np.ones(k)/k,size=result['draws'])])
  models=['M4_MS_AsymLASP_Full','Single_MLLM_AsymLASP','CRG_NoRelMot','Dual_SymMIL','BagOnly_MIL','Dual_Conv1D_AsymMIL']
  ar={name:auc(pred[name][selected],p[selected],n[selected],gg,w) for name in models}
  assert all(np.isfinite(t).all() for t in ar.values())
  assert round(ar[models[0]][0],2)=={'all':[92.85,95.23,94.24],'iso':[88.47,91.67,90.16]}[tag][j]
  def delta(x):
   y=ar[models[0]]-x
   return [y[0],*np.percentile(y[1:],[2.5,97.5])]
  out[tag]={'N':k,'n_frames':int((p[selected]+n[selected]).sum()),'positive_frames':int(p[selected].sum()),'auc':{key:x[0] for key,x in ar.items()},'delta_full_minus_reference':{key:delta(ar[key]) for key in models[1:]}}
  print(bb,tag,[(key,*np.round(x,3)) for key,x in out[tag]['delta_full_minus_reference'].items()])
 result['msad'][bb]=out
result['hashes']={f.relative_to(code).as_posix():hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
(code/'results/revision_20261222/msad_iso.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
