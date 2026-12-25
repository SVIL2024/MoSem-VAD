"""Offline three-feature reference implementation.

Run the statistics with replay.py. This separate implementation takes aligned
frozen caches and does not read any test labels. See README.md for the schema.
"""
import argparse
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

def parts(lengths, n):
    lengths=np.asarray(lengths)
    if lengths.ndim!=1 or lengths.dtype.kind not in 'iu' or lengths.sum()!=n or np.any(lengths<=0):
        raise ValueError('Invalid video lengths')
    return np.r_[0,lengths.astype(np.int64).cumsum()]

def design(s,m,lengths):
    """Components [semantic, motion, motion minus softmax(-motion) center]."""
    s,m=np.asarray(s,dtype=float),np.asarray(m,dtype=float)
    starts=parts(lengths,len(m))[:-1]
    if s.shape!=m.shape or s.ndim!=1 or not (np.isfinite(s).all() and np.isfinite(m).all()):
        raise ValueError('Need finite aligned vectors')
    w=np.exp(np.repeat(np.minimum.reduceat(m,starts),lengths)-m)
    center=np.add.reduceat(w*m,starts)/np.add.reduceat(w,starts)
    return np.stack((s,m,m-np.repeat(center,lengths)),axis=1)

def smooth(logits,lengths):
    # Zero padding per recording, including recordings shorter than the kernel.
    k=np.exp(-0.5*(np.arange(-4,5)/.4)**2)
    k/=k.sum()
    ptr=parts(lengths,len(logits))
    return np.concatenate([np.convolve(expit(logits[i:j]),k,mode='full')[4:-4]
                           for i,j in zip(ptr,ptr[1:])])

def fit_three(s,m,lengths,labels):
    y=np.asarray(labels,dtype=float)
    if y.shape!=(len(lengths),) or set(y)!={0.,1.}:
        raise ValueError('Need both normal and anomalous training videos')
    x=design(s,m,lengths)
    normal=np.repeat(y==0,lengths)
    mu=x[normal].mean(axis=0)
    sd=x[normal].std(axis=0).clip(min=1e-6)
    x=(x-mu)/sd
    starts=parts(lengths,len(x))[:-1]
    def obj(theta):
        w=theta[:3]
        logits=x@w+theta[3]
        mx=np.maximum.reduceat(logits,starts)
        ex=np.exp(2*(logits-np.repeat(mx,lengths)))
        sums=np.add.reduceat(ex,starts)
        bags=mx+.5*np.log(sums/lengths)
        loss=(.75*np.mean(np.logaddexp(0,bags)-y*bags)+.25*np.logaddexp(0,logits[normal]).mean()
              +.01*(w@w))
        g=ex*np.repeat(.75*(expit(bags)-y)/(len(y)*sums),lengths)
        g[normal]+=.25*expit(logits[normal])/normal.sum()
        return loss,np.r_[x.T@g+.02*w,g.sum()]
    theta=np.array([1.,.5,.25,-1.5])
    for opts in (dict(maxiter=600,ftol=0.,gtol=1e-8),dict(maxiter=1000,ftol=0.,gtol=1e-9,maxcor=30)):
        result=minimize(obj,theta,method='L-BFGS-B',jac=True,
                        bounds=[(.2,5.),(0.,5.),(0.,3.),(-10.,10.)],options=opts)
        theta=result.x
        if result.success:break
    if not result.success or not np.isfinite(theta).all():
        raise RuntimeError(result.message)
    calibrated=smooth(x@theta[:3]+theta[3],lengths)
    return dict(mu=mu,sd=sd,beta=theta[:3],intercept=theta[3],tau99=np.quantile(calibrated[normal],.99))

def predict_three(fit,s,m,lengths):
    x=(design(s,m,lengths)-fit['mu'])/fit['sd']
    return smooth(x@fit['beta']+fit['intercept'],lengths)

def from_cache(data,device):
    """Four-fold upstream training. The labels below are video-level train labels."""
    import torch
    import torch.nn.functional as F
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
    from mosem_vad.ms_asymlasp import (fit_asym_mil_fp64,ms_bilateral_affinity,
                                       NormalWhitenedPriorGate,build_inner_group_folds)
    def tensor(x):
        return torch.as_tensor(x,dtype=torch.float64,device=device)
    lengths,counts,y=data['lengths'],data['clip_counts'],data['labels']
    if len(lengths)!=len(y) or y.ndim!=1 or set(y)!={0,1}:raise ValueError('Invalid train labels')
    groups=data['groups']
    if len(groups)!=len(y):raise ValueError('Invalid source groups')
    if 'folds' in data:
        ids=data['folds']
        if ids.shape!=y.shape or set(ids)!={0,1,2,3}:raise ValueError('Expected four folds')
        folds=[(np.flatnonzero(ids!=j).tolist(),np.flatnonzero(ids==j).tolist()) for j in range(4)]
    else:
        folds=build_inner_group_folds(groups,y,4)
    if len(folds)!=4: raise ValueError('Four valid source folds are required')
    fold_id=np.full(len(y),-1)
    for j,(tr,val) in enumerate(folds):
        if set(groups[tr]) & set(groups[val]) or set(y[tr])!={0,1}:raise ValueError('Invalid or leaking source fold')
        fold_id[val]=j
    if np.any(fold_id<0):raise ValueError('Incomplete OOF assignment')
    def matrix(k,n):
        x=data[k]
        if x.ndim!=2 or not np.isfinite(x).all() or x.shape[0]!=n:raise ValueError(k)
        return tensor(x)
    bank=F.normalize(matrix('bank',6),dim=-1,eps=1e-12)
    s=matrix('train_sem',int(lengths.sum()))
    m=matrix('train_mot',int(lengths.sum()))
    parts(lengths,len(s))
    if s.shape[1]!=bank.shape[-1]:raise ValueError('Bank dimension')
    def normalize(x):
        return x.mean(0),x.var(0,unbiased=False).clamp_min(1e-8).sqrt()
    ns,nm=normalize(s),normalize(m)
    def project(x,stat,sigma):
        z=((x-stat[0])/stat[1]).clamp(-10.,10.)
        # Pruning removes motion guidance in both the semantic feature and prior paths.
        w=ms_bilateral_affinity(z,None,sigma,.45,causal=False)
        return F.normalize(w@z,dim=-1,eps=1e-6)*(x.shape[-1]**.5),w
    raw=list(s.split(lengths.tolist()))
    us,aff=zip(*(project(v,ns,3.) for v in raw))
    um=[project(v,nm,2.)[0] for v in m.split(lengths.tolist())]
    def head(u,tr,limit=1000):
        fit=fit_asym_mil_fp64(torch.cat([u[i] for i in tr]),lengths[tr].tolist(),y[tr],maxiter=limit,device=device)
        return tensor(fit.w),fit.b
    ids=list(range(len(y)))
    sw,sb=head(us,ids)
    mw,mb=head(um,ids)
    gate=NormalWhitenedPriorGate.fit(raw,[v@sw+sb for v in us],y,bank)
    prior=[gate.prior_z(v,bank,w_mat=w) for v,w in zip(raw,aff)]
    oof=[None]*len(y)
    for tr,val in folds:
        a,b=head(us,tr,500)
        c,d=head(um,tr,500)
        q=torch.quantile(torch.cat([(us[i]@a+b).sigmoid() for i in tr if y[i]==0]),.95)
        inner=NormalWhitenedPriorGate(gate.g_loc,gate.w_white,gate.gp_mu,gate.gp_sd,float(q))
        for i in val:
            raw_score=us[i]@a+b
            oof[i]=(inner.apply_gate(raw_score,prior[i]),raw_score,um[i]@c+d)
    def flat(rows):
        return [torch.cat(v).detach().cpu().numpy() for v in zip(*rows)]
    g,u,mot=flat(oof)
    fitted={k:fit_three(x,mot,lengths,y) for k,x in [('g',g),('u',u)]}
    ts,tm=data['test_sem'],data['test_mot']
    if ts.shape!=(int(counts.sum()),s.shape[1]) or tm.shape!=(len(ts),m.shape[1]):
        raise ValueError('Test feature mismatch')
    if not (np.isfinite(ts).all() and np.isfinite(tm).all()):raise ValueError('Nonfinite test feature')
    ptr=parts(counts,len(ts))
    predictions=[]
    for i,j in zip(ptr,ptr[1:]):
        v=tensor(ts[i:j])
        hv,w=project(v,ns,3.)
        mv,_=project(tensor(tm[i:j]),nm,2.)
        a=hv@sw+sb
        predictions.append((gate.apply_gate(a,gate.prior_z(v,bank,w_mat=w)),a,mv@mw+mb))
    gs,us,ms=flat(predictions)
    out=dict(folds=fold_id,clip_counts=counts,oof_g=g,oof_u=u,oof_mot=mot,test_g=gs,test_u=us,test_mot=ms)
    for key,x in [('g',gs),('u',us)]:
        out['P_'+key]=predict_three(fitted[key],x,ms,counts)
        out.update({key+'_'+name:v for name,v in fitted[key].items()})
    return out

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('cache',type=Path)
    parser.add_argument('destination',type=Path)
    parser.add_argument('--device',default='cpu')
    args=parser.parse_args()
    with np.load(args.cache,allow_pickle=False) as data:
        out=from_cache(data,args.device)
    with args.destination.open('xb') as f: np.savez_compressed(f,**out)
