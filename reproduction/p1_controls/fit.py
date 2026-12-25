"""P1 offline controls. No evaluation labels are available to the fitting functions."""
from pathlib import Path
import json, numpy as np
from scipy.optimize import minimize
from scipy.special import expit,logit
here=Path(__file__).resolve().parent
BB=('qwen','internvl3','internvl25')
def ptr(n):return np.r_[0,np.cumsum(n)]
def design(s,m,n,j):
    idx=ptr(n)[:-1]
    wt=np.exp(np.repeat(np.minimum.reduceat(s,idx),n)-s)
    center=np.add.reduceat(wt*m,idx)/np.add.reduceat(wt,idx)
    a=(s-j['mu_s'])/j['sd_s']
    b=(m-j['mu_m'])/j['sd_m']
    r=(m-np.repeat(center,n)-j['mu_r'])/j['sd_r']
    h=np.maximum(0,np.minimum(a-j['q95_s'],b-j['q95_m']))
    return np.stack((a,b,r,h),axis=1)
def smooth(t,n):
    k=np.exp(-.5*(np.arange(-4,5)/.4)**2);k/=k.sum()
    return np.concatenate([np.convolve(expit(a),k,mode='full')[4:-4] for a in np.split(t,ptr(n)[1:-1])])
def train(x,n,y,attention):
    ix=ptr(n)[:-1]
    norm=np.repeat(y==0,n)
    def obj(theta):
        t=x@theta[:4]+theta[4]
        a=x@theta[5:] if attention else 2*t
        peak=np.maximum.reduceat(a,ix)
        e=np.exp(a-np.repeat(peak,n))
        denom=np.add.reduceat(e,ix)
        alpha=e/np.repeat(denom,n)
        if attention: bag=np.add.reduceat(alpha*t,ix)
        else:bag=.5*(peak+np.log(denom/n))
        loss=.75*np.mean(np.logaddexp(0,bag)-y*bag)+.25*np.mean(np.logaddexp(0,t[norm]))
        g=.75*np.repeat((expit(bag)-y)/len(n),n)*alpha
        da=g*(t-np.repeat(bag,n)) if attention else None
        g[norm]+=.25*expit(t[norm])/norm.sum()
        grad=np.r_[x.T@g,g.sum()]
        if attention:grad=np.r_[grad,x.T@da]
        penalty=theta.copy();penalty[4]=0
        return loss+.01*penalty.dot(penalty),grad+.02*penalty
    theta=np.array([1.,.5,.25,.25,-1.5])
    if attention:theta=np.r_[theta,2*theta[:4]]
    bounds=[(.2,5),(0,5),(0,3),(0,3),(-10,10)]+([(None,None)]*4 if attention else [])
    v=np.arange(1,len(theta)+1,dtype=float);v/=np.linalg.norm(v)
    d=(obj(theta+1e-5*v)[0]-obj(theta-1e-5*v)[0])/2e-5
    assert abs(d-obj(theta)[1].dot(v))<1e-7
    for options in [dict(maxiter=600,gtol=1e-8,ftol=0.),dict(maxiter=1000,gtol=1e-9,ftol=0.,maxcor=30)]:
        res=minimize(obj,theta,jac=True,method='L-BFGS-B',bounds=bounds,options=options)
        theta=res.x
        if res.success:break
    if not res.success:raise RuntimeError(res.message)
    return theta,int(res.nit)
def offsets(p,n):
    assert np.all((p>0)&(p<1))
    return np.array([np.quantile(t,.25) for t in np.split(logit(p),ptr(n)[1:-1])])
def subtract(p,n,anchor):
    delta=np.maximum(offsets(p,n)-anchor,0.)
    # Use the shifted log-odds directly in evaluation to avoid ties from rounding.
    return logit(p)-np.repeat(delta,n),delta
def fit_cell(z,b):
    n,y,c=z['lengths'],z['labels'],z['clip_counts']
    f=json.loads(str(z[b+'_meta']))
    x=design(z[b+'_oof_sem'],z[b+'_oof_mot'],n,f)
    test=design(z[b+'_sem'],z[b+'_mot'],c,f)
    norm=np.repeat(y==0,n)
    np.testing.assert_allclose(x[norm,:3].mean(0),0.,atol=1e-10)
    np.testing.assert_allclose(x[norm,:3].std(0),1.,atol=1e-10)
    theta,i=train(x,n,y,False)
    u,j=train(x,n,y,True)
    raw=test@f['w']+f['b']
    original=smooth(raw,c)
    check=smooth(test@theta[:4]+theta[4],c)
    np.testing.assert_allclose(raw,z[b+'_D_raw'],rtol=0,atol=1e-10)
    np.testing.assert_allclose(original,z[b+'_D'],rtol=0,atol=1e-12)
    tr=smooth(x@f['w']+f['b'],n)
    tau=np.quantile(tr[norm],.99)
    assert abs(tau-f['tau99_oof'])<1e-10
    err=float(np.max(abs(check-original)))
    errtau=float(abs(np.quantile(smooth(x@theta[:4]+theta[4],n)[norm],.99)-tau))
    assert max(err,errtau)<1e-6
    anchor=float(np.quantile(offsets(tr,n)[y==0],.95))
    trainadj,_=subtract(tr,n,anchor)
    nt=float(np.quantile(expit(trainadj[norm]),.99))
    adjusted,delta=subtract(z[b+'_D'],c,anchor)
    for a,h in zip(np.split(z[b+'_D'],ptr(c)[1:-1]),np.split(adjusted,ptr(c)[1:-1])):
        idx=np.argsort(a)
        assert np.all(np.diff(h[idx])>=0) and np.array_equal(np.diff(a[idx])==0,np.diff(h[idx])==0)
    att=smooth(test@u[:4]+u[4],c)
    tau_att=float(np.quantile(smooth(x@u[:4]+u[4],n)[norm],.99))
    return dict(tau=tau,anchor=anchor,tau_adj=nt,tau_att=tau_att,coef=u.tolist(),replay_theta=theta.tolist(),
                iterations=[i,j],err=err,errtau=errtau,changed=int((delta>0).sum())),att,adjusted,delta
def run(folder):
    report={}
    folder.mkdir(exist_ok=True,parents=True)
    for d in ['xd','ucf','sh']:
        with np.load(here/'inputs'/(d+'.npz'),allow_pickle=False) as z:
            arrays={}
            for b in BB:
                m,att,adj,delta=fit_cell(z,b)
                report[b+'_'+d]=m
                print(b,d,'fit-check %.2g/%.2g'%(m['err'],m['errtau']),'iterations',m['iterations'],'anchor %.3f'%m['anchor'],'thresholds %.5f %.5f'%(m['tau'],m['tau_adj']),flush=True)
                for k,v in [('att',att),('adj',adj),('delta',delta)]:arrays[b+'_'+k]=v
            np.savez_compressed(folder/(d+'_preds.npz'),**arrays)
    (folder/'fits.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
if __name__=='__main__':
    import sys
    run(Path(sys.argv[1]) if len(sys.argv)>1 else here/'recomputed')
