"""Paired fixed-fit analysis with whole-tie ROC and step-AP semantics."""
import argparse, json, csv, tempfile, shutil, subprocess, os
from pathlib import Path
import numpy as np
from scipy.special import logit
from fit import BB,ptr,here
ap=argparse.ArgumentParser()
ap.add_argument('folder',type=Path,nargs='?',default=here/'recomputed')
ap.add_argument('--point',action='store_true')
ap.add_argument('--numpy-only',action='store_true')
cmd=ap.parse_args()
folder=cmd.folder
meta=json.loads((folder/'fits.json').read_text('utf8'))
src=here/'inputs'
B=0 if cmd.point else 5000
stats=[];ci=[];flip=[];tail=[]
def export(name,rows):
    if not rows:return
    with (folder/(name+'.csv')).open('w',encoding='utf8',newline='') as fp:
        tab=csv.DictWriter(fp,fieldnames=list(rows[0]),lineterminator='\n')
        tab.writeheader()
        for r in rows:tab.writerow({k:('%.9f'%v if isinstance(v,(np.floating,float)) else v) for k,v in r.items()})
def brute(s,p,n,m):
    # Remove zero-weight clips before grouping tied scores.
    order=np.argsort(-s)
    order=order[(p+n)[order]>0]
    stops=np.r_[s[order][1:]!=s[order][:-1],True]
    P,N,M=[np.r_[0,x[order].cumsum()[stops]] for x in (p,n,m)]
    dp=np.diff(P);dn=np.diff(N)
    AP=(dp@(P[1:]/(P[1:]+N[1:])))/P[-1]
    AUC=(dn@(P[1:]-.5*dp))/float(P[-1])/N[-1]
    rec=np.interp([.005,.01,.02],N/N[-1],P/P[-1])
    t=np.searchsorted(5*P,4*P[-1])
    m80=(M[t-1]+(M[t]-M[t-1])*(.8*P[-1]-P[t-1])/(P[t]-P[t-1]))/M[-1]
    return 100*np.r_[AP,AUC,rec,m80]
def scan(s,p,n,m,g,W):
    def slow(w):
        u=w[g].astype(np.int64)
        return brute(s,u*p,u*n,u*m)
    assert np.isfinite(s).all()
    if exe is None:return np.array([slow(w) for w in W])
    a=np.argsort(-s)
    blocks=np.stack((g[a],p[a],n[a],m[a],np.r_[s[a][1:]!=s[a][:-1],True]),axis=1).astype(np.uint16)
    y=subprocess.run([str(exe),str(len(W)),str(W.shape[1]),str(len(s))],input=W.tobytes()+blocks.tobytes(),stdout=subprocess.PIPE,check=True)
    out=np.frombuffer(y.stdout,np.float64).reshape(-1,6)
    for i in (0,1,39,1723,B):
        np.testing.assert_allclose(out[i],slow(W[i]),rtol=0,atol=1e-9)
    return out
def family(scope,key,entries):
    if not B or scope=='SH':return
    ds=np.stack([x[2] for x in entries])
    se=ds[:,1:].std(axis=1,ddof=1)
    keep=se>1e-10
    assert np.isfinite(ds).all() and keep.all(),(scope,key,se)
    critical=np.quantile(np.max(abs(ds[:,1:]-ds[:,:1])/se[:,None],axis=0),.95)
    for (b,metric,delta),sd in zip(entries,se):
        ci.append(dict(scope=scope,family=key,backbone=b,metric=metric,n_contrasts=len(entries),draws=B,
                  estimate=delta[0],lo=delta[0]-critical*sd,hi=delta[0]+critical*sd,se=sd,critical=critical))
def operate(s,t,v,W,numerator=None):
    # v is a vector of per-clip video indices.
    flagged=s>=t
    return [100*(W@np.bincount(v,weights=x*flagged,minlength=W.shape[1]))/(W@np.bincount(v,weights=x,minlength=W.shape[1])) for x in numerator]
def local_scores(s,p,n,mixed,L):
    parts=ptr(L);vals=np.zeros(len(L))
    for v in np.flatnonzero(mixed):
        a,c=parts[v:v+2];aidx=np.argsort(-s[a:c])+a
        stop=np.r_[np.diff(s[aidx])!=0,True]
        P,N=[np.r_[0,np.cumsum(x[aidx])[stop]] for x in (p,n)]
        vals[v]=100*np.dot(P[1:]-.5*np.diff(P),np.diff(N))/P[-1]/N[-1]
    return vals
def changes(d,r,p,n,mixed,L):
    parts=ptr(L)
    up=np.zeros(len(L));dn=np.zeros(len(L))
    for v in np.flatnonzero(mixed):
        a,c=parts[v:v+2]
        i,j=np.flatnonzero(p[a:c])+a,np.flatnonzero(n[a:c])+a
        wd=np.sign(d[i,None]-d[j]);wr=np.sign(r[i,None]-r[j])
        assert np.array_equal(wd==0,wr==0)
        wt=p[i,None]*n[j]
        up[v]=wt[wd>wr].sum()*100./wt.sum()
        dn[v]=wt[wd<wr].sum()*100./wt.sum()
    return up,dn
def subset(ds,scope,z,y,keep,transfer=False):
    cm=np.repeat(keep,z['clip_counts'])
    L=z['clip_counts'][keep].astype(int)
    p,n=[z[k][cm].astype(np.int64) for k in ('positive_frames','negative_frames')]
    mixed=(np.add.reduceat(p,ptr(L)[:-1])>0)&(np.add.reduceat(n,ptr(L)[:-1])>0)
    m=n*np.repeat(mixed,L)
    gids,ix=np.unique(z['group'][keep],return_inverse=True)
    K=len(gids);g=np.repeat(ix,L)
    W=np.ones((B+1,K),dtype=np.uint16)
    if B and scope!='SH': W[1:]=np.random.default_rng(20261226).multinomial(K,np.full(K,1/K),size=B)
    else:W=W[:1]
    V=W[:,ix].astype(float)
    denom=V@mixed
    assert np.all(denom>0)
    print(scope,len(L),K,mixed.sum(),p.sum(),n.sum(),flush=True)
    def avg(v):return (V@v)/denom
    systems=[];correction=[];attention=[];transitions=[];gates=[]
    for b in BB:
        mdl=meta[b+'_'+ds]
        scores={'Full':z[b+('_xFull' if transfer else '_D')][cm],'Single':z[b+('_xSingle' if transfer else '_single')][cm]}
        if not transfer:
            scores.update(Attention=y[b+'_att'][cm],Adjusted=y[b+'_adj'][cm])
            if scope=='XD':
                scores.update(Motion=z[b+'_A'][cm])
                scores.update({s:z[b+'_'+s][cm] for s in ['Gate_NoGate','Gate_BankD_Old','Gate_BankD_Asym','Gate_BankG_Old','Gate_BankG_Asym']})
        d={};local={};frozen={}
        for name,s in scores.items():
            use=W[:1] if name in ['Motion','Gate_BankD_Old','Gate_BankD_Asym','Gate_BankG_Old'] else W
            pred=scan(s,p,n,m,g,use) if len(use)>1 else np.array([brute(s,p,n,m)])
            d[name]=dict(zip(['AP','AUC','R05','R1','R2','M80'],pred.T))
            local[name]=local_scores(s,p,n,mixed,L)
            d[name]['Within']=avg(local[name])
            if scope=='XD' and name in ('Full','Single','Motion'):
                a=np.argsort(-s);k=np.searchsorted(n[a].cumsum(),.01*n.sum())
                q=s[a[k]];mask=s>=q
                tail.append(dict(backbone=b,model=name,cutoff=q,total_FP=n[mask].sum(),
                                 mixed_FP=m[mask].sum(),pure_FP=(n-m)[mask].sum(),share=100*m[mask].sum()/n[mask].sum()))
            if not transfer and name in ('Full','Adjusted','Attention'):
                t={'Full':mdl['tau'],'Attention':mdl['tau_att'],'Adjusted':logit(mdl['tau_adj'])}[name]
                indices=operate(s,t,g,W,(p,m,n-m,n))
                frozen[name]=dict(zip(('rec','mix','pure','all'),indices))
                if name=='Adjusted':
                    same=operate(s,logit(mdl['tau']),g,W,(p,m,n-m,n))
                    frozen[name].update(dict(zip(('old_rec','old_mix','old_pure','old_all'),same)))
            rates={k:x[0] for k,x in frozen.get(name,{}).items()}
            stats.append(dict(scope=scope,backbone=b,model=name,videos=len(L),sources=K,mixed=mixed.sum(),
                         **{k:x[0] for k,x in d[name].items()},**{k:rates.get(k,'') for k in ('rec','mix','pure','all','old_rec','old_mix','old_pure','old_all')}))
        prim='AUC' if ds=='ucf' else 'AP'
        for k in ('R05','R1','R2'):
            systems.append((b,k,d['Full'][k]-d['Single'][k]))
        if transfer:continue
        np.testing.assert_allclose(local['Full'],local['Adjusted'],rtol=0,atol=1e-12)
        for k in (prim,'Within','R1'):
            attention.append((b,k,d['Attention'][k]-d['Full'][k]))
        for k in (prim,'R1','M80'):
            correction.append((b,k,d['Adjusted'][k]-d['Full'][k]))
        for k in ('rec','mix','pure'):
            correction.append((b,k,frozen['Adjusted'][k]-frozen['Full'][k]))
        up,dn=changes(scores['Full'],z[b+'_R'][cm],p,n,mixed,L)
        np.testing.assert_allclose(up-dn,local['Full']-local_scores(z[b+'_R'][cm],p,n,mixed,L),atol=1e-9,rtol=0)
        change=dict(correct=avg(up),introduced=avg(dn),net=avg(up-dn),gross=avg(up+dn))
        flip.append(dict(scope=scope,backbone=b,mixed=mixed.sum(),any_flip=np.sum((up+dn)>0),
                         **{k:v[0] for k,v in change.items()}))
        transitions.extend((b,k,change[k]) for k in ('net','gross'))
        if scope=='XD':
            for k in ('AP','Within','R1'):
                gates.append((b,k,d['Gate_BankG_Asym'][k]-d['Gate_NoGate'][k]))
        print(b,'Full vs Single R1 %.3f, Adj vs Full M80 %.3f, Attention diff %.3f'%(systems[-2][2][0],correction[-4][2][0],attention[-3][2][0]),flush=True)
    family(scope,'Full-Single',systems)
    if not transfer:
        family(scope,'Adjusted-Full',correction)
        family(scope,'Attention-Full',attention)
        family(scope,'supervision',transitions)
        if gates:family(scope,'gated-ungated',gates)
def other():
    js=json.loads((src/'layer_scan.json').read_text('utf8'))
    rows=[]
    for i,v in js['layers'].items():
        off,on=v['lin_ftap'],v['lin_gated_lasp']
        assert len(off['seeds_ap'])==len(on['seeds_ap'])==3
        rows.append(dict(layer=int(i),ungated=off['ap'],gated=on['ap'],AP=on['ap']-off['ap'],Within=on['within']-off['within']))
    export('layers',sorted(rows,key=lambda r:r['layer']))
    z=np.load(src/'msad.npz')
    n=z['clip_counts'];lengths=np.repeat(24,n.sum())
    lengths[n.cumsum()-1]=z['frames']-24*(n-1)
    assert 0<min(lengths)<=max(lengths)<=24 and np.all(lengths>=z['pos'])
    iso=np.repeat(z['iso'],n)
    assert z['iso'].sum()==165 and n.size==240 and z['pos'][~iso].sum()==0
    out=[]
    for name,keep in [('all',np.ones(len(iso),bool)),('MP4',iso)]:
        p=z['pos'][keep];neg=lengths[keep]-p
        for arm in ['container']+[b+'_'+t for b in BB for t in ['Single','Full']]:
            s=iso[keep].astype(float) if arm=='container' else z[arm][keep]
            score=brute(s,p,neg,neg)
            out.append(dict(scope=name,model=arm,auc=score[1],ap=score[0],pos=p.sum(),normal=neg.sum()))
    export('msad',out)
with tempfile.TemporaryDirectory() as tmp:
    exe=None
    if B and shutil.which('g++') and not cmd.numpy_only:
        exe=Path(tmp)/('scan.exe' if os.name=='nt' else 'scan')
        subprocess.run(['g++','-std=c++11','-O3',str(here/'scan.cpp'),'-o',str(exe)]+(['-static'] if os.name=='nt' else []),check=True)
    for ds in ('xd','ucf','sh'):
        z=dict(np.load(src/(ds+'.npz'),allow_pickle=False))
        y=dict(np.load(folder/(ds+'_preds.npz'),allow_pickle=False))
        keep=np.ones(len(z['clip_counts']),bool)
        subset(ds,ds.upper(),z,y,keep)
        if ds=='xd':
            subset(ds,'XD267',z,y,~z['seen'])
            subset(ds,'XD533',z,y,z['seen'])
        if ds!='sh':subset(ds,'UCFtoXD' if ds=='xd' else 'XDtoUCF',z,y,keep,True)
        for key,data in [('points',stats),('intervals',ci),('movement',flip),('tail',tail)]:export(key,data)
    other()
    print('Done',len(stats),len(ci),len(flip),flush=True)
