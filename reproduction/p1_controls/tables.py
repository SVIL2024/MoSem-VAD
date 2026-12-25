"""Format the replay statistics at the reference precision."""
from pathlib import Path
import csv, json, sys
folder=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent/'recomputed'
def get(k):
    with (folder/(k+'.csv')).open(encoding='utf8') as f:return list(csv.DictReader(f))
def by(k,*cols):
    items=get(k)
    a={tuple(r[c] for c in cols):r for r in items}
    assert len(a)==len(items)
    return a
p=by('points','scope','backbone','model')
d=by('intervals','scope','family','backbone','metric')
m=by('movement','scope','backbone')
fits=json.loads((folder/'fits.json').read_text('utf8'))
bk={'qwen':'Qwen','internvl3':'IVL3','internvl25':'IVL2.5'}
scopes={'XD':'XD-800','XD267':'XD-267','XD533':'XD-533','UCF':'UCF-290','SH':'SH-196',
        'UCFtoXD':r'UCF$\to$XD','XDtoUCF':r'XD$\to$UCF'}
parts={}
def line(name,*cells):
    parts.setdefault(name,[]).append(' & '.join(map(str,cells))+r' \\')
def rule(name):
    if name in parts:parts[name].append(r'\midrule')
def fmt(x,n=2,sign=False):
    v=float(x)
    if abs(v)<.5*10**(-n):return f'{0:.{n}f}'
    return f'{v:+.{n}f}' if sign else f'{v:.{n}f}'
def value(r,k,n=2):return fmt(r[k],n)
def dif(a,b,k,n=2):return fmt(float(a[k])-float(b[k]),n,True)
def interval(key,k,n=2,sign=True):
    if key[0]=='SH':
        if key[1]=='supervision':return '$'+fmt(m[key[0],key[2]][k],n,sign)+'$'
        a,b=key[1].split('-')
        return '$'+dif(p[key[0],key[2],a],p[key[0],key[2],b],k,n)+'$'
    t=d[key+(k,)]
    return '$'+fmt(t['estimate'],n,sign)+r'\,['+fmt(t['lo'],n,sign)+','+fmt(t['hi'],n,sign)+']$'
def slash(r,ks,n=2):return '/'.join(value(r,k,n) for k in ks)
def two(r,s,k,n=2):return value(r,k,n)+' / '+value(s,k,n)
layers=get('layers')
assert [int(r['layer']) for r in layers]==list(range(28))
for i in range(14):
    cells=[]
    for j in [i,i+14]:
        r=layers[j]
        cells.extend([r'\textbf{'+str(j)+'}' if j in (3,10,17,24) else str(j),
            value(r,'ungated'),value(r,'gated'),'$'+fmt(r['AP'],2,True)+'$','$'+fmt(r['Within'],2,True)+'$'])
    line('layers',*cells)
for b,name in bk.items():
    line('gate',name,*[slash(p['XD',b,'Gate_'+k],('AP','Within','R1')) for k in ('NoGate','BankD_Old','BankD_Asym','BankG_Old','BankG_Asym')])
    line('gateCI',name,*[interval(('XD','gated-ungated',b),k) for k in ('AP','Within','R1')])
for scope,lab in scopes.items():
    sections=['systems'] if 'to' in scope else ['systems','movement','attention','adj','operating']
    for key in sections:rule(key)
    for b,label in bk.items():
        tag=(lab if b=='qwen' else '',label)
        F=p[scope,b,'Full']; S=p[scope,b,'Single']
        line('systems',*tag,value(S,'R1'),value(F,'R1'),*[interval((scope,'Full-Single',b),k) for k in ('R05','R1','R2')])
        if 'to' in scope:continue
        r=m[scope,b]
        line('movement',*tag,r['any_flip']+'/'+r['mixed'],value(r,'correct',3),value(r,'introduced',3),
             interval((scope,'supervision',b),'gross',3,False),interval((scope,'supervision',b),'net',3))
        A=p[scope,b,'Attention']; C=p[scope,b,'Adjusted']
        prim='AUC' if scope=='UCF' else 'AP'
        line('attention',*tag,two(F,A,prim),two(F,A,'Within'),two(F,A,'R1'),*[interval((scope,'Attention-Full',b),k,3 if k in (prim,'Within') else 2) for k in (prim,'Within','R1')])
        line('adj',*tag,two(F,C,'M80'),*[interval((scope,'Adjusted-Full',b),k) for k in ('M80',prim,'R1')])
        line('operating',*tag,*[interval((scope,'Adjusted-Full',b),k) for k in ('rec','mix','pure')])
        if scope in ('XD','UCF','SH'):
            if b=='qwen':
                rule('params');rule('raw')
            z=fits[b+'_'+scope.lower()]
            line('params',*tag,z['iterations'][1],*[fmt(v,3) for v in z['coef']],fmt(z['tau_att'],5))
            line('raw',*tag,z['changed'],fmt(z['anchor'],3),fmt(z['tau'],5),fmt(z['tau_adj'],5),
                 slash(F,('rec','mix','pure')),slash(C,('old_rec','old_mix','old_pure')),slash(C,('rec','mix','pure')))
for k,rows in parts.items():
    body='\n'.join(rows)+'\n'
    (folder/(k+'_rows.tex')).write_text(body,encoding='utf8',newline='\n')
    print(k,len(rows))

# Post hoc exposure counts. This descriptive check changes no fit or interval.
import numpy as np
with np.load(Path(__file__).resolve().parent/'inputs'/'xd.npz',allow_pickle=False) as z:
    start=np.r_[0,z['clip_counts'].cumsum()[:-1]]
    a,n=[np.add.reduceat(z[k],start) for k in ('positive_frames','negative_frames')]
mixed=(a>0)&(n>0)
assert mixed.sum()==500 and (a[~mixed]==0).all()
with np.load(folder/'xd_preds.npz',allow_pickle=False) as u, (folder/'coverage.csv').open('w',encoding='utf8',newline='') as f:
    writer=csv.writer(f,lineterminator='\n')
    writer.writerow(['backbone','changed_mixed','changed_pure','shifted_positives','shifted_mixed_negatives',
                     'pct_of_all_positives','pct_of_mixed_negatives','median_prevalence_changed','median_prevalence_unchanged'])
    for b in bk:
        c=u[b+'_delta']>0
        assert c.sum()==fits[b+'_xd']['changed']
        prevalence=a/(a+n)
        writer.writerow([b,(c&mixed).sum(),(c&~mixed).sum(),a[c].sum(),n[c&mixed].sum(),
            *['%.9f'%(100*t) for t in [a[c].sum()/a.sum(),n[c&mixed].sum()/n[mixed].sum(),
                                      np.median(prevalence[c&mixed]),np.median(prevalence[~c&mixed])]]])
