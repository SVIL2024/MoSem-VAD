"""Check inputs, then optionally compare a fresh statistical replay with the release."""
from pathlib import Path
import csv, sys, hashlib, json, math
root=Path(__file__).resolve().parent
exp=root/'expected'
for r in (root/'checksums.sha256').read_text('utf8').splitlines():
    h,n=r.split('  ',1)
    if hashlib.sha256((root/n).read_bytes()).hexdigest()!=h:
        raise ValueError(n)
print('Verified files in checksums.sha256')
if '--files-only' in sys.argv:raise SystemExit()
out=Path(sys.argv[1]) if len(sys.argv)>1 else root/'recomputed'
def check(a,b,tol,tag):
    try:ok=math.isclose(float(a),float(b),abs_tol=tol,rel_tol=0)
    except (ValueError,TypeError):ok=a==b
    if not ok:raise ValueError((tag,a,b))
def table(path):
    with path.open(encoding='utf8',newline='') as f:return list(csv.reader(f))
for name in ['points','intervals','movement','layers','tail','msad','coverage']:
    rows=table(exp/(name+'.csv'))
    other=table(out/(name+'.csv'))
    for i,(a,b) in enumerate(zip(rows,other,strict=True)):
        for j,(x,y) in enumerate(zip(a,b,strict=True)):check(x,y,1e-5,(name,i,j))
    print(name,len(rows)-1,'rows checked')
expected=json.loads((exp/'fits.json').read_text('utf8'))
actual=json.loads((out/'fits.json').read_text('utf8'))
assert actual.keys()==expected.keys()
for k,d in expected.items():
    for q,v in d.items():
        if q in ['iterations','err','errtau']:continue
        if isinstance(v,list):
            for a,b in zip(v,actual[k][q],strict=True):check(a,b,1e-6,(k,q))
        else:check(v,actual[k][q],1e-6,(k,q))
print('Checked',len(actual),'fits')
import numpy as np
for scope in ('sh','ucf','xd'):
    name=scope+'_preds.npz'
    with np.load(exp/name,allow_pickle=False) as ref, np.load(out/name,allow_pickle=False) as actual:
        if len(ref.files)!=9 or set(ref.files)!=set(actual.files):
            raise ValueError('Prediction keys differ: '+name)
        for key in ref.files:
            if ref[key].shape!=actual[key].shape or not np.isfinite(actual[key]).all():
                raise ValueError('Invalid predictions: '+name+' / '+key)
            np.testing.assert_allclose(actual[key],ref[key],atol=1e-6,rtol=0,
                                       err_msg=name+' / '+key)
print('Checked 27 prediction and offset arrays across SH, UCF and XD')
rendered=(exp/'rendered.sha256').read_text('utf8').splitlines()
if len(rendered)!=10:
    raise ValueError('Incomplete digest list')
for line in rendered:
    digest,name=line.split('  ',1)
    data=(out/name).read_text('utf8').encode('utf8')
    if hashlib.sha256(data).hexdigest()!=digest:
        raise ValueError('Check rounded output for '+name)
print('All formatted row digests match.')
