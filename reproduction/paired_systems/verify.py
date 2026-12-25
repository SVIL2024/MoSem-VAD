"""Validate the data handoff and, optionally, an independent numeric replay."""
from pathlib import Path
import numpy as np, csv, json, argparse, hashlib
root=Path(__file__).resolve().parent
ap=argparse.ArgumentParser()
ap.add_argument('--recomputed',type=Path,help='Folder written by replay.py and tables.py')
args=ap.parse_args()
src=root/'inputs'
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
manifest=root/'SHA256SUMS'
if not __debug__:raise RuntimeError('Run with assertions enabled')
if not manifest.is_file():raise FileNotFoundError(manifest)
files=set()
for line in manifest.read_text('utf8').splitlines():
    digest,name=line.split('  ',1)
    if sha(root/name)!=digest:raise ValueError('Checksum mismatch: '+name)
    files.add(name)
for folder in ('inputs','expected'):
    for path in (root/folder).iterdir():
        if path.is_file() and path.relative_to(root).as_posix() not in files:
            raise ValueError('Unlisted data file: '+path.name)
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
for f,h in json.loads((src/'sources.json').read_text('utf8')).items():
    if (src/Path(f).name).is_file():assert sha(src/Path(f).name)==h
pts={(r['backbone'],r['arm']):r for r in read(src/'exp1_exp3_point_scores.csv') if r['scope']=='xd'}
cats=json.loads((src/'xd_6class_summary.json').read_text('utf8'))['backbones']
err=[]
for b,group in cats.items():
    for arm,row in group['aggregate'].items():
        for c,k in [('ap','pooled_ap'),('within_auc','within_auc'),('rec_1pct','rec_at_1fpr')]:
            err.append(abs(row[c]-float(pts[b,arm][k])))
assert len(err)==63 and max(err)<1e-9
for family,size in [('exp1_pooled',27),('exp3_pooled',30),('exp3_within',60),('exp3_fpr',105)]:
    data=[r for r in read(src/(family+'_50k.csv')) if r['scope']=='xd']
    assert len(data)==size and all(int(r['valid_draws'])==50000 and int(r['family_size'])==size for r in data)
expected=root/'expected'
def contrasts(name):
    rows=read(expected/name)
    indexed={(r['backbone'],r['reference'],r['metric'],r['arm']):r for r in rows}
    assert len(indexed)==len(rows)==54
    return indexed
new_ci=contrasts('contrasts.csv')
old_ci=contrasts('projection_sensitivity.csv')
assert sum(r['method']=='projected' for r in old_ci.values())==36
assert new_ci.keys()==old_ci.keys()
changed=0
def excludes_zero(row):
    return float(row['lower'])>0 or float(row['upper'])<0
for key,row in new_ci.items():
    old=old_ci[key]
    assert row['method']=='paired' and float(row['se'])>0
    delta,critical,se=map(float,(row['delta'],row['critical'],row['se']))
    assert abs(critical-3.118800791)<1e-8 and abs(delta-float(old['delta']))<1e-7
    np.testing.assert_allclose([float(row['lower']),float(row['upper'])],
                               [delta-critical*se,delta+critical*se],rtol=0,atol=1e-8)
    changed+=int(excludes_zero(row)!=excludes_zero(old))
    assert not excludes_zero(old) or excludes_zero(row)
    if key[0]=='internvl3':assert not excludes_zero(row)
assert changed==5
assert all(r['source']=='replayed' for r in read(expected/'threshold_rates.csv'))
assert len(read(expected/'threshold_rates.csv'))==15
assert len(read(expected/'video_counts.csv'))==1500
if args.recomputed:
    for p in sorted(expected.glob('*.csv')):
        ref=read(p)
        new=read(args.recomputed/p.name)
        assert len(ref)==len(new)
        for r,s in zip(ref,new):
            assert r.keys()==s.keys()
            for k in r:
                if r[k]!=s[k]:
                    np.testing.assert_allclose(float(r[k]),float(s[k]),rtol=0,atol=1e-7)
    rendered=(expected/'rendered.sha256').read_text('utf8').splitlines()
    assert len(rendered)==3
    for line in rendered:
        digest,name=line.split('  ',1)
        data=(args.recomputed/name).read_text('utf8').encode('utf8')
        if hashlib.sha256(data).hexdigest()!=digest:
            raise ValueError('Rounded output differs: '+name)
    print('Independent replay matches the CSV cells and all formatted row digests.')
print('Verified all compact inputs, 63 category aggregates, four archived family sizes, 54 paired intervals and 15 replayed operating points.')
