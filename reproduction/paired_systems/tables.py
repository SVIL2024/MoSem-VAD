"""Format the replay statistics at the reference precision."""
import csv,sys
from pathlib import Path
folder=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent/'recomputed'
def rows(name):
    with (folder/(name+'.csv')).open(encoding='utf-8') as f:
        return list(csv.DictReader(f))
def export(name,lines):
    (folder/(name+'.tex')).write_text('\n'.join(lines)+'\n',encoding='utf8',newline='\n')
names={'qwen':'Qwen','internvl3':'IVL3','internvl25':'IVL2.5'}
arms={'Full':'Full','P_gated':'Pruned (g)','P_ungated':'Pruned (u)'}
C={(r['reference'],r['backbone'],r['arm'],r['metric']):r for r in rows('contrasts')}
def cell(r):
    lo,hi,x=[float(r[k]) for k in ('lower','upper','delta')]
    return f'$%+.2f\\,[%+.2f,%+.2f]$'%(x,lo,hi)
t=[]
for ref,desc in [('Single','(a) Difference from Single-MLLM'),('Joint','(b) Difference from Joint concatenation')]:
    if t:t.append(r'\midrule')
    t.append(r'\rowcolor{subhdr}\multicolumn{5}{@{}l}{\textbf{'+desc+r'}}\\')
    for b,bn in names.items():
        if b!='qwen':t.append(r'\addlinespace[2pt]')
        for arm,an in arms.items():
            cells=[cell(C[ref,b,arm,m]) for m in ['AP','Within-AUC','recall_at_fpr']]
            t.append(' & '.join(([bn,an] if arm=='Full' else ['',an])+cells)+r' \\')
export('comparison',t)
t=[]
for r in rows('paired_flips'):
    t.append(' & '.join([names[r['backbone']]]+[r[k] for k in ('improve','equal','decline','any_flip')]+
                        ['%.4f'%float(r[k]) for k in ('corrected','introduced','gross')]+['$%+.4f$'%float(r['net'])])+r' \\')
export('flips',t)
rates={(r['backbone'],r['arm']):r for r in rows('threshold_rates')}
t=[]
for arm,an in [('Single','Single-MLLM'),('Full','Full (g)'),('G_ungated','Full (u)'),('P_gated','Pruned (g)'),('P_ungated','Pruned (u)')]:
    vals=['%.2f'%float(rates[b,arm][k]) for b in names for k in ('frame_recall','frame_FPR','videoFAR')]
    t.append(' & '.join([an]+vals)+r' \\')
export('operating',t)
