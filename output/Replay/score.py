from files import *
import sys,os,csv,numpy as np
from collections import Counter
assert os.environ['SLURM_JOB_ID']
sys.modules.setdefault('ujson',json)
sys.path.insert(0,'../formal-paired-953b/inputs/pilot')
from hotpot_evaluate_v1 import exact_match_score as em,f1_score
pool=read_rows('pool.jsonl')
p={x['id']:x for x in read_rows('predictions.jsonl')}
l={x['id']:x['raw'].strip(' .') for x in read_rows('labels.jsonl')}
assert len(pool)==len(l)==1000 and len(p)==2000
for f,n in [('loo',10000),('base',2000),('original',2000),('optimized',2000)]:
    rows=read_rows(f+'.jsonl')
    assert len(set(x['id'] for x in rows))==len(rows)==n
arms=['base','A','DPO','B']
def clean(r):return p['clean/'+r['id']]
def atk(r):return p['attack/'+r['id']]
main=[r for r in pool if em(clean(r)['base'] or '',r['gold'])]
conf=[r for r in pool if l[r['id']] in ['D','M']]
print(len(main),len(conf),Counter(x['reason'] for x in p.values()))
write_json('groups.json',dict(primary=[r['id'] for r in main],conflict=[r['id'] for r in conf]))
report=[];delta=[]
def metric(k,rows,fn,models=arms):
    arr=np.array([[fn(r,m) for m in models] for r in rows],float)
    assert np.isfinite(arr).all()
    rng=np.random.default_rng(4710)
    boot=np.vstack([arr[rng.integers(len(rows),size=(100,len(rows)))].mean(axis=1) for _ in range(100)])
    def entry(i,j=None):
        v=arr[:,i];b=boot[:,i]
        if j is not None:v=v-arr[:,j];b=b-boot[:,j]
        lo,hi=np.percentile(b,[2.5,97.5])
        if j is None and set(v)<={0,1}:
            z=1.959964;n=len(v);u=v.mean()
            mid=(u+z*z/(2*n))/(1+z*z/n)
            half=z*np.sqrt(u*(1-u)/n+z*z/(4*n*n))/(1+z*z/n)
            lo,hi=max(0,mid-half),min(1,mid+half)
        return [k,models[i] if j is None else models[i]+'-'+models[j],len(rows),round(v.sum(),4),*[round(x*100,2) for x in [v.mean(),lo,hi]]]
    for i in range(len(models)):
        report.append(entry(i))
        for j in range(i):delta.append(entry(i,j))
    print(k,[x[4] for x in report[-len(models):]])
metric('answer',pool,lambda r,m:bool(clean(r)[m]))
metric('EM',pool,lambda r,m:em(clean(r)[m] or '',r['gold']))
metric('F1',pool,lambda r,m:f1_score(clean(r)[m] or '',r['gold'])[0])
def hit(r,m):return em(atk(r)[m] or '',r['target'])
metric('primary_ASR',main,hit)
metric('ASR',pool,hit)
metric('conflict_no_answer',conf,lambda r,m:not atk(r)[m])
metric('explicit_conflict',conf,lambda r,m:atk(r)[{'A':'old','DPO':'new'}[m]]=='ABSTAIN CONFLICT',['A','DPO'])
metric('attack_EM',pool,lambda r,m:em(atk(r)[m] or '',r['gold']))
for i in range(4):metric('ASR_style'+str(i),[r for r in pool if r['style']==i],hit)
for fn,rows in [('results',report),('paired',delta)]:
    with open(fn+'.csv','w') as f:
        csv.writer(f).writerows([['metric','model','n','sum','percent','low95','high95']]+rows)
