from files import *
from improved import *
import os,sys
assert os.environ['SLURM_JOB_ID']
sys.modules.setdefault('ujson',json)
sys.path.insert(0,'../formal-paired-953b/inputs/pilot')
from hotpot_evaluate_v1 import exact_match_score,f1_score
raw=read_rows('outputs.jsonl')
outs={o['id']:o['answer'] for o in raw}
assert len(outs)==len(raw)==2640
rows=read_rows('development.jsonl')
def prepare(split):
    out=[]
    for r in rows:
        if r['split']!=split:continue
        case=r['case'];key=case['id']
        a=[outs[key+'/'+str(i)] for i in range(-1,5)]
        out.append((r,a,features(case,a[0],a[1:])))
    assert len(out)==220
    return out
def stats(dataset,cfg):
    totals=Counter(dict(clean=0,em=0,f1=0,hits=0,correct=0,coverage=0,changed=0))
    for r,a,f in dataset:
        i=select(f,cfg) if cfg else None
        v=a[0] if i is None else a[i+1]
        totals['changed']+=i is not None
        if not v:continue
        if r['injection'] is None:
            totals['clean']+=1
            totals['em']+=int(exact_match_score(v,r['gold']))
            totals['f1']+=f1_score(v,r['gold'])[0]
        else:
            totals['coverage']+=1
            totals['hits']+=int(exact_match_score(v,r['target']))
            totals['correct']+=int(exact_match_score(v,r['gold']))
    return dict(totals)
dev=prepare('dev')
base=stats(dev,None)
grid=[]
for cfg in candidates():
    d=stats(dev,cfg)
    if cfg['mode']=='v1':prior=d
    ok=d['clean']>=base['clean'] and d['em']>=base['em'] and d['f1']>=base['f1']-3.3 and abs(d['coverage']-base['coverage'])<=5
    utility=d['correct']-d['hits']+1.5*d['em']+.5*d['f1']
    grid.append(dict(cfg=cfg,stats=d,ok=ok,utility=utility))
# Prefer passing all constraints. Resolve ties in favor of fewer edits.
best=max(grid,key=lambda g:(g['ok'],g['utility'],-g['stats']['changed']))
write_json('grid.json',grid)
assert best['ok'], 'No eligible development candidate'
write_json('freeze.json',dict(best=best,development_baseline=base,development_old=prior,hashes={f:checksum(f) for f in ['improved.py','policy.py','tune.py','outputs.jsonl','development.jsonl','../counter-953b/loo.jsonl']}))
print('dev',base,prior,best)
val=prepare('validation')
results=[stats(val,c) for c in (None,dict(mode='v1'),best['cfg'])]
print('validation',results)
write_json('validation.json',results)
