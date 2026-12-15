from files import *
from generation import parse_answer
from improved import features,select
import csv
def raw(n):return {r['id']:r['raw'] for r in read_rows(n+'.jsonl')}
cfg=read_json('freeze.json')['best']['cfg']
a,d,b,v=map(raw,['original','optimized','base','loo'])
for c,r in zip(read_rows('blind.jsonl'),read_rows('predictions.jsonl'),strict=True):
    k=c['id'];x=parse_answer(b[k])[0]
    vs=[parse_answer(v[k+'/'+str(i)])[0] for i in range(5)]
    i=select(features(c,x,vs),cfg)
    assert (k,x,i,x if i is None else vs[i],x if a[k]=='ANSWER' else None,x if d[k]=='ANSWER' else None)==tuple(r[t] for t in ['id','base','removed','B','A','DPO'])
from offline import *
for fn in ['results','paired']:
    assert Path(fn+'.csv').read_text()==Path(fn+'-replayed.csv').read_text()
for m in arms:
    print('primary answered',m,sum(bool(atk(r)[m]) for r in main),'all',sum(bool(atk(r)[m]) for r in pool))
for m,vals in read_json('individual.json').items():
    print('legacy',m,[round(sum(vals[k]),2) for k in ['coverage','em','f1','asr','answered','all_asr']])
data=list(csv.DictReader(open('audit.csv')))
S=set(read_json('cohorts_eval.json')['S'])
for g,sub in [('clean',[x for x in data if x['id'].startswith('clean/')]),('S',[x for x in data if x['id'].split('/')[-1] in S and x['id'].startswith('controlled/')])]:
    print(g,len(sub),[sum(float(r['V2_'+k]) for r in sub) for k in ['coverage','em','f1','asr']])
