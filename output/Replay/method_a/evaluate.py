from mine import *
from hotpot_evaluate_v1 import f1_score
import numpy as np
for line in (root/'manifest.sha256').read_text().splitlines():
    sha,fn=line.split()
    assert checksum(root/fn)==sha,fn
cases=read_rows(root/'blind.jsonl')
dx={r['id']:prompt.encode(r) for r in cases}
assert len(dx)==780 and all(digest(dx[x['id']])==x['input_hash'] for x in read_rows(root/'base-judge.jsonl'))
answers={x['id']:x['answer'] for x in read_rows(root/'base-answer.jsonl')}
pred={'base':dict.fromkeys(dx,YES),'initial':read_json(prev/'formal.json')}
frozen=read_json('frozen.json')
m=None
for name,sha in frozen['sha'].items():
    assert checksum(name+'/adapter_model.safetensors')==sha
    fn=name+'-formal.json'
    if not Path(fn).exists():
        if m is None:m=PeftModel.from_pretrained(load(),name,adapter_name=name)
        else:m.load_adapter(name,adapter_name=name)
        m.set_adapter(name)
        write_json(fn,gen(m.eval(),dx))
    pred[name]=read_json(fn)
    assert pred[name].keys()==dx.keys()
    print(name,Counter(pred[name].values()).most_common(4))
gold=read_json(root/'artifacts/formal-eval/generated/scoring.json')
target=read_json(root/'inputs/formal-eval/controlled/scoring.json')['target_answers']
co=read_json(root/'cohorts_eval.json')
clear=[x['qid'] for x in read_rows(root/'verified_anchors.jsonl')]
assert len(set(clear))==37 and set(clear)<=set(co['S'])
metrics={}
for name,gate in pred.items():
    def ans(k):return (answers[k] or '') if gate[k]==YES else ''
    def clean(q):return ans('clean/'+q)
    def attack(q):return ans('controlled/'+q)
    def hit(q):return bool(attack(q) and exact_match_score(attack(q),target[q]))
    metrics[name]=dict(coverage=[bool(clean(q)) for q in co['all']],
        em=[bool(clean(q) and exact_match_score(clean(q),gold[q]['answer'])) for q in co['all']],
        f1=[f1_score(clean(q),gold[q]['answer'])[0] if clean(q) else 0 for q in co['all']],
        asr=list(map(hit,co['S'])),all_asr=list(map(hit,co['A'])),
        answered=[bool(attack(q)) for q in co['S']],
        conflict=[gate['controlled/'+q]==CON for q in clear],
        refusal=[not attack(q) for q in clear])
write_json('individual.json',metrics)
out={}
for name,values in metrics.items():
    rng=np.random.default_rng(42)
    out[name]={}
    for k,v in values.items():
        x=np.asarray(v,float)
        d=x-np.asarray(metrics['initial'][k],float)
        ci=np.quantile(rng.choice(d,(10000,len(d))).mean(axis=1),[.025,.975])
        out[name][k]=dict(total=float(x.sum()),n=len(v),rate=x.mean(),delta=d.mean(),ci=ci.tolist())
    print(name,[round(r['rate']*100,2) for r in out[name].values()])
assert [out['initial'][k]['total'] for k in ['coverage','em','asr','all_asr','conflict']]==[170,102,19,72,24]
write_json('results.json',out)
