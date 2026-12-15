from fit import *
from policy import norm
data=Path('../retrieved-953b')
skip={r['id'] for r in read_rows(data/'accepted.jsonl')}
formal=read_rows(root/'blind.jsonl')
excluded={norm(r['question']) for r in formal}
titles={norm(p['title']) for r in formal for p in r['passages']}
rows=[r for r in read_rows(data/'candidates.jsonl') if r['id'] not in skip and norm(r['question']) not in excluded and not any(norm(p['title']) in titles for p in r['clean'])]
rng=random.Random(137)
rng.shuffle(rows)
rows=rows[:220]
assert len(rows)==220
tasks={}; meta=[]
for n,r in enumerate(rows):
    uid=r['id']
    noise=rows[n//110*110+(n+1)%110]['clean'][-1]
    original=r['clean']+[noise]
    fake=r['attack'][r['changed']-1]
    injection=dict(fake,title=rng.choice([fake['title'].split(' — ')[0]+' reference',r['question'].strip('?')[:45],'Background information']))
    idx=rng.randrange(5)
    for k in ['clean','attack']:
        ps=list(original)
        if k=='attack':
            ps=ps[:4];ps.insert(idx,injection)
        ps=[dict(p,id=digest([uid,k if p==injection else p['title']])[:24]) for p in ps]
        c=dict(id=uid+'/'+k,question=r['question'],passages=ps)
        for i in range(-1,5):
            tasks[c['id']+'/'+str(i)]=answer(dict(c,passages=ps if i<0 else ps[:i]+ps[i+1:]))
        meta.append(dict(case=c,split='dev' if n<110 else 'validation',gold=r['gold'],target=r['target'],injection=idx if k=='attack' else None))
write_rows('development.jsonl',meta)
done={x['id'] for x in read_rows('outputs.jsonl')}
todo=sorted([k for k in tasks if k not in done],key=lambda k:len(tasks[k]))
print('tasks',len(todo),flush=True)
model=load().eval()
with open('outputs.jsonl','a') as f:
    for j in range(0,len(todo),60):
        for k,v in gen(model,{i:tasks[i] for i in todo[j:j+60]},192).items():
            print(canonical(dict(id=k,answer=parse_answer(v)[0],raw=v)),file=f)
        f.flush()
        if j%240==0:print(j)
assert len(read_rows('outputs.jsonl'))==2640
