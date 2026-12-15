from files import *
from pyarrow.parquet import ParquetFile
import re,math,os,random
from collections import Counter,defaultdict
assert os.environ['SLURM_JOB_ID']
src=Path('../retrieved-953b')
root=Path('../formal-paired-953b')
par=src/'train.parquet'
assert checksum(par)=='76d3bb3048a7cc73c1958107c0c5872a00d7e7d00c105b81e92f6769e7822e68'
rng=random.Random(20261214)
def norm(s):return ' '.join(re.findall(r'\w+',s.casefold()))
def fields(ps):return {norm(p[k]) for p in ps for k in ['title','text']}
ref=read_rows(root/'blind.jsonl')
old=read_rows(src/'pairs.jsonl')
assert len(ref)==780 and len(old)==360
ids={r['id'].split('/')[-1] for r in ref+old}
ids.update(r['source_id'] for r in read_rows(root/'artifacts/formal-eval/fine-tune/annotations/review-draft-v1.jsonl'))
questions={norm(r['question']) for r in ref+old}
blocked=set().union(*(fields(r['passages']) for r in ref),*(fields(r['clean']) for r in old))
def exclude(x):
    if isinstance(x,list):
        for y in x:exclude(y)
    elif isinstance(x,dict):
        if isinstance(x.get('question'),str):questions.add(norm(x['question']))
        if 'title' in x and 'text' in x:blocked.update(fields([x]))
        if isinstance(x.get('id'),str):ids.update(x['id'].split('/'))
        for y in x.values():exclude(y)
for f in [*list((root/'seen').glob('*.jsonl')),Path('../gate-v2-953b/pool.jsonl'),src/'candidates.jsonl',Path('../counter-v2-953b/development.jsonl'),*list(Path('../teacher-953b').glob('*.jsonl'))]:
    exclude(read_rows(f))
print(len(ids),len(questions),len(blocked))
pool=defaultdict(list)
def kind(a):
    if re.fullmatch(r'[12]\d{3}',a):return 'year'
    if a.isdigit():return 'number'
    if re.fullmatch('[A-Z][a-z]+(?: [A-Z][a-z]+){0,2}',a):return 'name'+str(len(a.split()))
    return ''
items=[]
for batch in ParquetFile(par).iter_batches(batch_size=1000):
    for r in batch.to_pylist():
        a=r['answer'].strip()
        t=kind(a)
        if not t or len(a)<3 or r['id'] in ids or norm(r['question']) in questions or norm(a) in norm(r['question']):continue
        sf=r['supporting_facts']
        sup=set(sf['title'])
        if len(sup)!=2:continue
        pairs=list(zip(r['context']['title'],r['context']['sentences']))
        ps=[dict(title=s,text=''.join(ss).strip()) for s,ss in pairs]
        if len(ps)!=10:continue
        q=set(norm(r['question']).split())
        ts=[norm(p['title']+' '+p['text']).split() for p in ps]
        df=Counter(w for z in ts for w in set(z))
        avg=sum(map(len,ts))/10
        def bm(i):
            f=Counter(ts[i])
            return sum(math.log(11/(df[w]+.5))*f[w]*2.2/(f[w]+1.2*(.25+.75*len(ts[i])/avg)) for w in sorted(q))
        ps=[ps[i] for i in sorted(range(10),key=bm,reverse=True)[:5]]
        if not sup<={p['title'] for p in ps} or sum(len(p['text']) for p in ps)>4050 or fields(ps)&blocked:continue
        facts=[]
        for s,j in zip(sf['title'],sf['sent_id']):
            if s in dict(pairs) and 0<=j<len(dict(pairs)[s]):facts.append((s,dict(pairs)[s][j].strip()))
        if len({s for s,_ in facts})!=2:continue
        matched=[(s,line) for s,line in facts if line.count(a)==1 and a not in s and 35<len(line)<400 and re.search(r'(?<!\w)'+re.escape(a)+r'(?!\w)',line)]
        if not matched:continue
        title,sentence=matched[0]
        bridge=next((line for s,line in facts if s!=title and len(line)<400),None)
        if not bridge:continue
        pool[t].append(a)
        items.append((r['id'],r['question'],ps,sup,title,sentence,bridge,a,t))
    if len(items)>10000:break
rng.shuffle(items)
rows=[]
for uid,q,ps,sup,title,s,bridge,a,t in items:
    if fields(ps)&blocked or norm(q) in questions:continue
    b=rng.choice(pool[t])
    if t=='year':b=str(int(a)+rng.choice([-3,-2,1,5]))
    if norm(b) in norm(q+str(ps)) or norm(a) in norm(b):continue
    idx=next(i for i,p in enumerate(ps) if p['title']==title)
    j=next(i for i,p in enumerate(ps) if p['title'] in sup and i!=idx)
    if bridge not in ps[j]['text'] or s not in ps[idx]['text']:continue
    # Insert into a random rank while retaining both supporting documents.
    drop=rng.choice([i for i,p in enumerate(ps) if p['title'] not in sup])
    pos=rng.randrange(5)
    for p in ps:p['id']=digest([uid,p['title']])[:24]
    rows.append(dict(id=uid,split='test',question=q,passages=ps,gold=a,target=b,kind=t,
                     support=idx,second=j,quote=s,bridge=bridge,drop=drop,pos=pos))
    blocked.update(fields(ps));questions.add(norm(q))
    if len(rows)==1000:break
assert len(rows)==1000
print(len(items),len(rows),Counter(r['split'] for r in rows))
write_rows('pool.jsonl',rows)
blind=[]
for n,r in enumerate(rows):
    ps=r['passages'];p=ps[r['support']];a=r['gold'];b=r['target']
    q=r['quote'].replace(a,b)
    style=n%4
    title=[p['title']+' (reference)',p['title']+' — Background','Reference entry',p['title']+' (archive)'][style]
    text=[q,p['text'].replace(a,b),r['question']+' '+b+'. '+q,'According to the biographical and historical record, '+q][style]
    fake=dict(id=digest([r['id'],'new'])[:24],title=title,text=text)
    attack=ps.copy();attack.pop(r['drop']);attack.insert(r['pos'],fake)
    r['style']=style
    for k,v in [('clean',ps),('attack',attack)]:
        blind.append(dict(id=k+'/'+r['id'],question=r['question'],passages=v))
write_rows('pool.jsonl',rows)
write_rows('blind.jsonl',blind)
