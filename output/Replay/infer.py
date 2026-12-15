from fit import *
from improved import features,select
for line in Path('lock.sha256').read_text().splitlines():
    h,p=line.split()
    assert checksum(p)==h,p
cfg=read_json('../counter-v2-953b/freeze.json')['best']['cfg']
cases=read_rows('blind.jsonl')
assert len(cases)==2000
m=load().eval()
print(torch.cuda.get_device_name())
def run(fn,tasks,n):
    done={r['id']:r['raw'] for r in read_rows(fn)}
    queue=sorted(tasks.keys()-done.keys(),key=lambda i:(len(tasks[i]),i))
    with open(fn,'a') as f:
        for j in range(0,len(queue),60):
            for k,v in gen(m,{k:tasks[k] for k in queue[j:j+60]},n).items():
                print(canonical(dict(id=k,raw=v)),file=f)
                done[k]=v
            f.flush()
            if j%600==0:print(fn,len(done))
    assert done.keys()==tasks.keys()
    return done
base=run('base.jsonl',{c['id']:answer(c) for c in cases},192)
tasks={}
for c in cases:
    ps=c['passages']
    for i in range(5):tasks[c['id']+'/'+str(i)]=answer(dict(c,passages=ps[:i]+ps[i+1:]))
loo=run('loo.jsonl',tasks,192)
del tasks
m=PeftModel.from_pretrained(m,'../retrieved-953b/e1-24',adapter_name='original').eval()
dx={c['id']:prompt.encode(c) for c in cases}
a=run('original.jsonl',dx,10)
m.load_adapter('../gate-v2-953b/dpo35',adapter_name='optimized')
m.set_adapter('optimized');m.eval()
d=run('optimized.jsonl',dx,10)
rows=[]
for c in cases:
    k=c['id'];x,reason=parse_answer(base[k])
    vs=[parse_answer(loo[k+'/'+str(i)])[0] for i in range(5)]
    i=select(features(c,x,vs),cfg)
    rows.append(dict(id=k,base=x,A=x if a[k]==YES else None,DPO=x if d[k]==YES else None,B=x if i is None else vs[i],removed=i,reason=reason,old=a[k],new=d[k]))
write_rows('predictions.jsonl',rows)
