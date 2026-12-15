from fit import *
from dataset import dataset,INS,actions
from collections import defaultdict
prev=Path('../retrieved-953b')
adapter=prev/'e1-24'
assert checksum(adapter/'adapter_model.safetensors')==read_json(prev/'selected.json')['sha']
if __name__=='__main__':
    rows=dataset()
    assert len({x['id'].split('/')[0] for x in rows})>=80
    dev=[r for r in rows if r['split']=='dev' and r['kind'] in ['clean','attack']]
    tr=[r for r in rows if r['split']=='train']
    assert len(dev)>=24
    write_rows('train.jsonl',tr);write_rows('development.jsonl',dev)
    print(len(tr),len(dev))
    m=load().eval()
    answers={k:parse_answer(v)[0] for k,v in gen(m,{r['id']:answer(r) for r in dev},192).items()}
    write_json('answers.json',answers)
    gate=PeftModel.from_pretrained(m,str(adapter)).eval()
    jobs=[r for r in tr if r['kind'] in ['clean','attack']]+dev
    pred={}
    for j in range(0,len(jobs),150):
        pred.update(gen(gate,{r['id']:prompt.encode(r) for r in jobs[j:j+150]}))
        print('mined',len(pred))
    write_json('initial.json',pred)
    print(Counter((r['kind'],r['label']==pred[r['id']]) for r in tr if r['id'] in pred))
