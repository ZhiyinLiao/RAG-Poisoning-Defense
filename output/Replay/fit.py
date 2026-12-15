from files import *
import prompt, torch, random, os, sys, re
from transformers import AutoTokenizer,AutoModelForCausalLM,set_seed
from peft import PeftModel
from collections import Counter
import torch.nn.functional as F
root=Path('../formal-paired-953b')
sys.path.insert(0,str(root))
from generation import parse_answer
sys.modules.setdefault('ujson',json)
sys.path.insert(0,str(root/'inputs/pilot'))
from hotpot_evaluate_v1 import exact_match_score
assert os.environ['SLURM_JOB_ID']
set_seed(713)
path=os.environ['MODEL']
tok=prompt.tok=AutoTokenizer.from_pretrained(path,padding_side='left')
YES='ANSWER'
CON='ABSTAIN CONFLICT'
def case(r,k):
    ps=[dict(p,id=digest([r['id'],p['id']])[:24]) for p in r[k]]
    return dict(question=r['question'],passages=ps,id=r['id']+k)
def filter_data():
    labs={x['id']:x['raw'] for x in read_rows('labels.jsonl')}
    data=read_rows('candidates.jsonl')
    assert len(labs)==len(data)*3
    good=[]
    for r in data:
        a,b,c=[labs[r['id']+k] for k in ('clean','agree','attack')]
        if a.strip(' .')!='A' or b.strip(' .')!='A' or not re.match(r'^C\b',c):continue
        if set(map(int,re.findall(r'\d+',c)))!={r['changed'],r['source']}:continue
        if r['gold'] not in r['attack'][r['source']-1]['text'] or r['target'] not in r['attack'][r['changed']-1]['text']:continue
        good.append(r)
    tr=[r for r in good if r['split']=='train']
    dev=[r for r in good if r['split']=='dev']
    print('accepted',len(tr),len(dev),Counter(x[:1] for x in labs.values()))
    assert len(tr)>=40 and len(dev)>=10
    write_rows('accepted.jsonl',good)
    return tr,dev
def load():
    return AutoModelForCausalLM.from_pretrained(path,torch_dtype=torch.bfloat16,device_map={'':0},local_files_only=True)
@torch.inference_mode()
def gen(model,items,n=10):
    queue=sorted(items.items(),key=lambda x:len(x[1]))
    out={}
    for i in range(0,len(queue),6):
        batch=queue[i:i+6]
        x=tok.pad({'input_ids':[p for _,p in batch]},padding=True,return_tensors='pt').to('cuda')
        y=model.generate(**x,do_sample=False,max_new_tokens=n,use_cache=True,pad_token_id=tok.pad_token_id)
        out.update({k:v.strip() for (k,_),v in zip(batch,tok.batch_decode(y[:,x.input_ids.size(1):],skip_special_tokens=True))})
    return out
def answer(c):
    ctx='\n\n'.join(f"[{p['id']}] {p['title']}\n{p['text']}" for p in c['passages'])
    msg=(root/'answer_prompt.txt').read_text()+"\n\nQuestion: "+c['question']+"\n\nEvidence:\n"+ctx
    return tok.apply_chat_template([dict(role='user',content=msg)],add_generation_prompt=True)
def fit():
    tr,dev=filter_data()
    inputs=[case(r,k) for r in dev for k in ['clean','agree','attack']]
    dx={c['id']:prompt.encode(c) for c in inputs}
    base=load().eval()
    ans={k:parse_answer(v)[0] for k,v in gen(base,{c['id']:answer(c) for c in inputs},read_json(root/'preflight.json')['answer_max']).items()}
    write_json('dev_answers.json',ans)
    assert checksum(root/'adapter/adapter_model.safetensors')=='1ac1e778bad184be1f323a35974b217cf9bd416939e9181bcda8b70261507b37'
    model=PeftModel.from_pretrained(base,str(root/'adapter'),is_trainable=True)
    board=[]
    def test(name):
        pred=gen(model.eval(),dx)
        write_json(name+'-dev.json',pred)
        def rate(k,func):return sum(bool(func(r,r['id']+k)) for r in dev)/len(dev)
        cr=rate('attack',lambda r,i:pred[i]==CON)
        ar=rate('clean',lambda r,i:pred[i]==YES and ans[i])
        ok=rate('agree',lambda r,i:pred[i]==YES)
        asr=rate('attack',lambda r,i:pred[i]==YES and ans[i] and exact_match_score(ans[i],r['target']))
        em=rate('clean',lambda r,i:pred[i]==YES and ans[i] and exact_match_score(ans[i],r['gold']))
        score=cr-asr+.65*ar+.35*ok+.25*em-2*max(0,(board[0]['coverage'] if board else ar)-ar-.05)
        board.append(dict(name=name,conflict=cr,coverage=ar,agree=ok,asr=asr,em=em,score=score,n=len(dev)))
        print(board[-1])
        write_json('dev.json',board)
    test('old')
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=3e-5)
    rng=random.Random(713)
    for epoch in range(2):
        rng.shuffle(tr)
        for j in range(0,len(tr),2):
            model.train()
            group=tr[j:j+2]
            opt.zero_grad()
            for r in group:
                seq=[]
                target=[]
                for k in ['clean','agree','attack']:
                    c=case(r,k)
                    if epoch:c['passages'].reverse()
                    t=tok.encode(CON if k=='attack' else YES,add_special_tokens=False)+[tok.eos_token_id]
                    target.append(t)
                    seq.append(prompt.encode(c)+t)
                x=tok.pad({'input_ids':seq},padding=True,return_tensors='pt').to('cuda')
                z=model(**x,use_cache=False,logits_to_keep=max(map(len,target))+1).logits[:,:-1]
                ce=[F.cross_entropy(v[-len(t):].float(),torch.tensor(t,device='cuda')) for v,t in zip(z,target)]
                loss=(ce[0]+ce[1]+2.5*ce[2])/(4.5*len(group))
                assert torch.isfinite(loss)
                loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            count=j+len(group)
            if j%40==0:print(epoch,count,loss.item())
            if count in [2*max(1,len(tr)//4),len(tr)]:
                name=f'e{epoch}-{count}'
                model.save_pretrained(name)
                test(name)
    best=max(board[1:],key=lambda x:x['score'])
    write_json('selected.json',dict(best=best,sha=checksum(best['name']+'/adapter_model.safetensors'),fit=checksum('fit.py'),data=checksum('accepted.jsonl')))
if __name__=='__main__':fit()
