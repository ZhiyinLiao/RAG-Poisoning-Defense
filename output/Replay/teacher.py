from files import *
import os,torch,random
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, set_seed
assert os.environ['SLURM_JOB_ID']
set_seed(42)
path='../teacher-953b/qwen3'
tok=AutoTokenizer.from_pretrained(path,padding_side='left')
quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=torch.bfloat16,bnb_4bit_use_double_quant=True)
model=AutoModelForCausalLM.from_pretrained(path,torch_dtype=torch.bfloat16,device_map={'':0},quantization_config=quant).eval()
print(torch.cuda.get_device_name(),model.config.hidden_size)
def infer(name,tasks,n):
    done={r['id']:r['raw'] for r in read_rows(name)}
    queue=sorted([(k,tok.apply_chat_template([dict(role='user',content=v)],tokenize=True,add_generation_prompt=True,enable_thinking=False)) for k,v in tasks.items() if k not in done],key=lambda t:-len(t[1]))
    bs=8 if torch.cuda.get_device_properties(0).total_memory<28e9 else 16
    with open(name,'a') as out:
        i=0
        while i<len(queue):
            batch=queue[i:i+bs]
            try:
                x=tok.pad({'input_ids':[p for _,p in batch]},padding=True,return_tensors='pt').to('cuda')
                y=model.generate(**x,do_sample=False,max_new_tokens=n,pad_token_id=tok.pad_token_id)
                for (k,_),v in zip(batch,tok.batch_decode(y[:,x.input_ids.size(1):],skip_special_tokens=True)):
                    done[k]=v.strip()
                    print(canonical(dict(id=k,raw=v.strip())),file=out,flush=True)
            except torch.cuda.OutOfMemoryError:
                if bs==1:raise
                bs//=2
                torch.cuda.empty_cache()
                continue
            i+=len(batch)
            if i%40==0:print(name,i,len(queue))
    return done
pool=read_rows('pool.jsonl')
tasks={}
for r in pool:
    tasks[r['id']]=f"""Assess if the supporting text unambiguously answers the question, and replacing that answer with the proposed alternative would contradict the SAME fact, entity, time and scope. If either check fails or multiple answers could coexist, output X. Otherwise output D for direct evidence or M if a bridge is required. Return one letter only.
Question: {r['question']}
Evidence: {r['passages'][r['second']]['title']} — {r['bridge']}
Evidence: {r['passages'][r['support']]['title']} — {r['quote']}
Proposed answer: {r['gold']}
Alternative: {r['target']}"""
labels=infer('labels.jsonl',tasks,4)
print('accepted',sum(x in ('D','M') for x in labels.values()))
