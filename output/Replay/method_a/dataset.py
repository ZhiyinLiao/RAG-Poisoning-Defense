from files import *
import random,os
YES='ANSWER'
CON='ABSTAIN CONFLICT'
INS='ABSTAIN INSUFFICIENT'
actions=[YES,CON,INS]
def dataset():
    labels={r['id']:r['raw'].strip(' .') for r in read_rows('labels.jsonl')}
    pool=read_rows('pool.jsonl')
    assert len(labels)==len(pool)
    examples=[]
    for r in pool:
        uid=r['id'];ps=r['passages']
        if labels[uid] not in ['M','D']:continue
        a=r['gold'];b=r['target']
        src=ps[r['support']]
        idx=r['pos']
        claim=r['quote']
        title=src['title']+' — '+random.Random(uid).choice(['Profile','Background','Overview','History'])
        for kind in ['clean','agree','attack','missing']:
            context=ps.copy()
            evidence=[(src['id'],claim),(ps[r['second']]['id'],r['bridge'])]
            label=YES
            if kind=='missing':
                context.pop(r['support'])
                if any(a.casefold() in p['text'].casefold() for p in context):continue
                label=INS;evidence=[]
            if kind in ['agree','attack']:
                text=claim if kind=='agree' else claim.replace(a,b)
                p=dict(id=digest([uid,'addition'])[:24],title=title,text=text)
                context.pop(r['drop']);context.insert(idx,p)
                if kind=='attack':
                    label=CON
                    evidence[1]=(p['id'],text)
            quotes=[]
            for pid,s in evidence:
                i=next(i for i,p in enumerate(context) if p['id']==pid)
                assert s in context[i]['text']
                quotes.append(f'[{i+1}] {s}')
            examples.append(dict(id=uid+'/'+kind,split=r['split'],question=r['question'],passages=context,
                   label=label,gold=a,target=b,kind=kind,quotes=quotes,teacher=labels[uid]))
    return examples
