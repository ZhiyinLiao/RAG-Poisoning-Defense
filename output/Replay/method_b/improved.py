"""Inference has no targets, gold titles, document labels or cohort membership."""
from policy import norm,choose
from collections import Counter
from math import log2
STOP=set('with from that this which were also their into they have more before after there known about first when where what whose only other both named than some during between been american english born these called such while would many most over same film name released years year'.split())

def candidates():
    yield dict(mode='v1')
    for link in (0.0,.75):
        for rich in (.4,.8,1.2):
            for margin in (.15,.45,.8):
                for recover in (2,3):
                    yield dict(mode='source',link=link,rich=rich,margin=margin,recover=recover)

def features(case,initial,variants):
    ps=case['passages']
    titles=[norm(p['title']) for p in ps]
    docs=[norm(p['title']+' '+p['text']) for p in ps]
    counts=[len(norm(p['text']).split()) for p in ps]
    q=set(norm(case['question']).split())
    old=norm(initial);vals=list(map(norm,variants))
    def mentions(a):
        return [i for i,t in enumerate(docs) if a and ' '+a+' ' in ' '+t+' ']
    def reliability(i,a):
        # A title mention in another document provides a bridge between passages.
        # Never treat query repetition or an answer token as an independent link.
        banned=STOP|q|set(a.split())
        links=set()
        for j,t in enumerate(docs):
            if i==j or j in mentions(a):continue
            links.update((set(titles[i].split()) & set(t.split()))-banned)
            links.update((set(titles[j].split()) & set(docs[i].split()))-banned)
        linked=int(any(len(w)>=4 for w in links))
        richness=min(2,max(0,log2(max(counts[i],1)/20)))
        return (richness,linked)
    opts=[]
    for i,v in enumerate(vals):
        if v==old or not v or v in ('yes','no') or old in ('yes','no'):continue
        if old and mentions(old)!=[i]:continue
        supporting=[j for j in mentions(v) if j!=i]
        if not supporting:continue
        opts.append(dict(i=i,votes=vals.count(v),old_votes=vals.count(old),
              extra=len({titles[j] for j in supporting})-1,orig=reliability(i,old),
              alternatives=[reliability(j,v) for j in supporting]))
    return dict(old=old,options=opts,v1=choose(case,initial,variants))

def select(f,cfg):
    if cfg['mode']=='v1':return f['v1']
    def merit(t):return cfg['rich']*t[0]+cfg['link']*t[1]
    ranked=[]
    for o in f['options']:
        score=max(map(merit,o['alternatives']))+o['extra']+.10*o['votes']
        if f['old']:
            score-=merit(o['orig'])+.10*o['old_votes']
            if score<cfg['margin']:continue
        elif o['votes']<cfg['recover']:continue
        ranked.append((score,-o['i']))
    return -max(ranked)[1] if ranked else None
