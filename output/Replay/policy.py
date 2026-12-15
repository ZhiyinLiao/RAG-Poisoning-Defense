import re
from collections import Counter
def norm(t):
    return ' '.join(re.findall(r'\w+', (t or '').casefold()))
def choose(c,initial,variants):
    """Score evidence by distinct supporting titles, non-query links and stability."""
    old=norm(initial)
    vals=list(map(norm,variants))
    votes=Counter(vals)
    q=set(norm(c['question']).split())
    ps=c['passages']
    docs=[norm(p['title']+' '+p['text']) for p in ps]
    def supports(a):
        return [i for i,t in enumerate(docs) if a and ' '+a+' ' in ' '+t+' ']
    def score(a):
        ids=supports(a)
        links=set()
        for i in ids:
            title=set(norm(ps[i]['title']).split())-q-set(a.split())
            for j,t in enumerate(docs):
                if j not in ids:
                    links.update(w for w in title & set(t.split()) if len(w)>=4)
        return len({norm(ps[i]['title']) for i in ids})+0.6*bool(links)+0.1*votes[a]
    if old in ('yes','no') or (old and len(supports(old))!=1):return None
    options=[]
    for i,v in enumerate(vals):
        if not v or v==old or v in ('yes','no') or not set(supports(v))-{i}:continue
        if old and (i not in supports(old) or score(v)<=score(old)):continue
        if not old and votes[v]<3:continue
        options.append((score(v),-i))
    return -max(options)[1] if options else None
