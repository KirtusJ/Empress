"""Exhaust the two-line held pairs under the three-slot codebook.
Synthetic tuples are contrasts, never historical claims. The 140 studio
examples are a subset, so these results must not be summed.
"""
import itertools, json
from collections import Counter
from fieldstudy import load, filename, infer, digest, read, save, tok
def grid():
    design=read('fieldstudy-design.json')
    excluded=set(design['excluded_unordered_pairs'])
    assert all(''.join(sorted(p)) not in excluded for p in design['allowed_training_pairs'])
    reserved={tuple(o['lines']+[o['query']]):o['expected'] for o in design['test']}
    cells=[]
    for p in sorted(excluded):
        domain='ABD' if p[0] in 'ABD' else 'FGI'
        for x,y in itertools.permutations(p):
            for a,b,k,v in itertools.product('345','345',domain,'345'):
                left=x+a
                right=y+b
                claim=k+v
                if k==x:gold='SUPPORTED E1' if v==a else 'REFUTED E1'
                elif k==y:gold='SUPPORTED E2' if v==b else 'REFUTED E2'
                else:gold='UNRESOLVED'
                key=(left,right,claim)
                overlap=key in reserved
                if overlap:assert gold==reserved.pop(key)
                cells.append([left,right,claim,gold,overlap])
    assert not reserved and len(cells)==810 and sum(z[-1] for z in cells)==140
    return cells
if __name__=='__main__':
    cells=grid()
    cfg,t,m=load(filename)
    m.eval()
    scores=Counter()
    totals=Counter()
    rows=[]
    expected={tuple(r['lines']+[r['query']]):r for r in read('fieldstudy-after.json')['records']}
    for l,r,q,gold,original in cells:
        ids,text=infer(m,t,[l,r],q)
        exact=ids==t.encode(gold.encode())+[tok.EOS]
        if original:
            assert expected[(l,r,q)]['generated_ids']==ids
        groups=['all','studio' if original else 'additional',gold,
                'same-digit' if l[1]==r[1] else 'different-digits']
        if gold.startswith('REFUTED') and q[1] in (l[1],r[1]):
            groups.append('wrong-line-has-claim-digit')
        for group in groups:
            totals[group]+=1
            scores[group]+=int(exact)
        rows.append([l,r,q,gold,original,text,ids,exact])
    summary={k:[scores[k],totals[k]] for k in sorted(totals)}
    save('grid',dict(checkpoint=digest(filename),
       scope='Synthetic contrasts. Includes all 140 project prompts.',
       columns=['E1','E2','claim','gold','in_studio','text','ids','exact'],
       scores=summary,rows=rows))
    print(summary)
