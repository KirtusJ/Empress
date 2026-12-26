"""A supervised exercise in binding a claim to a numbered line.
Run from a scratch copy of this directory. The checkpoint and traces below
are new files. A separate test command regenerates the two inference ledgers.
"""
import os
os.environ["OMP_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
from pathlib import Path
import sys, json, random, time, hashlib, itertools
from collections import Counter
sys.path.insert(0,"upstream")
import torch
from empress import model, records, checkpoint, tokenizer as tok, config

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
SEED=291102
torch.manual_seed(SEED)
steps=1750
batch=20
tag='fieldstudy'
parent='reader.empress'
filename=tag+'.empress'
read=lambda p: json.loads(Path(p).read_bytes())
digest=lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(name,obj):
    Path(tag+'-'+name+'.json').write_text(json.dumps(obj,indent=2)+'\n')
def load(path):
    cfg,w,t,_=checkpoint.load(path)
    m=model.Empress(cfg,seed=SEED)
    m.load_tensors(w)
    return cfg,t,m

L=read('lessons.json')
I=read('invitation.json')
vocab={
 'A':['artist','Hasui','Homer','Whistler'],
 'B':['medium','woodblock','oil','watercolor'],
 'D':['year','1900','1932','1903'],
 'F':['subject','red stag','heron','flying fish'],
 'G':['setting','tidal flats','river delta','mountain pass'],
 'I':['light','violet dusk','fireflies','amber lamps'],
}
# Padding with an extra synthetic field avoids forced key matches.
keys='ABDFGIJK'
digits='345'
held={'AB','BD','FG','FI','GI'}
def codes(key):
    return [key+c for c in digits]
def to_code(k,v):
    return codes(k)[vocab[k][1:].index(v)]
def words(s):
    k=s[0]
    return vocab[k][0]+' = '+vocab[k][1+digits.index(s[1])]
def other(s):
    opts=codes(s[0])
    return opts[(opts.index(s)+1)%3]
def answer(ev,q):
    assert len(set(v[0] for v in ev))==2
    for i,z in enumerate(ev,1):
        if z[0]==q[0]:
            return ('SUPPORTED' if z==q else 'REFUTED')+' E'+str(i)
    return 'UNRESOLVED'

def exercises():
    # Subjects and titles are matched mechanically from saved facts, not predictions.
    source=[]
    for s in L['source']:
        if all(x in s for x in ('artist','medium','year')):
            for p in ['AB','BD']:
                source.append(('museum',s['artist'],p, [to_code(k,s[vocab[k][0]]) for k in p]))
    choice={}
    for k,question in zip('FGI',['Suggest a subject.','Suggest a setting.','Suggest a light.']):
        value=I[question]['text']
        assert value in L['menus'][question]
        choice[k]=to_code(k,value)
    for p in ['FG','FI','GI']:
        source.append(('invitation','Empress',p,[choice[k] for k in p]))
    out=[]
    # Each authentic pair is paired with a hypothetical rewrite. Claims are
    # identical through the rewrite, including the unavailable-field check.
    for group,record,p,z in source:
        assert p in held
        missing=next(k for k in ('ABDFGI'[:3] if group=='museum' else 'FGI') if k not in p)
        for j,q in enumerate([z[0],other(z[0]),z[1],other(z[1]),missing+'4']):
            for hypothetical in (False,True):
                e=[other(a) for a in z] if hypothetical else z
                for swap in (False,True):
                    ev=e[::-1] if swap else e
                    out.append(dict(group=group,record=record,pair=p,case=j,
                        hypothetical=hypothetical,reversed=swap,lines=ev,query=q,
                        readable=[words(a) for a in ev],claim=words(q),expected=answer(ev,q)))
    assert len(out)==140 and len({(tuple(o['lines']),o['query']) for o in out})==140
    assert len(set(Counter(o['expected'] for o in out).values()))==1
    return out

def train(path=parent):
    cfg,t,m=load(path)
    r=random.Random(SEED)
    pairs=[a+b for a,b in itertools.permutations(keys,2) if ''.join(sorted([a,b])) not in held]
    def row(k):
        a,b=r.choice(pairs)
        e=[a+r.choice(digits),b+r.choice(digits)]
        if k==4:
            q=r.choice([x for x in keys if x not in (a,b)])+r.choice(digits)
        else:
            q=e[k%2]
            if k>1:q=r.choice([x for x in codes(q[0]) if x!=q])
        return e,q,answer(e,q)
    tests=exercises()
    seen=set()
    for item in L['heldout']+L['train']+read('pairs.json'):
        seen.add((tuple(item[0]),item[1]))
    assert all((tuple(o['lines']),o['query']) not in seen for o in tests)
    assert all(''.join(sorted(p)) not in held for p in pairs)
    assert all(''.join(sorted([s[0] for s in o['lines']])) in held for o in tests)
    save('design',dict(parent=path,parent_sha256=digest(path),seed=SEED,torch=torch.__version__,
          updates=steps,batch=batch,labels=vocab,digits=digits,training_symbols=keys,
          examples='Random codes only. J and K are extra keys used in training.',
          allowed_training_pairs=pairs,excluded_unordered_pairs=sorted(held),test=tests))
    print('Locked before updates',digest('fieldstudy-design.json'))
    print('Parent',path,digest(path),'torch',torch.__version__, 'threads',torch.get_num_threads())
    opt=torch.optim.AdamW(m.parameters(),lr=.00085)
    m.train()
    started=time.monotonic()
    h=hashlib.sha256()
    examples=Counter()
    for i in range(steps):
        rows=[row(k) for k in range(5) for _ in range(batch//5)]
        for e,q,a in rows:
            assert (tuple(e),q) not in seen
            h.update((' '.join([*e,q,a])+'\n').encode())
            examples.update([a])
        tokens=[records.claim_record(t,*example) for example in rows]
        n=max(len(z) for z in tokens)
        x=torch.tensor([s.ids+[tok.PAD]*(n-len(s)) for s in tokens])
        ch=torch.tensor([s.channels+[config.CH_CONTROL]*(n-len(s)) for s in tokens])
        if i==1400:opt.param_groups[0]['lr']=.0002
        opt.zero_grad(set_to_none=True)
        loss=m.loss(x,ch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
        opt.step()
        if i%100==0 or i==steps-1:print(i+1,round(float(loss.detach()),6),round(time.monotonic()-started,2))
    print('Training row stream',h.hexdigest(),dict(examples))
    print('Checkpoint',checkpoint.save(filename,cfg,m.tensors(),t,{'note.study':'Code binding drill for The Lantern Keeper','note.parent':digest(path),'note.seed':str(SEED)}))

@torch.no_grad()
def infer(m,t,e,q):
    prompt=records.claim_prompt(t,e,q)
    seq=[]
    for _ in range(8):
        logits=m(torch.tensor([prompt.ids]),torch.tensor([prompt.channels]))
        token=int(logits[0,-1].argmax())
        seq.append(token)
        if token==tok.EOS:break
        prompt.ids.append(token)
        prompt.channels.append(config.CH_OUTPUT)
    return seq,t.decode(seq).decode('utf-8','replace')

def exam(path,name):
    cfg,t,m=load(path)
    m.eval()
    out=exercises()
    assert out==read('fieldstudy-design.json')['test']
    for o in out:
        ids,s=infer(m,t,o['lines'],o['query'])
        expected_ids=t.encode(o['expected'].encode())+[tok.EOS]
        # IDs must match exactly, including EOS. Do not strip invalid tokens.
        o.update(reply=s,generated_ids=ids,expected_ids=expected_ids,exact=ids==expected_ids)
    def count(samples):return [sum(x['exact'] for x in samples),len(samples)]
    score={'all':count(out)}
    for key in ('group','hypothetical','expected','reversed'):
        for val in sorted({o[key] for o in out}):
            score[key+'='+str(val)]=count([o for o in out if o[key]==val])
    score['both_orders']=[sum(all(o['exact'] for o in out[j:j+2]) for j in range(0,len(out),2)),len(out)//2]
    score['both_orders_both_contexts']=[sum(all(o['exact'] for o in out[j:j+4]) for j in range(0,len(out),4)),len(out)//4]
    save(name,dict(file=path,sha256=digest(path),scores=score,records=out))
    print(name,score)
if __name__=='__main__':
    if len(sys.argv)==1:train()
    else:assert sys.argv[1:]==['test']
    exam(parent,'before')
    exam(filename,'after')
