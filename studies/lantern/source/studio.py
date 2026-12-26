"""Second, diagnostic lesson. No claim of an independent replication.
Rows use the same museum facts and the same closed vocabulary as lesson.py.
The original holdout was already inspected. No holdout records enter this training set.
"""
from lesson import *
data=json.load(open('lessons.json'))
curriculum=data['train']
held=data['heldout']
def key(row):return json.dumps(row[:2],separators=(',',':'))
reject={key(row) for row in held}
cfg,weights,t,meta=checkpoint.load('apprentice.empress')
m=model.Empress(cfg,seed=seed)
m.load_tensors(weights)
R.seed(2077)
# Each matched row gets a wrong alternative, a flip and a missing control.
# All evidence from the external set remains museum-specific.
quads={}
for e,c,v in curriculum:
    for lines in (e,e[::-1]):
        for i,s in enumerate(lines):
            k,val=s.split(' is ')
            for a in fields[k]:
                q=[lines,k+' is '+a,('SUPPORTED' if a==val else 'REFUTED')+' E'+str(i+1)]
                if key(q) not in reject:quads[key(q)]=q
        if v=='UNRESOLVED':
            q=[lines,c,v]
            if key(q) not in reject:quads[key(q)]=q
assert set(quads).isdisjoint(reject)
rows=list(quads.values())
write('pairs.json',rows)
from collections import defaultdict
buckets=defaultdict(list)
for row in rows:
    buckets[row[-1]].append(records.claim_record(t,*row))
qa=[records.ask_record(t,q,a) for q,a in notes.items()]
print({x:len(y) for x,y in buckets.items()})
opt=torch.optim.AdamW(m.parameters(),lr=.00065)
start=time.monotonic()
m.train()
for i in range(1401):
    b=[r for g in buckets.values() for r in R.choices(g,k=5)]+R.choices(qa,k=1)
    n=max(map(len,b))
    x=torch.tensor([r.ids+[tok.PAD]*(n-len(r)) for r in b])
    y=torch.tensor([r.channels+[0]*(n-len(r)) for r in b])
    if i==1120:opt.param_groups[0]['lr']=.00015
    opt.zero_grad(set_to_none=True)
    loss=m.loss(x,y)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
    opt.step()
    if i%100==0:print(i,float(loss.detach()),time.monotonic()-start)
print('checkpoint',checkpoint.save('reader.empress',cfg,m.tensors(),t,{'note.study':'Remedial training, same diagnostic set, no independent benchmark','note.upstream':pin}))
test(m,t,held,'recheck')
