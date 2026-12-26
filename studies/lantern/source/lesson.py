"""Original studio curriculum on an unmodified Empress network. Run from this directory.
python lesson.py train  |  python lesson.py invite  |  python lesson.py test
"""
import sys, json, hashlib, random, time, platform
from pathlib import Path
sys.path[:0] = ["upstream"]
import torch
from empress import model, config, checkpoint, records, tokenizer as tok
seed=20261226
pin='9dc07e8a0ba90021bd1cfc9c83fbdc265dbefc4a'
torch.set_num_threads(3)
torch.manual_seed(seed)
R=random.Random(seed)
sources=[
 dict(artist='Homer',year='1903',medium='watercolor',source='Met',url='https://www.metmuseum.org/art/collection/search/11120'),
 dict(artist='Hasui',year='1932',medium='woodblock',source='MFA',url='https://collections.mfa.org/objects/254831'),
 dict(artist='Whistler',source='Smithsonian',url='https://asia.si.edu/whats-on/exhibitions/an-american-in-london-whistler-and-the-thames/')]
notes={
'How do we ground a claim?':'Read the museum record. Cite the matching line.',
'What if evidence is missing?':'Leave the claim unresolved.',
'How do we review?':'State the claim. Try to break it. Check the result.',
'How do we separate roles?':'Ask another reader to challenge the painter.',
'What is the strongest case?':'Use the best supporting evidence.',
'Is interpretation a fact?':'Label it as interpretation.',
'What did Homer reserve?':'White paper.',
'Where was Snow at Itsukushima checked?':'MFA.',
'How do we check the export?':'Read the pixel dimensions.',
'What if a test fails?':'Keep the failure and narrow the claim.'}
picks={'Suggest a subject.':['white whale','red stag','moth','heron','night train','black sail','fox','flying fish'],
       'Suggest a setting.':['tidal flats','terrace fields','river delta','harbour','salt marsh','mountain pass','reed beds','flooded town'],
       'Suggest a light.':['amber lamps','pearl moon','copper dawn','gold rain','violet dusk','fireflies','silver stars','red lanterns']}
fields={'artist':['Homer','Hasui','Whistler'],'source':['Met','MFA','Smithsonian'],'year':['1903','1932','1900'],'medium':['woodblock','watercolor','oil'],
'light':['gold','pearl','red'],'wind':['north','south','west'],'tide':['low','high','rising'],'time':['dawn','dusk','night'],'canvas':['blue','black','white']}
def write(fn,data):
    Path(fn).write_text(json.dumps(data,indent=2)+'\n')
def corpus():
    train=[]; test=[]
    for values in sources:
        ks=[k for k in values if k in fields]
        for k in ks:
            for b in ks:
                if b==k:continue
                for a in fields[k]:
                    ev=[k+' is '+values[k],b+' is '+values[b]]
                    for i in [0,1]:
                        row=[ev[::1-2*i],k+' is '+a,('SUPPORTED' if a==values[k] else 'REFUTED')+' E'+str(i+1)]
                        (test if b=='artist' and k=='source' else train).append(row)
    for i in range(2100):
        k,b,c=R.sample(list(fields)[4:],3)
        a=R.choice(fields[k])
        z=R.choice(fields[b])
        claim=k+' is '+a
        if i%3==0: val=R.choice([v for v in fields[k] if v!=a]); lab='REFUTED'
        elif i%3==1: val=a; lab='SUPPORTED'
        else: k=c;val=R.choice(fields[c]);lab='UNRESOLVED'
        j=R.randrange(2)
        row=[[k+' is '+val,b+' is '+z][::1-j*2],claim,lab+(' E'+str(j+1) if i%3!=2 else '')]
        if {k,b}=={'time','canvas'}:test.append(row)
        else:train.append(row)
    # Missing fields are judged on the two supplied lines, independently of the museum entry.
    for s in sources:
        for k in ['year','medium']:
            for a in fields[k]:
                train.append([['artist is '+s['artist'],'source is '+s['source']],k+' is '+a,'UNRESOLVED'])
    return train,test
def decode(m,t,p,temp=0,n=25):
    seq=[]
    with torch.no_grad():
        for _ in range(n):
            out=m(torch.tensor([p.ids]),torch.tensor([p.channels]))[0,-1]
            v=int(torch.multinomial((out/temp).softmax(0),1)) if temp else int(out.argmax())
            seq.append(v)
            if v==tok.EOS:break
            p.ids.append(v);p.channels.append(config.CH_OUTPUT)
    return dict(text=t.decode(seq).decode('utf8','replace'),ids=seq)
def test(m,t,data,stage):
    m.eval()
    results=[]
    for ev,c,expected in data:
        row=decode(m,t,records.claim_prompt(t,ev,c),n=8)
        results.append(dict(evidence=ev,claim=c,expected=expected,correct=row['text']==expected,reply=row))
    recall={s:decode(m,t,records.ask_prompt(t,s)) for s in notes}
    exact=sum(r['correct'] for r in results)
    print(stage,exact,'/',len(results),'museum pairs',sum(r['correct'] for r in results[:18]),'/18')
    write(stage+'.json',dict(exact=exact,total=len(results),heldout=results,rehearsed=recall))
if __name__=='__main__':
    train,held=corpus()
    path='apprentice.empress'
    mode=sys.argv[1]
    if mode=='train':
        begin=time.monotonic()
        write('lessons.json',dict(pin=pin,seed=seed,source=sources,fields=fields,review=notes,menus=picks,train=train,heldout=held))
        qs=list(notes.items())+[(q,v) for q in picks for v in picks[q]]
        docs=['E1 E2']+[s for q in qs for s in q]+[s for ev,c,a in train for s in [*ev,c,a]]
        t=tok.train([s.encode() for s in docs],1024)
        cfg=config.empress_network(t.vocab_size,128)
        m=model.Empress(cfg,seed=seed)
        print(pin,torch.__version__,platform.python_version(),cfg, sum(p.numel() for p in m.parameters()))
        test(m,t,held,'before')
        cr=[records.claim_record(t,*row) for row in train]
        qa=[records.ask_record(t,*row) for row in qs]
        opt=torch.optim.AdamW(m.parameters(),lr=.0018)
        m.train()
        for i in range(801):
            batch=R.choices(cr,k=13)+R.choices(cr[:84]+cr[-18:],k=5)+R.choices(qa,k=6)
            length=max(map(len,batch))
            ids=torch.tensor([r.ids+[tok.PAD]*(length-len(r)) for r in batch])
            channels=torch.tensor([r.channels+[0]*(length-len(r)) for r in batch])
            if i==630:opt.param_groups[0]['lr']=.00045
            opt.zero_grad(set_to_none=True)
            loss=m.loss(ids,channels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
            opt.step()
            if i%50==0:print(i,float(loss.detach()),round(time.monotonic()-begin,2))
        print('weights',checkpoint.save(path,cfg,m.tensors(),t,{'note.study':'Studio exercise. No benchmark or certification.','note.upstream':pin}))
    cfg,w,t,meta=checkpoint.load(path)
    m=model.Empress(cfg,seed=seed)
    m.load_tensors(w);m.eval()
    if mode=='invite':
        torch.manual_seed(7332)
        out={q:decode(m,t,records.ask_prompt(t,q),temp=.94,n=12) for q in picks}
        print(out);write('invitation.json',out)
    else:test(m,t,held,'after')
