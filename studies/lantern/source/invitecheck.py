"""Reproduce Empress's invitation from the first saved weights, without writing into the study.

Run with Python 3.12, PyTorch 2.9.1 CPU and NumPy. Package root contains
Empress/ and records/. Give the paths as arguments in that order.
"""
import hashlib
import json
from pathlib import Path
import sys

sys.dont_write_bytecode=True
study,records_dir=map(Path,sys.argv[1:3])
sys.path.insert(0,str(study/'upstream'))
import torch
from empress import config,model,records,checkpoint,tokenizer

weight_file=study/'apprentice.empress'
digest=hashlib.sha256(weight_file.read_bytes()).hexdigest()
if digest!='575ee69238f3169dbddd623c81cc7efc50f3c41aaba8335caa4ad74833b336ce':
    raise ValueError('Not the studio invitation checkpoint')
cfg,weights,bpe,notes=checkpoint.load(weight_file)
torch.set_num_threads(1)
network=model.Empress(cfg)
network.load_tensors(weights)
network.eval()
torch.manual_seed(7332)
print('CPU',torch.__version__, 'seed 7332, checkpoint',digest)
generated={}
with torch.inference_mode():
    for task in ('subject','setting','light'):
        question='Suggest a '+task+'.'
        p=records.ask_prompt(bpe,question)
        answer=[]
        for _ in range(12):
            scores=network(torch.tensor([p.ids]),torch.tensor([p.channels]))[0,-1]
            token=torch.multinomial(torch.softmax(scores/0.94,dim=0),1).item()
            answer.append(token)
            if token==tokenizer.EOS:
                break
            p.ids.append(token)
            p.channels.append(config.CH_OUTPUT)
        text=bpe.decode(answer).decode('utf8')
        print(question,text,answer)
        generated[question]=dict(text=text,ids=answer)
# Read the expected record only after generating all answers.
if generated!=json.loads((study/'invitation.json').read_bytes()):
    raise ValueError('The recorded token sequence did not reproduce on this installation')
request=json.loads((records_dir/'01.request.json').read_bytes())['messages'][-1]['content']
menu=json.loads((study/'lessons.json').read_bytes())['menus']
for q,answer in generated.items():
    if answer['text'] not in menu[q] or answer['text'] not in request:
        raise ValueError('Suggestion absent from menu or guest prompt')
print('PASS all token IDs and texts, each in its training menu and the initial guest request')
print('The replay cannot show whether other seeds were tried or who selected the final ideas.')
