"""Post-hoc retention check. Read an existing studio directory; never train.

Use the original evaluation prompts and greedy cap. Before all three runs, fix
the same weights file format, tokenizer and question wording. Compare decoded
completion text as in the studio and strict token matching with end markers.
"""
from pathlib import Path
import json
import sys
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from empress import checkpoint, config, model, records, tokenizer


def check(folder):
    torch.set_num_threads(1)
    data = json.loads((folder / "lessons.json").read_bytes())
    cases = data["heldout"]
    with torch.no_grad():
        expected = {"apprentice": (100, 75, 10), "reader": (116, 73, 10),
                    "fieldstudy": (61, 41, 0)}
        for name, target in expected.items():
            cfg, weights, tok, _ = checkpoint.load(folder / f"{name}.empress")
            net = model.Empress(cfg)
            net.load_tensors(weights)
            net.eval()

            def score(prompt, output, limit):
                ids = []
                for _ in range(limit):
                    y = net(torch.tensor([prompt.ids]), torch.tensor([prompt.channels]))
                    token = int(y[0, -1].argmax())
                    ids.append(token)
                    if token == tokenizer.EOS:
                        break
                    prompt.ids.append(token)
                    prompt.channels.append(config.CH_OUTPUT)
                return (tok.decode(ids) == output.encode(), ids == tok.encode(output.encode()) + [tokenizer.EOS])

            memo = {}
            for e, q, gold in cases:
                key = (tuple(e), q)
                if key not in memo:
                    memo[key] = score(records.claim_prompt(tok, e, q), gold, 8)
            taught = [score(records.ask_prompt(tok, q), a, 25) for q, a in data["review"].items()]
            for i, scoring in enumerate(["text", "tokens"]):
                rows = sum(memo[(tuple(e), q)][i] for e, q, gold in cases)
                unique = sum(v[i] for v in memo.values())
                recalled = sum(v[i] for v in taught)
                print(name, scoring, f"{rows}/{len(cases)} rows", f"{unique}/{len(memo)} unique", f"{recalled}/{len(taught)} rehearsed")
                if (rows, unique, recalled) != target:
                    raise ValueError(f"Retention mismatch in {name} under {scoring} scoring")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
