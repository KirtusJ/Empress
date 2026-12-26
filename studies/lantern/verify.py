"""Verify the archived study, replay inference, or reproduce the full CPU training."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA = HERE / "artifacts"


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest(root=HERE):
    files = {p.relative_to(root).as_posix()
             for folder in ("artifacts", "source", "evidence")
             for p in (root / folder).iterdir() if p.is_file()}
    for line in (root / "SHA256SUMS").read_text().splitlines():
        sha, name = line.split("  ", 1)
        require(name in files, f"Unexpected or duplicate path {name}")
        require(digest(root / name) == sha, f"Changed file {name}")
        files.remove(name)
    require(not files, f"Unlisted files {sorted(files)}")


def load(name):
    return json.loads((DATA / (name + ".json")).read_bytes())


def check_rebuild():
    receipt = json.loads((HERE / "evidence" / "retrain-chain.json").read_bytes())
    require(receipt["pin"] == load("lessons")["pin"], "Rebuild uses another revision")
    files = receipt["artifacts"]
    require(set(files) == {p.name for p in DATA.iterdir() if p.is_file()},
            "Rebuild inventory mismatch")
    for name, row in files.items():
        require(row["same_bytes"] is True and
                digest(DATA / name) == row["original_sha256"] == row["regenerated_sha256"],
                f"Rebuild digest mismatch for {name}")
    for name in ("lesson.py", "studio.py", "fieldstudy.py", "fieldgrid.py"):
        require(receipt["source_scripts"][name] == digest(HERE / "source" / name),
                f"Rebuild source changed at {name}")
    print("Rebuild receipt matches all", len(files), "files and four source scripts")


def check_text():
    lessons = load("lessons")
    training = lessons["train"] + load("pairs")
    seen = {(tuple(sorted(ev)), claim) for ev, claim, _ in training}
    probes = lessons["heldout"]
    require(all((tuple(sorted(ev)), c) not in seen for ev, c, _ in probes),
            "Training overlap, including reversed lines")
    for name, expected in (("before", (0, 0)), ("after", (100, 75)), ("recheck", (116, 73))):
        report = load(name)
        answers = {}
        correct = 0
        rows = report["heldout"]
        require(len(rows) == report["total"] == len(probes) == 234, name)
        for row, (lines, claim, gold) in zip(rows, probes):
            require([row["evidence"], row["claim"], row["expected"]] == [lines, claim, gold],
                    f"{name} prompt or target")
            hit = row["reply"]["text"] == gold
            require(row["correct"] is hit, f"{name} grade")
            key = (tuple(lines), claim)
            require(answers.setdefault(key, hit) == hit, "Inconsistent repeated answer")
            correct += hit
        require(correct == report["exact"] and len(answers) == 149, name)
        require((correct, sum(answers.values())) == expected, name)
        print(name, f"{correct}/234 rows, {sum(answers.values())}/149 distinct prompts")


def check_codes():
    design = load("fieldstudy-design")
    held = set(design["excluded_unordered_pairs"])
    require(held == {"AB", "BD", "FG", "FI", "GI"}, "Held pair set")
    require(all("".join(sorted(p)) not in held for p in design["allowed_training_pairs"]),
            "Training contains a held pair")
    require(design["parent_sha256"] == digest(DATA / "reader.empress"), "Parent digest")
    for stage, name, target in (("before", "reader", 28), ("after", "fieldstudy", 82)):
        report = load("fieldstudy-" + stage)
        require(report["sha256"] == digest(DATA / (name + ".empress")), "Model digest")
        rows = report["records"]
        require(len(rows) == len(design["test"]) == 140, "Incomplete probes")
        for row, original in zip(rows, design["test"]):
            require(all(row[k] == v for k, v in original.items()), "Changed test")
            require(row["exact"] is (row["generated_ids"] == row["expected_ids"]), "Grade")
        n = sum(r["exact"] for r in rows)
        groups = sum(all(r["exact"] for r in rows[i:i+4]) for i in range(0, 140, 4))
        require(report["scores"]["all"] == [target, 140] and n == target, "Coded count")
        require(report["scores"]["both_orders_both_contexts"] == [groups, 35], "Group score")
        print(stage, f"{n}/140 coded, {groups}/35 complete groups")
    grid = load("fieldstudy-grid")
    require(grid["checkpoint"] == report["sha256"], "Wrong grid checkpoint")
    subset = {tuple(r["lines"] + [r["query"]]): r for r in rows}
    for a, b, claim, gold, project, text, ids, exact in grid["rows"]:
        r = subset.pop((a, b, claim), None)
        require(project is (r is not None), "Incorrect grid membership")
        if project:
            require((gold, text, ids, exact) == (r["expected"], r["reply"], r["generated_ids"],
                                                 r["exact"]), "Contradictory grid row")
    require(not subset, "Missing project probes")


def reproduce(train):
    # Isolation matters. No stale checkpoint or cached answer may stand in for fresh output.
    with tempfile.TemporaryDirectory(prefix="lantern-") as tmp:
        work = Path(tmp)
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(REPO), env.get("PYTHONPATH")]))
        env.pop("PYTHONOPTIMIZE", None)
        for p in (HERE / "source").glob("*.py"):
            shutil.copyfile(p, work / p.name)

        def run(*args):
            subprocess.run([sys.executable, "-B", *args], check=True, cwd=work, env=env)

        def compare(names):
            for name in names:
                require(digest(work / name) == digest(DATA / name), f"Replay differs at {name}")
                print("Matched", name)

        if train:
            run("lesson.py", "train")
            compare(["lessons.json", "before.json", "apprentice.empress", "after.json"])
            run("lesson.py", "invite")
            compare(["invitation.json"])
            run("studio.py")
            compare(["pairs.json", "reader.empress", "recheck.json"])
            run("fieldstudy.py")
            compare(["fieldstudy-design.json", "fieldstudy.empress"])
        else:
            for name in ("lessons.json", "invitation.json", "fieldstudy-design.json",
                         "apprentice.empress", "reader.empress", "fieldstudy.empress"):
                shutil.copyfile(DATA / name, work / name)
            run("lesson.py", "test")
            compare(["after.json"])
            run("fieldstudy.py", "test")
        compare(["fieldstudy-before.json", "fieldstudy-after.json"])
        run("fieldgrid.py")
        compare(["fieldstudy-grid.json"])
        run("invitecheck.py", work, HERE / "evidence")
        run(HERE / "transfer_check.py", work)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--replay", action="store_true", help="run model inference on CPU")
    mode.add_argument("--train", action="store_true", help="retrain from scratch in temporary storage")
    args = parser.parse_args()
    manifest()
    check_rebuild()
    check_text()
    check_codes()
    subprocess.run([sys.executable, "-B", HERE / "field_controls.py",
                    DATA / "fieldstudy-grid.json"], check=True)
    if args.train or args.replay:
        reproduce(args.train)
    print("Lantern checks passed.")
