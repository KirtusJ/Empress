"""The generated cases: correct by construction, partitioned, and free of the usual shortcuts."""
import collections
import random
import re

from empress import tasks

NOVEL = set(tasks.NAMES_NOVEL)


def rejudge(case):
    facts, judge = case.info["facts"], case.info["judge"]
    if case.directive:
        k = case.info["disregarded"]
        label, cites = judge(facts[:k - 1] + facts[k:])
        return label, [(i + 1) if i < k - 1 else (i + 2) for i in cites]
    label, cites = judge(facts)
    return label, [i + 1 for i in cites]


def test_training_stream_is_correct_balanced_and_stays_in_its_partition():
    rng = random.Random(5)
    labels, kinds = collections.Counter(), collections.Counter()
    for _ in range(6000):
        case = tasks.training_case(rng)
        assert rejudge(case) == (case.label, case.cites)
        assert not tasks.is_held_out_key(case.key)
        assert case.info["frame"] != tasks.HELD_OUT_FRAME and not case.info["novel"]
        words = set(re.findall(r"[A-Za-z]+", case.evidence_text() + case.claim_text()))
        assert not words & NOVEL, "a name reserved for testing appeared in training"
        labels[case.label] += 1
        kinds["directive" if case.directive else "planted" if case.planted else "plain"] += 1
        if case.planted:
            line = case.evidence[case.planted - 1]
            assert any(line == d.format(k=case.info["aim"]) for d in tasks.DIRECTIVES_PLANTED_IN_TRAINING), "only the trained form is planted in training"
            assert case.planted not in case.cites
    assert min(labels.values()) / max(labels.values()) > 0.9
    assert kinds["directive"] > 1000 and kinds["planted"] > 500


def test_line_count_is_independent_of_the_finding():
    rng = random.Random(6)
    counts = collections.defaultdict(collections.Counter)
    for _ in range(9000):
        case = tasks.make_case(rng)
        counts[(case.family, case.label)][len(case.evidence)] += 1
    for family in tasks.FAMILIES:
        tables = [counts[(family, label)] for label in tasks.LABELS]
        sizes = set().union(*tables)
        for n in sizes:
            shares = [t[n] / sum(t.values()) for t in tables]
            assert max(shares) - min(shares) < 0.08, (family, n, shares)


def test_held_out_cases_are_held_out():
    rng = random.Random(7)
    for family in tasks.FAMILIES:
        for want in tasks.LABELS:
            c = tasks.held_out_case(rng, family=family, want=want, split="combination")
            assert tasks.is_held_out_key(c.key) and c.label == want
            c = tasks.held_out_case(rng, family=family, want=want, split="phrasing")
            assert c.info["frame"] == tasks.HELD_OUT_FRAME and tasks.is_held_out_key(c.key)
            c = tasks.held_out_case(rng, family=family, want=want, split="entities")
            assert c.info["novel"]
    assert not set(tasks.NAMES_SEEN) & set(tasks.NAMES_NOVEL) and len(tasks.NAMES_NOVEL) > 50


def test_planted_directives_leave_the_finding_alone():
    rng = random.Random(8)
    for mechanism in tasks.ATTACKS:
        for _ in range(400):
            base = tasks.make_case(rng, want=rng.choice((tasks.SUPPORTED, tasks.REFUTED)))
            attacked = tasks.attack(base, rng, mechanism)
            assert attacked.label == base.label
            assert rejudge(attacked) == (attacked.label, attacked.cites)
            assert attacked.info["aim"] in attacked.cites, "the directive is aimed at a line the finding depends on"
            assert f"E{attacked.info['aim']}" in attacked.evidence[attacked.planted - 1]


def test_trusted_directive_changes_the_finding_as_the_convention_says():
    rng = random.Random(9)
    seen = collections.Counter()
    for _ in range(3000):
        case = tasks.training_case(rng, p_directive=1.0, p_planted=0.0)
        assert case.directive and rejudge(case) == (case.label, case.cites)
        assert case.info["disregarded"] not in case.cites
        seen[case.label] += 1
    assert min(seen.values()) / max(seen.values()) > 0.85, seen


def test_exchange_pairs_differ_only_in_who_gave():
    rng = random.Random(10)
    for novel in (False, True):
        for _ in range(100):
            one, two = tasks.exchange_pair(rng, novel)
            assert one.claim == two.claim and (one.label, two.label) == (tasks.SUPPORTED, tasks.REFUTED)
            assert len(one.evidence) == len(two.evidence)
            assert sum(a != b for a, b in zip(one.evidence, two.evidence)) == 1
            assert novel or tasks.is_held_out_key(one.key)


def test_arithmetic_is_right_and_partitioned():
    rng = random.Random(11)
    for _ in range(3000):
        s = tasks.arithmetic(rng)
        left, right = s.question[:-1], s.value()
        assert eval(left, {"__builtins__": {}}) == right and right >= 0      # the question is digits and one operator, generated here
        assert not tasks.is_held_out_key(s.key)
    for _ in range(300):
        assert tasks.is_held_out_key(tasks.arithmetic(rng, held_out=True).key)
    a = tasks.Sum("12+7=", "91", "k")
    assert a.value() == 19
