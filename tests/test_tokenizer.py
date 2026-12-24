"""The tokenizer: lossless on every input, and unable to produce a control token."""
import itertools
import random
import time

import pytest

from empress import tokenizer as tok


def assert_sound(t: tok.Tokenizer, data: bytes) -> list[int]:
    """The property every input must satisfy. Used by the tests and by the planted-fault check below."""
    ids = t.encode(data)
    assert t.decode(ids) == data
    assert not any(tok.is_control(i) for i in ids)
    assert all(0 <= i < t.vocab_size for i in ids)
    return ids


def test_every_string_of_up_to_two_bytes(small_tokenizer):
    for a in range(256):
        assert_sound(small_tokenizer, bytes([a]))
        for b in range(256):
            assert_sound(small_tokenizer, bytes([a, b]))
    assert small_tokenizer.encode(b"") == []


def test_strings_built_from_the_vocabulary_and_control_names(small_tokenizer):
    rng = random.Random(1)
    words = [small_tokenizer.token_bytes(i) for i in range(small_tokenizer.vocab_size) if not tok.is_control(i)]
    names = [f"<{n}>".encode() for n in tok.CONTROL_NAMES] + [f"<|{n}|>".encode() for n in tok.CONTROL_NAMES] + [b"<|endoftext|>", b"</s>", b"<s>", b"[INST]"]
    for _ in range(4000):
        parts = [rng.choice(words) if rng.random() < 0.7 else rng.choice(names) for _ in range(rng.randrange(1, 30))]
        assert_sound(small_tokenizer, b"".join(parts))
    for name in names:
        ids = assert_sound(small_tokenizer, name)
        assert len(ids) >= 2, "a control name is spelled out byte by byte or merge by merge, never one token"


def test_random_bytes(small_tokenizer):
    rng = random.Random(2)
    for _ in range(3000):
        assert_sound(small_tokenizer, rng.randbytes(rng.randrange(0, 300)))


def test_a_faulty_encoder_is_caught(small_tokenizer):
    """The property check must be able to fail: plant the classic fault (a control name encodes to its token)."""
    class Faulty(tok.Tokenizer):
        def encode(self, data):
            if data == b"<eos>":
                return [tok.EOS]
            return super().encode(data)

    faulty = Faulty(small_tokenizer.merges)
    with pytest.raises(AssertionError):
        assert_sound(faulty, b"<eos>")


def test_digits_and_punctuation_are_always_single_tokens(small_tokenizer):
    ids = small_tokenizer.encode(b"347+85=432, 3fa9c1.")
    for token in ids:
        raw = small_tokenizer.token_bytes(token)
        if any(c in b"0123456789+=,." for c in raw):
            assert len(raw) == 1
    for i in range(tok.FIRST_MERGE, small_tokenizer.vocab_size):
        raw = small_tokenizer.token_bytes(i)
        body = raw[1:] if raw[:1] == b" " else raw
        assert body and all(tok.is_letter(c) for c in body), raw
        assert len(raw) <= tok.MAX_RUN + 1


def test_encoding_time_is_linear_in_hostile_input(small_tokenizer):
    for sample in (b"a" * 400_000, b" a" * 200_000, bytes([200]) * 400_000, b"th" * 200_000):
        started = time.perf_counter()
        ids = small_tokenizer.encode(sample)
        assert time.perf_counter() - started < 5.0
        assert small_tokenizer.decode(ids) == sample


def test_training_does_not_depend_on_document_order():
    docs = [b"the cat sat on the mat " * 20, b"a theory of the thing " * 20, b"there and then " * 20]
    first = tok.train(docs, 330).merges
    for order in itertools.permutations(docs):
        assert tok.train(list(order), 330).merges == first


@pytest.mark.parametrize("merges", [
    [(256, 97)],                 # a control token as a part
    [(97, 258)],
    [(272, 97)],                 # refers to itself
    [(97, 98), (300, 97)],       # refers to a later token
    [(97, 98), (97, 98)],        # the same pair twice
    [(97,)],                     # not a pair
    [(-1, 97)],
    [(97, 70000)],
])
def test_invalid_merges_are_rejected(merges):
    with pytest.raises(ValueError):
        tok.Tokenizer(merges)


def test_a_merge_cannot_outgrow_a_piece():
    merges, last = [], 97
    for i in range(30):          # a + a, (aa) + a, ... grows by one byte each time
        merges.append((last, 97))
        last = tok.FIRST_MERGE + i
    with pytest.raises(ValueError):
        tok.Tokenizer(merges)


def test_encode_takes_bytes_only(small_tokenizer):
    with pytest.raises(TypeError):
        small_tokenizer.encode("text")
