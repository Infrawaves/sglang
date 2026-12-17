"""Unit tests for the billing ledger's page plan: the page keys of a prompt.

Page keys are billing state kept in Redis and shared by every worker, so a
change of encoding would bill every cached prefix as a new write. The plan is
computed page by page; these tests hold it to the token-by-token encoding it
replaced, pin a few keys, and keep its input checks.
"""

import hashlib
import random
import struct
import unittest
from array import array

import numpy as np

from sglang.srt.cache_accounting.page_cache import (
    _DOMAIN,
    _KEY_PREFIX,
    CacheMediaSpan,
    _text,
    build_page_cache_plan,
    chain_page_digests,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

NS = '{"deployment":"test","model":"m"}'
TOKEN_ERROR = "input_ids must contain unsigned 32-bit integer tokens"
# Page digests of list(range(1000)), and of list(range(600)) with an image over
# tokens 300-555, for user "user" in NS: computed by the token-by-token plan.
_TEXT_PAGES = (
    "62bb65bbbc330ebc36a0f1712821ab7feddcd0c2fd314bb13bca8c8dd8f19711",
    "c81fe469019a635fbd860691a2e1f24b9ab4c643e4666bbc5fcee0bf2475c347",
    "32fac716b2d2fd1b119cd2189580ced32c123c7cc5fc269341ac813028737f0f",
)
_MEDIA_PAGES = (
    _TEXT_PAGES[0],
    "37b479af1619d90b09789a9776e4ffd78efd9345b54e762263c48943efab1bb7",
)


def _per_token_digests(input_ids, domain, identity, spans, page_size):
    """The token-by-token encoding the plan replaced, kept as the reference.

    Same code as before, with the domain as a parameter; returns hex digests.
    """
    page_count = len(input_ids) // page_size
    previous = hashlib.sha256(domain + identity + struct.pack(">Q", page_size)).digest()
    digests = []
    page_hash = None
    span_index = 0
    media_seen = False
    typed_page = False
    for index, token in enumerate(input_ids):
        while span_index < len(spans) and index >= spans[span_index].end:
            span_index += 1
        span = spans[span_index] if span_index < len(spans) else None
        is_media = span is not None and span.start <= index < span.end
        if type(token) is not int or (not is_media and not 0 <= token <= 0xFFFFFFFF):
            raise ValueError(TOKEN_ERROR)
        if index >= page_count * page_size:
            continue
        if index % page_size == 0:
            typed_page = media_seen or (
                span is not None and span.start < index + page_size
            )
            page_domain = b"media-page\x00" if typed_page else b"page\x00"
            page_hash = hashlib.sha256(domain + page_domain + previous)
        if is_media:
            media_seen = True
            if index == span.start:
                page_hash.update(
                    b"m"
                    + struct.pack(">Q", span.end - span.start)
                    + bytes.fromhex(span.digest)
                )
            else:
                page_hash.update(b"c")
        elif typed_page:
            page_hash.update(b"t" + struct.pack(">I", token))
        else:
            page_hash.update(struct.pack(">I", token))
        if (index + 1) % page_size == 0:
            previous = page_hash.digest()
            digests.append(previous.hex())
    return digests


def _reference_keys(input_ids, spans=(), page_size=256):
    identity = _text("cache_user_id", "user") + _text("namespace", NS)
    digests = _per_token_digests(input_ids, _DOMAIN, identity, spans, page_size)
    return tuple(f"{_KEY_PREFIX}:{{{digests[0]}}}:page:{d}" for d in digests)


def _pinned(digests):
    return tuple(f"sglang:cache:v2:{{{digests[0]}}}:page:{d}" for d in digests)


def _replaced(tokens, index, value):
    tokens = list(tokens)
    tokens[index] = value
    return tokens


def _random_case(rng):
    page_size = rng.choice([1, 2, 3, 16, 256, 256, 256])
    length = rng.choice(
        [0, page_size - 1, page_size, page_size + 1, rng.randrange(12 * page_size)]
    )
    edges = (0, 1, 0xFFFFFFFE, 0xFFFFFFFF)
    ids = [
        rng.choice(edges) if rng.random() < 0.05 else rng.randrange(1 << 32)
        for _ in range(length)
    ]
    spans = []
    position = 0
    while length and rng.random() < 0.7:
        start = position + rng.choice([0, 1, rng.randrange(3 * page_size)])
        if rng.random() < 0.3:  # start on a page boundary
            start = max(position, start // page_size * page_size)
        if start >= length:
            break
        size = rng.choice(
            [1, 2, page_size, page_size + 1, rng.randrange(1, 3 * page_size)]
        )
        end = min(length, start + size)
        # Media pad ids may lie outside uint32; only the span identity is hashed.
        pad = rng.choice([-rng.randrange(1, 1 << 40), rng.randrange(1 << 32, 1 << 40)])
        ids[start:end] = [pad] * (end - start)
        spans.append(CacheMediaSpan(start, end, "%064x" % rng.getrandbits(256)))
        position = end + rng.choice([0, 1, page_size])
    return ids, spans, page_size


class TestPagePlan(CustomTestCase):
    def test_page_keys_match_the_token_by_token_encoding(self):
        rng = random.Random(7)
        for case in range(300):
            ids, spans, page_size = _random_case(rng)
            expected = _reference_keys(ids, spans, page_size)
            for tokens in (ids, array("q", ids)):
                with self.subTest(case=case, type=type(tokens).__name__):
                    plan = build_page_cache_plan(
                        tokens, "user", NS, page_size, 300, media_spans=spans
                    )
                    self.assertEqual(plan.page_keys, expected)
                    self.assertEqual(plan.prompt_tokens, len(ids))

    def test_any_domain_matches_the_token_by_token_encoding(self):
        """The theoretical ledger chains pages the same way in its own domain."""
        rng = random.Random(11)
        domain, identity = b"another-domain\x00", _text("namespace", NS)
        for case in range(100):
            ids, spans, page_size = _random_case(rng)
            with self.subTest(case=case):
                digests = chain_page_digests(ids, domain, identity, spans, page_size)
                self.assertEqual(
                    [digest.hex() for digest in digests],
                    _per_token_digests(ids, domain, identity, spans, page_size),
                )

    def test_page_boundaries(self):
        shapes = {
            "empty": (0, []),
            "one short of a page": (255, []),
            "one page": (256, []),
            "one past a page": (257, []),
            "span opens a page": (1024, [(256, 300)]),
            "span closes a page": (1024, [(200, 512)]),
            "span is a page": (1024, [(512, 768)]),
            "span crosses pages": (1024, [(100, 700)]),
            "adjacent spans": (1024, [(10, 20), (20, 30), (30, 600)]),
            "span in the tail": (1100, [(1030, 1090)]),
            "first span in the tail": (1050, [(1024, 1050)]),
            "span ends the prompt": (1024, [(1000, 1024)]),
            "only media": (768, [(0, 768)]),
            "first token": (513, [(0, 1)]),
            "one-token spans": (800, [(i, i + 1) for i in range(0, 800, 97)]),
        }
        rng = random.Random(3)
        for name, (length, bounds) in shapes.items():
            ids = [rng.randrange(1 << 32) for _ in range(length)]
            spans = []
            for start, end in bounds:
                ids[start:end] = [-12345] * (end - start)
                spans.append(
                    CacheMediaSpan(start, end, "%064x" % rng.getrandbits(256))
                )
            for tokens in (ids, array("q", ids)):
                with self.subTest(name=name, type=type(tokens).__name__):
                    plan = build_page_cache_plan(
                        tokens, "user", NS, 256, 300, media_spans=spans
                    )
                    self.assertEqual(plan.page_keys, _reference_keys(ids, spans))

    def test_page_keys_are_pinned(self):
        """Keys outlive releases in Redis: a new encoding re-bills every prefix."""
        text = build_page_cache_plan(list(range(1000)), "user", NS, 256, 300)
        self.assertEqual(text.page_keys, _pinned(_TEXT_PAGES))
        ids = list(range(600))
        ids[300:556] = [-7] * 256
        span = CacheMediaSpan(300, 556, "ab" * 32)
        media = build_page_cache_plan(ids, "user", NS, 256, 300, media_spans=[span])
        self.assertEqual(media.page_keys, _pinned(_MEDIA_PAGES))

    def test_mode_and_ttl_do_not_change_keys(self):
        ids = list(range(1000))
        for ttl, mode in ((300, "implicit"), (3600, "explicit")):
            with self.subTest(ttl=ttl, mode=mode):
                plan = build_page_cache_plan(ids, "user", NS, 256, ttl, mode=mode)
                self.assertEqual(plan.page_keys, _pinned(_TEXT_PAGES))
                self.assertEqual(
                    (plan.prompt_tokens, plan.page_size, plan.ttl_seconds, plan.mode),
                    (1000, 256, ttl, mode),
                )

    def test_accepts_any_sequence_of_ints(self):
        ids = list(range(1000))
        sequences = {
            "tuple": tuple(ids),
            "range": range(1000),
            "signed array": array("q", ids),
            "unsigned array": array("Q", ids),
        }
        for name, tokens in sequences.items():
            with self.subTest(name=name):
                plan = build_page_cache_plan(tokens, "user", NS, 256, 300)
                self.assertEqual(plan.page_keys, _pinned(_TEXT_PAGES))

    def test_rejects_tokens_that_are_not_uint32_ints(self):
        ids = list(range(600))
        media = list(range(600))
        media[300:400] = [-7] * 100
        spans = [CacheMediaSpan(300, 400, "ab" * 32)]
        cases = {
            "bool": (_replaced(ids, 5, True), []),
            "NumPy integer": (_replaced(ids, 5, np.int64(5)), []),
            "NumPy array": (np.array(ids), []),
            "float": (_replaced(ids, 5, 5.0), []),
            "None": (_replaced(ids, 5, None), []),
            "str": (_replaced(ids, 5, "5"), []),
            "negative": (_replaced(ids, 5, -1), []),
            "above uint32": (_replaced(ids, 5, 1 << 32), []),
            "negative in the tail": (_replaced(ids, 599, -1), []),
            "above uint32 in the tail": (_replaced(ids, 599, 1 << 32), []),
            "nested": ([[1, 2]] * 300, []),
            "bool in media": (_replaced(media, 350, True), spans),
            "float in media": (_replaced(media, 350, -7.0), spans),
        }
        for name, (tokens, media_spans) in cases.items():
            with self.subTest(name=name):
                with self.assertRaises(ValueError) as raised:
                    build_page_cache_plan(
                        tokens, "user", NS, 256, 300, media_spans=media_spans
                    )
                self.assertEqual(str(raised.exception), TOKEN_ERROR)

    def test_checks_spans_before_tokens(self):
        tokens = _replaced(range(600), 5, 5.0)
        backwards = CacheMediaSpan(400, 300, "ab" * 32)
        with self.assertRaises(ValueError) as raised:
            build_page_cache_plan(
                tokens, "user", NS, 256, 300, media_spans=[backwards]
            )
        self.assertEqual(str(raised.exception), "Invalid multimodal cache span")


if __name__ == "__main__":
    unittest.main()
