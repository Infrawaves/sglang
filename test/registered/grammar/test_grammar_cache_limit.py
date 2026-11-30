import unittest
from unittest.mock import MagicMock, patch

from sglang.srt.constrained.base_grammar_backend import (
    BaseGrammarBackend,
    BaseGrammarObject,
)
from sglang.srt.environ import envs


class _DummyGrammarObject(BaseGrammarObject):
    def __init__(self, tag: str):
        super().__init__()
        self.tag = tag

    def copy(self):
        return _DummyGrammarObject(self.tag)


class TestGrammarCacheLimit(unittest.TestCase):
    def test_base_grammar_backend_lru_eviction(self):
        with envs.SGLANG_GRAMMAR_CACHE_MAX_SIZE.override(2):
            backend = BaseGrammarBackend()
            g1 = _DummyGrammarObject("g1")
            g2 = _DummyGrammarObject("g2")
            g3 = _DummyGrammarObject("g3")

            backend.set_cache(("structural_tag", "k1"), g1)
            backend.set_cache(("structural_tag", "k2"), g2)
            # Touch k1 so k2 becomes the least recently used entry.
            val, hit = backend.get_cached_or_future_value(
                ("structural_tag", "k1"), require_reasoning=False
            )
            self.assertTrue(hit)
            self.assertEqual(val.tag, "g1")

            backend.set_cache(("structural_tag", "k3"), g3)
            self.assertEqual(
                list(backend.cache.keys()),
                [("structural_tag", "k1"), ("structural_tag", "k3")],
            )
            backend.executor.shutdown(wait=False)

    def test_base_grammar_backend_zero_disables_cache(self):
        with envs.SGLANG_GRAMMAR_CACHE_MAX_SIZE.override(0):
            backend = BaseGrammarBackend()
            backend.set_cache(("structural_tag", "k1"), _DummyGrammarObject("g1"))
            self.assertEqual(len(backend.cache), 0)
            backend.executor.shutdown(wait=False)

    def test_xgrammar_backend_passes_cache_limit_bytes(self):
        from sglang.srt.constrained import xgrammar_backend

        mock_tok = MagicMock()
        mock_tok.init_xgrammar.return_value = (MagicMock(), None)

        with (
            envs.SGLANG_XGRAMMAR_CACHE_LIMIT_MB.override(128),
            patch.object(xgrammar_backend, "GrammarCompiler") as mock_compiler,
        ):
            backend = xgrammar_backend.XGrammarGrammarBackend(
                tokenizer=mock_tok, vocab_size=1024
            )
            first_call = mock_compiler.call_args_list[0]
            self.assertTrue(first_call.kwargs["cache_enabled"])
            self.assertEqual(first_call.kwargs["cache_limit_bytes"], 128 * 1024 * 1024)
            backend.executor.shutdown(wait=False)

        with (
            envs.SGLANG_XGRAMMAR_CACHE_LIMIT_MB.override(0),
            patch.object(xgrammar_backend, "GrammarCompiler") as mock_compiler,
        ):
            backend = xgrammar_backend.XGrammarGrammarBackend(
                tokenizer=mock_tok, vocab_size=1024
            )
            first_call = mock_compiler.call_args_list[0]
            self.assertFalse(first_call.kwargs["cache_enabled"])
            self.assertEqual(first_call.kwargs["cache_limit_bytes"], 0)
            backend.executor.shutdown(wait=False)


if __name__ == "__main__":
    unittest.main()
