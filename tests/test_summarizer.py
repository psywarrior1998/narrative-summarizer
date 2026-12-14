import types
from unittest.mock import patch

from core.summarizer import NarrativeSummarizer


class _DummyTokenizer:
    model_max_length = 1024

    def encode(self, text, add_special_tokens=False, truncation=False):
        return text.split()

    def decode(self, tokens, skip_special_tokens=True):
        return " ".join(tokens)


class _DummyPipeline:
    def __init__(self):
        self.tokenizer = _DummyTokenizer()
        self.calls = []

    def __call__(self, texts, max_length=150, min_length=50, do_sample=False, truncation=True):
        self.calls.append(
            {
                "texts": texts,
                "max_length": max_length,
                "min_length": min_length,
                "truncation": truncation,
            }
        )
        return [{"summary_text": f"summary({len(t.split())}w)"} for t in texts]


def test_chunking_and_prompt_safety(monkeypatch):
    dummy = _DummyPipeline()
    NarrativeSummarizer._model_cache.clear()
    with patch("core.summarizer.pipeline", return_value=dummy):
        s = NarrativeSummarizer("facebook/bart-large-cnn")

    # Empty / whitespace text
    assert s.chunk_text_tokenwise("   ") == []
    assert s.process_text("   ", "Bread only", None) == "No text provided to summarize."

    # Built-in prompt modes should not inject prompt instructions into seq2seq chunks
    assert s.apply_custom_prompt("hello world", "Butter only", None) == "hello world"

    # Custom prompt with braces and missing {chunk} should not crash or drop chunk
    out = s.apply_custom_prompt("story text", "Custom Prompt", "JSON {key} prefix:")
    assert "story text" in out
    assert "JSON {key} prefix:" in out


def test_summarize_clamps_lengths_and_passes_truncation():
    dummy = _DummyPipeline()
    NarrativeSummarizer._model_cache["dummy"] = dummy
    s = NarrativeSummarizer("dummy")
    res = s.summarize_batch(["short text here"], "Bread only", None, target_summary_word_count=200)
    assert res == ["summary(3w)"]
    call = dummy.calls[0]
    assert call["truncation"] is True
    assert call["min_length"] < call["max_length"]
