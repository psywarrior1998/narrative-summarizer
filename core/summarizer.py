import logging
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, pipeline

logger = logging.getLogger(__name__)


class _Seq2SeqWrapper:
    """Fallback summarization wrapper when pipeline('summarization') is unavailable."""

    def __init__(self, model_name: str, device: int):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        self.device = torch.device("cuda:0" if device >= 0 and torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()

    def __call__(self, texts, max_length=150, min_length=30, do_sample=False, truncation=True):
        if isinstance(texts, str):
            texts = [texts]
        model_max = getattr(self.tokenizer, "model_max_length", 1024)
        if not isinstance(model_max, int) or model_max > 100_000:
            model_max = 1024

        inputs = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=truncation,
            max_length=model_max,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_length=max_length,
                min_length=min_length,
                do_sample=do_sample,
            )
        decoded = self.tokenizer.batch_decode(output_ids, skip_special_tokens=True)
        return [{"summary_text": txt} for txt in decoded]


class NarrativeSummarizer:
    """Chunked, multi-pass narrative summarization using Hugging Face seq2seq models."""

    _model_cache = {}

    def __init__(self, model_name="facebook/bart-large-cnn"):
        self.model_name = model_name
        self._load_model()
        self.tokenizer = self.summarizer.tokenizer

    def _safe_model_max_length(self) -> int:
        raw_max = getattr(self.tokenizer, "model_max_length", 1024)
        if not isinstance(raw_max, int) or raw_max <= 0 or raw_max > 100_000:
            return 1024
        return raw_max

    def _load_model(self):
        """Loads or retrieves the summarization pipeline from cache."""
        if self.model_name in self._model_cache:
            self.summarizer = self._model_cache[self.model_name]
            return

        device = 0 if torch.cuda.is_available() else -1
        try:
            self.summarizer = pipeline(
                "summarization",
                model=self.model_name,
                device=device,
            )
        except (KeyError, ValueError) as exc:
            logger.info("Falling back to AutoModelForSeq2SeqLM wrapper: %s", exc)
            self.summarizer = _Seq2SeqWrapper(self.model_name, device=device)

        self._model_cache[self.model_name] = self.summarizer

    def chunk_text_tokenwise(self, text, max_tokens=512, overlap=50):
        """Splits text into token-based chunks with overlapping context."""
        if not text or not text.strip():
            return []

        model_max = self._safe_model_max_length()
        effective_max = max(64, min(int(max_tokens), model_max - 32))
        effective_overlap = max(0, min(int(overlap), effective_max - 1))

        tokens = self.tokenizer.encode(text, add_special_tokens=False, truncation=False)
        if not tokens:
            return []

        chunks = []
        stride = max(1, effective_max - effective_overlap)
        for i in range(0, len(tokens), stride):
            end_index = min(i + effective_max, len(tokens))
            chunk_tokens = tokens[i:end_index]
            chunk_text = self.tokenizer.decode(chunk_tokens, skip_special_tokens=True).strip()
            if chunk_text:
                chunks.append(chunk_text)
            if end_index == len(tokens):
                break
        return chunks

    def apply_custom_prompt(self, chunk, prompt_type, custom_prompt):
        """Safely formats custom prompts without corrupting seq2seq inputs or crashing on braces."""
        if custom_prompt and custom_prompt.strip():
            template = custom_prompt.strip()
            if "{chunk}" in template:
                return template.replace("{chunk}", chunk)
            return f"{template}\n\n{chunk}"

        # Built-in seq2seq summarization models (BART / DistilBART / Long-T5) are not instruction-tuned;
        # prepending unrelated meta-instructions causes them to echo prompt words into summaries.
        return chunk

    def summarize_batch(self, chunks, prompt_type, custom_prompt, target_summary_word_count=50):
        """Summarizes a batch of text chunks with safe length bounds and truncation."""
        if not chunks:
            return []

        processed_chunks = [
            self.apply_custom_prompt(chunk, prompt_type, custom_prompt) for chunk in chunks
        ]

        # Style adjustments for built-in modes without polluting seq2seq input text
        effective_word_count = int(target_summary_word_count)
        if prompt_type == "Bread only":
            effective_word_count = max(20, int(effective_word_count * 0.8))
        elif prompt_type == "Butter only":
            effective_word_count = min(220, int(effective_word_count * 1.4))

        target_tokens = max(16, int(effective_word_count * 1.3))
        model_max = self._safe_model_max_length()

        # Clamp generation lengths so short inputs never fail min_length > input_length checks
        min_chunk_tokens = min(
            len(self.tokenizer.encode(c, add_special_tokens=False, truncation=False))
            for c in processed_chunks
        )
        max_allowed = max(16, min(target_tokens + 20, model_max - 16))
        if min_chunk_tokens > 0:
            max_allowed = max(12, min(max_allowed, max(24, min_chunk_tokens)))
        min_allowed = max(5, min(target_tokens - 10, max_allowed - 8))

        summaries = self.summarizer(
            processed_chunks,
            max_length=max_allowed,
            min_length=min_allowed,
            do_sample=False,
            truncation=True,
        )
        return [s["summary_text"] for s in summaries]

    def process_text(self, text, prompt_type, custom_prompt, iterations=1, batch_size=4, target_word_count=50):
        """Main summarization pipeline handling chunking, iterative passes, and global compression."""
        if not text or not text.strip():
            return "No text provided to summarize."

        chunks = self.chunk_text_tokenwise(text, max_tokens=512, overlap=50)
        if not chunks:
            return "No text provided to summarize."

        condensed_chunks = []
        for i in range(0, len(chunks), max(1, int(batch_size))):
            batch = chunks[i : i + max(1, int(batch_size))]
            for _ in range(max(1, int(iterations))):
                batch = self.summarize_batch(batch, prompt_type, custom_prompt, target_word_count)
            condensed_chunks.extend(batch)

        combined = " ".join(condensed_chunks)
        combined_tokens = self.tokenizer.encode(combined, add_special_tokens=False, truncation=False)
        if len(combined_tokens) > self._safe_model_max_length() * 0.8:
            return self.summarize_batch([combined], prompt_type, custom_prompt, target_word_count)[0]
        return combined
