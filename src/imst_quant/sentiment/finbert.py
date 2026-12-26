"""FinBERT sentiment analysis module (SENT-U01) - production upgrade.

This module provides financial sentiment analysis using the FinBERT model,
a BERT-based model fine-tuned on financial text for sentiment classification.

Classes:
    FinBERTScore: Named tuple containing sentiment score and probabilities.
    FinBERTAnalyzer: Sentiment analyzer using FinBERT with TextBlob fallback.

Example:
    >>> analyzer = FinBERTAnalyzer()
    >>> score = analyzer.analyze("The stock market showed strong gains today")
    >>> -1 <= score.sentiment_score <= 1
    True
"""

from typing import List, NamedTuple, Sequence, Tuple

import structlog

logger = structlog.get_logger()

_NEUTRAL_PROBS = (0.0, 1.0, 0.0)


class FinBERTScore(NamedTuple):
    """Named tuple for FinBERT sentiment analysis output.

    Attributes:
        sentiment_score: Polarity score from -1 (negative) to 1 (positive).
        probs: Tuple of (negative, neutral, positive) probabilities.
        method: String indicating which method produced the score: "finbert",
            "textblob_fallback", or "empty" for text with nothing to score.
    """

    sentiment_score: float
    probs: Tuple[float, float, float]
    method: str = "finbert"


class FinBERTAnalyzer:
    """Financial sentiment from FinBERT, scored as P(positive) - P(negative).

    The model is loaded on first use (downloaded once by transformers).

    Attributes:
        model_name: HuggingFace model identifier or local path.
        batch_size: Texts scored per forward pass.
        fallback: Score with TextBlob when the model cannot be loaded. When
            False, the loading error is raised instead.

    Example:
        >>> analyzer = FinBERTAnalyzer()
        >>> result = analyzer.analyze("Revenue exceeded expectations")
        >>> print(result.method)  # 'finbert' or 'textblob_fallback'
    """

    def __init__(
        self,
        model_name: str = "ProsusAI/finbert",
        batch_size: int = 32,
        fallback: bool = True,
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be at least 1, got {batch_size}")
        self.model_name = model_name
        self.batch_size = batch_size
        self.fallback = fallback
        self._model = None
        self._tokenizer = None
        self._label_order: List[int] = []
        self._load_failed = False

    def _load(self) -> bool:
        """Load the model once; return False when falling back to TextBlob."""
        if self._model is not None:
            return True
        if self._load_failed:
            return False
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
            # FinBERT checkpoints disagree on label order, so go by name.
            index = {str(v).lower(): int(k) for k, v in model.config.id2label.items()}
            missing = {"negative", "neutral", "positive"} - index.keys()
            if missing:
                raise ValueError(
                    f"{self.model_name} is not a sentiment model: no {sorted(missing)} label"
                )
        except Exception as e:
            if not self.fallback:
                raise
            logger.warning("finbert_unavailable_using_textblob", error=str(e))
            self._load_failed = True
            return False
        self._label_order = [index[k] for k in ("negative", "neutral", "positive")]
        self._tokenizer = tokenizer
        self._model = model.eval()
        return True

    def analyze(self, text: str) -> FinBERTScore:
        """Analyze sentiment of the given text.

        Args:
            text: The text to analyze for sentiment.

        Returns:
            FinBERTScore containing sentiment score, probabilities, and method used.
        """
        return self.analyze_batch([text])[0]

    def analyze_batch(self, texts: Sequence[str]) -> List[FinBERTScore]:
        """Score many texts, in order. Text past the model's 512 tokens is ignored.

        Args:
            texts: Texts to score. Blank or missing ones score neutral.

        Returns:
            One FinBERTScore per input.
        """
        scores = [FinBERTScore(0.0, _NEUTRAL_PROBS, "empty")] * len(texts)
        todo = [i for i, t in enumerate(texts) if isinstance(t, str) and t.strip()]
        if not todo:
            return scores
        if not self._load():
            for i in todo:
                scores[i] = _textblob_score(texts[i])
            return scores

        import torch

        # Similar lengths together, so short posts are not padded to the longest one.
        todo.sort(key=lambda i: len(texts[i]))
        for start in range(0, len(todo), self.batch_size):
            batch = todo[start : start + self.batch_size]
            inputs = self._tokenizer(
                [texts[i] for i in batch],
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            with torch.inference_mode():
                probs = self._model(**inputs).logits.softmax(dim=-1)
            for i, (neg, neu, pos) in zip(batch, probs[:, self._label_order].tolist()):
                scores[i] = FinBERTScore(pos - neg, (neg, neu, pos), "finbert")
        return scores


def _textblob_score(text: str) -> FinBERTScore:
    from textblob import TextBlob

    p = float(TextBlob(text).sentiment.polarity)
    return FinBERTScore(p, (max(0.0, -p), 1.0 - abs(p), max(0.0, p)), "textblob_fallback")
