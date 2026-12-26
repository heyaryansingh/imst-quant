"""FinBERT scoring, run on a tiny local BERT so nothing is downloaded."""

import json

import polars as pl
import pytest
import torch

from imst_quant.cli import create_parser
from imst_quant.sentiment import pipeline
from imst_quant.sentiment.finbert import FinBERTAnalyzer

WORDS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "up", "down", "flat"]


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory):
    """A BERT whose label order matches ProsusAI/finbert: positive, negative, neutral."""
    from transformers import BertConfig, BertForSequenceClassification, BertTokenizer

    path = tmp_path_factory.mktemp("finbert")
    (path / "vocab.txt").write_text("\n".join(WORDS))
    BertTokenizer(str(path / "vocab.txt")).save_pretrained(path)
    torch.manual_seed(0)
    BertForSequenceClassification(BertConfig(
        vocab_size=len(WORDS), hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
        intermediate_size=16, num_labels=3,
        id2label={0: "positive", 1: "negative", 2: "neutral"},
        label2id={"positive": 0, "negative": 1, "neutral": 2},
    )).save_pretrained(path)
    return str(path)


def test_probabilities_follow_label_names(tiny_model):
    analyzer = FinBERTAnalyzer(tiny_model, fallback=False)
    score = analyzer.analyze("up up")
    raw = analyzer._model(**analyzer._tokenizer("up up", return_tensors="pt"))
    pos, neg, neu = raw.logits.softmax(-1)[0].tolist()
    assert score.method == "finbert"
    assert score.probs == pytest.approx((neg, neu, pos), abs=1e-5)
    assert score.sentiment_score == pytest.approx(pos - neg, abs=1e-5)


def test_batches_keep_input_order_and_blanks(tiny_model):
    texts = ["up down flat up", "", "down", None, "flat " * 900, "up"]
    analyzer = FinBERTAnalyzer(tiny_model, batch_size=2, fallback=False)
    batched = analyzer.analyze_batch(texts)
    assert [s.method for s in batched] == [
        "finbert", "empty", "finbert", "empty", "finbert", "finbert"
    ]
    for i in (0, 2, 4, 5):
        assert batched[i].sentiment_score == pytest.approx(
            analyzer.analyze(texts[i]).sentiment_score, abs=1e-5
        )
    assert analyzer.analyze_batch([]) == []


def test_missing_model_falls_back_or_raises(tmp_path):
    missing = str(tmp_path / "nope")
    score = FinBERTAnalyzer(missing).analyze("great results")
    assert score.method == "textblob_fallback" and score.sentiment_score > 0
    assert sum(score.probs) == pytest.approx(1.0)
    with pytest.raises(Exception):
        FinBERTAnalyzer(missing, fallback=False).analyze("great results")


def _silver(root, day):
    out = root / "reddit" / f"date={day}"
    out.mkdir(parents=True)
    pl.DataFrame({
        "author_id": ["a", "b"], "date": [day] * 2, "cleaned_text": ["up up", "down"],
        "entity_links": [json.dumps([{"asset_id": "AAPL", "confidence": 1.0}]), "[]"],
    }).write_parquet(out / "posts_enriched.parquet")


def test_pipeline_scores_with_finbert(tiny_model, tmp_path, monkeypatch):
    monkeypatch.setattr(
        pipeline, "FinBERTAnalyzer", type("Tiny", (FinBERTAnalyzer,), {
            "__init__": lambda self, **kw: FinBERTAnalyzer.__init__(self, tiny_model, **kw)
        })
    )
    _silver(tmp_path, "2024-01-02")
    out = tmp_path / "s.parquet"
    pipeline.silver_to_sentiment(tmp_path, out, model="finbert")
    row = pl.read_parquet(out).row(0, named=True)
    expected = FinBERTAnalyzer(tiny_model).analyze("up up").sentiment_score
    assert row["sentiment_index"] == pytest.approx(expected, abs=1e-5)
    assert (row["post_count"], row["model"]) == (1, "finbert")


def test_single_day_run_refuses_to_mix_models(tmp_path):
    out = tmp_path / "s.parquet"
    _silver(tmp_path, "2024-01-02")
    pl.DataFrame({  # history written before the model column existed
        "date": ["2024-01-01"], "asset_id": ["AAPL"], "sentiment_index": [0.1], "post_count": [1],
    }).write_parquet(out)
    pipeline.silver_to_sentiment(tmp_path, out, date="2024-01-02")
    assert pl.read_parquet(out)["model"].to_list() == ["textblob"] * 2
    frame = pl.read_parquet(out).with_columns(model=pl.lit("finbert"))
    frame.write_parquet(out)
    _silver(tmp_path, "2024-01-03")
    with pytest.raises(ValueError, match="finbert"):
        pipeline.silver_to_sentiment(tmp_path, out, date="2024-01-03")
    assert pl.read_parquet(out).equals(frame)


def test_unknown_model_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        pipeline.silver_to_sentiment(tmp_path, tmp_path / "s.parquet", model="vader")
    assert create_parser().parse_args(["analyze", "--sentiment"]).sentiment_model == "textblob"
