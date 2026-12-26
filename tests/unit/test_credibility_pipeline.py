"""Brigade detection, manipulation risk and the analyze --credibility command."""

import json

import polars as pl
import pytest

from imst_quant.cli import main
from imst_quant.credibility import (
    AuthorProfiler,
    compute_credibility_scores,
    detect_brigade,
    get_manipulation_risk,
    run_credibility_pipeline,
)
from imst_quant.credibility.pipeline import DELETED_AUTHOR_ID

DAY = 86400


def _posts(rows):
    return pl.DataFrame(rows, schema=["author_id", "asset", "created_utc"], orient="row")


def test_repeat_partners_are_flagged_and_bystanders_are_not():
    rows = []
    for d in range(4):
        rows += [("x", "GME", d * DAY), ("y", "GME", d * DAY + 600)]
    rows += [("x", "GME", 10 * DAY)]  # one solo post
    rows += [("bystander", "GME", 300), ("other_asset", "AAPL", 300)]
    assert detect_brigade(_posts(rows)) == {"x": pytest.approx(0.8), "y": 1.0}


def test_one_busy_hour_is_not_a_brigade():
    rows = [(f"a{i}", "NVDA", i * 60) for i in range(20)]
    # A single post naming many assets is still a single joint post.
    rows += [(a, s, 5 * DAY) for a in ("p", "q") for s in ("A", "B", "C", "D")]
    assert detect_brigade(_posts(rows)) == {}


def test_brigade_raises_manipulation_risk():
    creds = {"a": 0.8, "b": 0.6}
    assert get_manipulation_risk(creds, {}) == pytest.approx(0.3)
    assert get_manipulation_risk(creds, {"a": 1.0}) == pytest.approx(0.7)


def test_new_author_is_not_called_a_bot_for_posting_once():
    df = pl.DataFrame({"author_id": ["n"], "created_utc": [0.0], "cleaned_text": ["x" * 80]})
    assert AuthorProfiler().build_profile("n", df).bot_probability == 0.0
    same_hour = pl.DataFrame({
        "author_id": ["b"] * 10,
        "created_utc": [float(d * DAY) for d in range(10)],
        "cleaned_text": ["x" * 80] * 10,
    })
    profile = AuthorProfiler().build_profile("b", same_hour)
    assert profile.bot_probability == pytest.approx(0.3)
    assert profile.avg_posts_per_day == pytest.approx(10 / 9)


def _silver(root):
    links = json.dumps([{"asset_id": "GME", "confidence": 1.0}])
    for d in range(3):
        out = root / "reddit" / f"date=2024-01-0{d + 1}"
        out.mkdir(parents=True)
        pl.DataFrame({
            "author_id": ["x", "y", DELETED_AUTHOR_ID],
            "created_utc": [float(d * DAY), float(d * DAY + 60), float(d * DAY + 90)],
            "cleaned_text": ["z" * 80] * 3,
            "entity_links": [links] * 3,
        }).write_parquet(out / "posts_enriched.parquet")


def test_pipeline_writes_scores_and_ignores_deleted_accounts(tmp_path):
    _silver(tmp_path / "silver")
    risk = run_credibility_pipeline(tmp_path / "silver", tmp_path / "out")
    assert risk.row(0) == ("GME", 2, 2, 1.0)
    authors = pl.read_parquet(tmp_path / "out/author_credibility.parquet")
    assert authors["author_id"].to_list() == ["x", "y"]
    assert (tmp_path / "out/asset_manipulation_risk.parquet").exists()
    assert set(compute_credibility_scores(tmp_path / "silver")) == {"x", "y"}


def test_analyze_credibility_command(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["imst", "analyze", "--credibility"])
    assert main() == 0
    assert "Skipped" in capsys.readouterr().out
    _silver(tmp_path / "data/silver")
    assert main() == 0
    out = capsys.readouterr().out
    assert "GME" in out and "failed" not in out
