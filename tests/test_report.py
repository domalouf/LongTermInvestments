"""Tests for the static-artifact renderer (no network / SEC data)."""

from __future__ import annotations

import io
import json
import re

import numpy as np
import pandas as pd
import pytest

import lti  # noqa: F401  (configures secfsdstools)
from lti import report


@pytest.fixture
def ranked() -> pd.DataFrame:
    """A rank_undervalued()-shaped frame: cik index, the published columns."""
    return pd.DataFrame(
        {
            "rank": [1, 2],
            "ticker": ["AAA", "BBB"],
            "company": ["Alpha Inc", "Beta & Co <LLC>"],
            "price": [10.0, 20.0],
            "fair_value_est": [25.0, 22.0],
            "fair_value_est_upside": [1.5, 0.1],
            "pe_norm": [8.0, np.nan],
            "dividend_yield": [0.042, 0.0],
            "profit_years": [5.0, 4.0],
            "share_growth": [-0.021, 0.064],
            "f_score": [8.0, 3.0],
            "revenue_cagr": [0.06, -0.02],
            "fcf_conversion": [0.9, np.nan],
            "debt_to_equity": [0.5, 1.2],
        },
        index=pd.Index([101, 202], name="cik"),
    )


@pytest.fixture
def empty() -> pd.DataFrame:
    return pd.DataFrame(columns=report.VIEW_COLUMNS)


def test_build_view_drops_missing_and_resets_index(ranked):
    view = report.build_view(ranked.drop(columns=["fcf_conversion"]))
    assert "fcf_conversion" not in view.columns
    assert list(view.columns) == [c for c in report.VIEW_COLUMNS if c != "fcf_conversion"]
    assert list(view.index) == [0, 1]


def test_dividend_yield_renders_as_a_percent_and_a_non_payer_as_a_dash(ranked):
    html = report.render_html(ranked, asof="2026-09-05", params={})
    # the yield lives in the opened row's figures, beside P/E and the rest
    assert "<dt>Dividend yield</dt><dd>4.2%</dd>" in html
    assert "<dt>Dividend yield</dt><dd>&mdash;</dd>" in html
    assert ">0.0%<" not in html  # BBB pays nothing, so it gets a dash


def test_html_explains_every_model(ranked):
    """The published page carries the equations, not just the ranked numbers."""
    import html as html_mod

    from lti.valuation import MODEL_DOCS, MODELS

    page = report.render_html(ranked, asof="2026-09-05", params={})
    assert '<section class="models-sec">' in page
    assert page.index('class="list"') < page.index('class="models-sec"')  # the list comes first
    for m in MODELS:
        doc = MODEL_DOCS[m]
        assert f"<h3>{doc.label}</h3>" in page
        # everything about an equation is on the page, not behind a hover
        card = page[page.index(f"<h3>{doc.label}</h3>"):]
        assert card.index(html_mod.escape(doc.formula)) < card.index(html_mod.escape(doc.misleads))
        assert html_mod.escape(doc.at_defaults) in page
        assert html_mod.escape(doc.misleads) in page
    assert "√(22.5 × EPS × book value per share)" in page


def test_cli_explains_every_model(capsys):
    """`lti explain-models` prints the equations for anyone not using the GUI."""
    import argparse

    from lti.cli import cmd_explain_models
    from lti.valuation import MODEL_DOCS, MODELS

    cmd_explain_models(argparse.Namespace(width=92))
    out = capsys.readouterr().out
    for m in MODELS:
        assert MODEL_DOCS[m].label in out
        assert MODEL_DOCS[m].formula in out  # formulas print unwrapped
        assert m in out  # the column name, so the output maps onto the data


def test_build_payload_shape_and_null_coercion(ranked):
    payload = report.build_payload(ranked, asof="2026-09-05", params={"top_n": 2})
    assert payload["asof"] == "2026-09-05"
    assert payload["params"] == {"top_n": 2}
    assert payload["count"] == 2
    assert payload["generated_utc"].endswith("+00:00")
    assert payload["rows"][0]["ticker"] == "AAA"
    # NaN must serialize as JSON null, not the string "NaN"
    assert payload["rows"][1]["pe_norm"] is None
    json.dumps(payload)  # must not raise


def test_build_payload_empty(empty):
    payload = report.build_payload(empty, asof="2026-09-05")
    assert payload["count"] == 0
    assert payload["rows"] == []


def test_render_csv_roundtrips(ranked):
    back = pd.read_csv(io.StringIO(report.render_csv(ranked)))
    assert len(back) == 2
    assert list(back["ticker"]) == ["AAA", "BBB"]
    assert pd.isna(back.loc[1, "pe_norm"])


def test_render_html_is_self_contained_and_escaped(ranked):
    doc = report.render_html(ranked, asof="2026-09-05", params={"market_cap_min": 2e9})
    assert "<script" not in doc.lower()
    assert "http://" not in doc and "https://" not in doc  # no external resources
    assert "2026-09-05" in doc
    assert "Alpha Inc" in doc
    assert "Beta &amp; Co &lt;LLC&gt;" in doc  # company name HTML-escaped
    assert "Beta & Co <LLC>" not in doc
    assert "+150%" in doc  # upside formatting
    assert "$25.00" in doc
    assert "Not investment advice." in doc
    assert "market cap &ge; $2,000M" in doc
    assert "+6%" in doc and "90%" in doc  # revenue growth, cash conversion


def test_render_html_says_not_advice_before_the_table(ranked, empty):
    """A skinny header says it in a tag before the list; the full notice is in the footer."""
    doc = report.render_html(ranked, asof="2026-09-05")
    assert '<span class="tag">Not investment advice</span>' in doc
    assert doc.index('class="tag"') < doc.index('class="list"')
    assert '<p class="notice"><strong>Not investment advice.</strong>' in doc
    assert 'class="tag"' in report.render_html(empty, asof="2026-09-05")


def test_the_header_says_how_to_read_the_marks_before_the_list(ranked):
    """Above the list: the title, one paragraph on what a line means, the dates, and the legend."""
    doc = report.render_html(ranked, asof="2026-09-05", params={"market_cap_min": 2e9})
    above = doc[doc.index("<body>"):doc.index('class="list"')]
    assert above.count('<p class="lede">') == 1
    assert '<time datetime="2026-09-05">5 Sep 2026</time>' in above
    assert 'class="legend"' in above and "Price" in above and "Fair value, the mean of the models" in above


def test_published_pages_load_fonts_from_beside_them(tmp_path, ranked):
    """The site's Content-Security-Policy allows fonts from itself, not data: URIs."""
    report.write_artifacts(ranked, tmp_path, asof="2026-09-05")
    for page in ("index.html", "record.html"):
        doc = (tmp_path / page).read_text()
        urls = re.findall(r"url\(([^)]*)\)", doc)
        assert urls and "data:" not in doc
        assert all((tmp_path / u).is_file() for u in urls)
    assert (tmp_path / "fonts" / "OFL.txt").is_file()  # the licence travels with the fonts


def test_a_page_on_its_own_carries_its_fonts(ranked):
    doc = report.render_html(ranked, asof="2026-09-05")
    assert '@font-face { font-family: "Public Sans"' in doc
    assert "url(data:font/woff2;base64," in doc


def test_each_row_draws_price_fair_value_and_every_model_on_one_log_scale(ranked):
    """A dot at the price, a ring at the fair value, the gap between them, and a tick per model
    that produced a positive value — so the spread between the models is on the page."""
    r = ranked.assign(graham_number=[21.0, 12.0], epv_value=[22.0, 11.0], dcf_value=[30.0, np.nan],
                      lynch_fair_value=[20.0, 0.0])
    doc = report.render_html(r, asof="2026-09-05")
    aaa = doc[doc.index('id="why-AAA"'):doc.index("</summary>", doc.index('id="why-AAA"'))]
    plot = aaa[aaa.index('class="plot"'):]
    assert plot.count('class="dot"') == 1 and plot.count('class="ring"') == 1 and plot.count('class="band"') == 1
    assert plot.count('class="tk"') == 4
    bbb = doc[doc.index('id="why-BBB"'):doc.index("</summary>", doc.index('id="why-BBB"'))]
    assert bbb.count('class="tk"') == 2  # Lynch's $0 counts in the mean but has no place on a log scale
    # the signals that held up come before the gap in every row
    assert aaa.index("share-growth") < aaa.index('class="plot"') and aaa.index("f-score") < aaa.index('class="plot"')
    lo, hi, ticks = report._log_axis([10.0, 25.0, 30.0, 11.0])
    assert lo < 10.0 and hi > 30.0 and lo < ticks[0] and ticks[-1] < hi
    assert ticks == sorted(ticks) and all(t > 0 for t in ticks)
    assert report._log_axis([]) == (1.0, 100.0, [1.0, 10.0, 100.0])


def test_render_html_empty_has_message(empty):
    doc = report.render_html(empty, asof="2026-09-05")
    assert "No names pass the filters for 2026-09-05" in doc
    assert 'class="list"' not in doc and "<details class=\"row\"" not in doc


def test_write_artifacts_writes_all_three(tmp_path, ranked):
    written = report.write_artifacts(ranked, tmp_path / "invest", asof="2026-09-05", params={})
    names = {p.name for p in written}
    assert names == {"index.html", "record.html", "undervalued.json", "undervalued.csv"}
    assert all(p.exists() for p in written)

    payload = json.loads((tmp_path / "invest" / "undervalued.json").read_text())
    assert payload["count"] == 2
    index = (tmp_path / "invest" / "index.html").read_text()
    assert 'href="undervalued.csv"' in index and 'href="undervalued.json"' in index
    assert 'href="record.html"' in index  # the scoreboard links to the full record


def test_write_artifacts_empty_still_publishes(tmp_path, empty):
    written = report.write_artifacts(empty, tmp_path / "invest", asof="2026-09-05")
    assert all(p.exists() for p in written)
    assert json.loads((tmp_path / "invest" / "undervalued.json").read_text())["count"] == 0


def test_write_artifacts_uses_shared_generated_timestamp(tmp_path, ranked):
    report.write_artifacts(ranked, tmp_path, asof="2026-09-05", generated="2026-09-05T12:00:00+00:00")
    payload = json.loads((tmp_path / "undervalued.json").read_text())
    assert payload["generated_utc"] == "2026-09-05T12:00:00+00:00"
    assert "2026-09-05 12:00:00 UTC" in (tmp_path / "index.html").read_text()


def test_the_page_says_how_old_the_filings_are(tmp_path, ranked):
    report.write_artifacts(ranked, tmp_path, asof="2026-11-13", filings_through="2026-09-30")
    assert json.loads((tmp_path / "undervalued.json").read_text())["filings_through"] == "2026-09-30"
    page = (tmp_path / "index.html").read_text()
    assert 'Prices as of <strong><time datetime="2026-11-13">13 Nov 2026</time></strong>' in page
    assert 'SEC filings through <strong><time datetime="2026-09-30">30 Sep 2026</time></strong>' in page
    assert "SEC filings through 2026-09-30" in page  # and again, plainly, in the footer
    assert "SEC filings through" not in report.render_html(ranked, asof="2026-11-13")


def test_a_night_run_names_the_close_it_priced_at(tmp_path, ranked):
    """Run at 1am on the 16th, the list is priced at Friday the 13th's close, not the 16th's."""
    report.write_artifacts(ranked, tmp_path, asof="2026-11-16", price_date="2026-11-13", record_dates=["2026-11-13"])
    page = (tmp_path / "index.html").read_text()
    assert 'Prices at the close on <strong><time datetime="2026-11-13">13 Nov 2026</time></strong>' in page
    assert "Prices as of 2026-11-13" in page
    assert '<i class="x"></i>' not in (tmp_path / "record.html").read_text()  # nothing missed since the 13th


def test_the_signals_that_held_up_sit_beside_the_ranking_that_did_not(ranked):
    doc = report.render_html(ranked, asof="2026-11-13")
    assert "research list, not a ranking of what to buy" in doc
    # the columns carry their verdicts as headings, and the evidence follows the list
    assert doc.index('class="held">Held up in testing') < doc.index('class="list"') + 400
    assert doc.index('class="list"') < doc.index('class="evidence"') < doc.index('id="scoreboard"')
    # a buyback and a strong F-score read green, dilution and a weak one red
    assert '<span class="share-growth r c-sh good">-2.1%</span>' in doc
    assert '<span class="share-growth r c-sh bad">+6.4%</span>' in doc
    assert '<span class="f-score r c-fs good">8</span>' in doc and '<span class="f-score r c-fs bad">3</span>' in doc
    assert report._signal_class("share_growth", 0.01) == "" and report._signal_class("f_score", 5.0) == ""
    assert report._signal_class("f_score", float("nan")) == ""


def _board() -> pd.DataFrame:
    row = lambda s, ret, vs_u, vs_spy: dict(  # noqa: E731
        strategy=s, horizon=1, records=20, months=2, ret=ret, vs_universe=vs_u, vs_spy=vs_spy,
        beat_universe=0.4, t_vs_universe=float("nan"))
    return pd.DataFrame([row("undervalued_list", 0.012, -0.008, -0.013), row("no_diluters", 0.022, 0.002, -0.003),
                         row("universe", 0.020, 0.0, -0.005)])


def test_the_scoreboard_shows_every_list_against_the_universe_and_spy(ranked):
    labels = {"undervalued_list": "Undervalued list (top 30)", "no_diluters": "No heavy diluters", "universe": "Universe (all)"}
    doc = report.render_html(ranked, asof="2026-11-13", scoreboard=_board(), strategy_labels=labels,
                             record_since="2026-09-18")
    board = doc[doc.index('id="scoreboard"'):]
    assert 'since <time datetime="2026-09-18">' in board and "20 daily records in 2 months" in board
    assert "far too little to tell skill from luck" in board  # under a year of records
    this = board[board.index('<tr class="this">'):]
    this = this[:this.index("</tr>")]
    assert this.startswith('<tr class="this"><td>Undervalued list (top 30), this page</td><td>+1.2%</td><td class="neg">')
    assert this.endswith("-0.8%</td>") and 'class="dv"' in this  # with a bar left of zero
    twenty = report.render_html(ranked, asof="2026-11-13", params={"top_n": 20}, scoreboard=_board(), strategy_labels=labels)
    assert "Undervalued list (top 30), this page shows the top 20</td>" in twenty  # the record holds 30, the page 20
    assert '<td>No heavy diluters</td><td>+2.2%</td><td class="pos">' in board and "+0.2%</td>" in board
    assert "<td>S&amp;P 500 (SPY)</td><td>+2.5%</td>" in board  # the universe's return less its gap to SPY
    assert board.index("Undervalued list") < board.index("No heavy diluters") < board.index("Universe (all)")


def test_a_record_too_young_to_score_says_so(tmp_path, ranked):
    doc = report.render_html(ranked, asof="2026-11-13", record_since="2026-09-18")
    assert 'id="scoreboard"' in doc and "Nothing has been on record long enough to score yet" in doc
    report.write_artifacts(ranked, tmp_path, asof="2026-11-13", scoreboard=_board())
    payload = json.loads((tmp_path / "undervalued.json").read_text())
    assert [r["strategy"] for r in payload["scoreboard"]] == ["undervalued_list", "no_diluters", "universe"]
    assert json.loads(json.dumps(report.build_payload(ranked, asof="2026-11-13")))["scoreboard"] == []


def test_each_row_opens_to_how_its_fair_value_was_decided(ranked):
    """The rows are the breakdowns: each name's row opens in place to its arithmetic — the mean,
    the equations with its numbers, the variables — with no second list repeating the names."""
    r = ranked.assign(
        fair_value_est=[23.46, 10.86],
        eps_used=[2.0, 1.0], bvps_used=[10.0, 5.0], fcf_ps_used=[1.5, np.nan], dps_used=[0.42, np.nan],
        est_growth=[0.06, 0.0], graham_number=[21.21, 10.61], epv_value=[22.22, 11.11],
        lynch_fair_value=[20.4, 0.0], graham_intrinsic=[np.nan, np.nan], dcf_value=[30.0, np.nan],
        ddm_value=[np.nan, np.nan],
    )
    page = report.render_html(r, asof="2026-09-05", params={"discount_rate": 0.09})
    assert page.count('<details class="row"') == 2
    assert page.count("Alpha Inc") == 1  # one row per name, not a row plus a repeat below
    # the row is the <summary>, so clicking anywhere on it opens it; deep links still land on it
    aaa = page[page.index('<details class="row" id="why-AAA">'):page.index('id="why-BBB"')]
    summary = aaa[aaa.index("<summary"):aaa.index("</summary>")]
    assert "AAA" in summary and "Alpha Inc" in summary and "+150%" in summary
    assert "<a " not in summary  # nothing clickable inside the row competes with opening it
    why = aaa[aaa.index("</summary>"):]
    assert "√(22.5 × EPS $2.00 × BVPS $10.00) = $21.21" in why
    assert "EPS $2.00 / 9.0% = $22.22" in why
    assert "mean of 4 values: ($20.40 + $21.21 + $22.22 + $30.00) ÷ 4 = $23.46" in why
    assert "Normalized EPS" in why and "Where it comes from" in why
    assert "How each fair value was decided" not in page
    assert "<script" not in page.lower()


def test_csv_and_json_carry_the_model_values_and_inputs(ranked):
    r = ranked.assign(epv_value=[22.0, 11.0], eps_used=[2.0, 1.0])
    header = report.render_csv(r).splitlines()[0].split(",")
    assert "epv_value" in header and "eps_used" in header
    assert "epv_value" in report.build_payload(r, asof="2026-09-05")["columns"]
    assert "epv_value" not in report.build_view(r).columns  # the table itself stays as it was


def test_the_record_page_lights_a_bulb_per_record_and_a_plate_per_horizon():
    labels = {"undervalued_list": "Undervalued list (top 30)", "no_diluters": "No heavy diluters", "universe": "Universe (all)"}
    notes = {"no_diluters": "The universe without its top tenth by share issuance."}
    dates = [str(d.date()) for d in pd.bdate_range("2026-09-18", "2026-11-13")]
    doc = report.render_record_html(_board(), record_dates=dates, labels=labels, notes=notes,
                                    asof="2026-11-13", generated="2026-11-14T02:00:00+00:00")
    assert "<script" not in doc.lower()
    assert "http://" not in doc and "https://" not in doc
    assert f"{len(dates)} nights on the record. Too early to tell." in doc
    assert doc.count('<i class="on"') == len(dates)  # a light per record, none for the days without one
    assert "Three years: the least worth believing" in doc
    # plates: the 1-month results that are due, the longer horizons saying when they will be
    assert '<span class="pl">+1.2%</span><small>vs all -0.8%</small>' in doc
    assert "the yardstick" in doc and "S&amp;P 500 (SPY)" in doc
    assert 'first due <time datetime="2027-09-21">' in doc  # 12 months from the next close, Monday the 21st
    assert "The universe without its top tenth by share issuance." in doc
    assert 'href="./"' in doc  # back to tonight's list
    assert '@font-face { font-family: "Big Shoulders Display"' in doc


def test_the_board_has_a_light_for_every_record_past_three_years():
    dates = [str(d.date()) for d in pd.bdate_range("2026-09-18", "2029-09-14")]  # under 3 years, over 36 months
    doc = report.render_record_html(None, record_dates=dates)
    assert doc.count('<i class="on"') == len(dates)


def test_a_list_that_joined_late_says_how_few_nights_it_averages():
    late = _board().query("strategy == 'no_diluters'").assign(strategy="late", records=10)
    board = pd.concat([_board(), late])
    labels = {"late": "Late list", "no_diluters": "No heavy diluters", "universe": "Universe (all)"}
    page, record = report.render_scoreboard_html(board, labels=labels), report.render_record_html(board, labels=labels)
    assert page.count("10 of 20 nights at 1-month") == 1 and record.count("10 of 20 nights") == 1


def test_an_infinite_model_value_has_no_tick_and_does_not_break_the_scale(ranked):
    doc = report.render_html(ranked.assign(epv_value=[np.inf, 11.0]), asof="2026-09-05")
    assert doc.count('class="tk"') == 1


def test_an_empty_record_says_it_starts_tonight():
    doc = report.render_record_html(None)
    assert "The record starts tonight." in doc
    assert "Nothing has been on record long enough to score yet" in doc
    assert '<i class="on"' not in doc
