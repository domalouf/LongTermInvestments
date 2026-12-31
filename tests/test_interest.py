"""Interest expense from the raw SEC files, for a 10-K's year and a 10-Q's trailing one.

Pure logic — small files written to a temporary folder stand in for the SEC's.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import lti  # noqa: F401  (configures secfsdstools)
from lti import quarterly, rawtags
from test_quarterly import _standardized


def _num(adsh, tag, value, ddate=20241231, qtrs=4, segments=None, coreg=None, uom="USD"):
    return dict(adsh=adsh, tag=tag, ddate=ddate, qtrs=qtrs, uom=uom, segments=segments, coreg=coreg, value=value)


@pytest.fixture
def scan(tmp_path, monkeypatch):
    """Write one quarter of raw rows and read it back through the cached builder."""
    def run(rows, periods):
        qdir = tmp_path / "quarter" / "2025q1.zip"
        qdir.mkdir(parents=True)
        pd.DataFrame(rows).astype({"segments": "string", "coreg": "string"}).to_parquet(qdir / "num.txt.parquet")
        pd.DataFrame({"adsh": list(periods), "period": list(periods.values())}).to_parquet(qdir / "sub.txt.parquet")
        monkeypatch.setattr(rawtags, "_quarter_dirs", lambda: [qdir])
        monkeypatch.setattr(rawtags.config, "get_paths", lambda: SimpleNamespace(derived_dir=tmp_path / "derived"))
        return rawtags.build_raw_interest()
    return run


def _annual(raw, *adsh):
    return rawtags.resolve_interest(rawtags.add_interest(pd.DataFrame({"adsh": adsh}), raw)).set_index("adsh")


def test_the_expense_wins_and_cash_paid_stands_in(scan):
    raw = scan(
        [_num("a", "InterestPaidNet", 9.0), _num("a", "InterestExpense", 10.0),
         _num("b", "InterestExpenseNonoperating", -20.0),  # signed as a deduction
         _num("c", "InterestPaidNet", 30.0),
         _num("d", "InterestIncomeExpenseNet", -5.0), _num("d", "InterestExpense", 0.0)],
        dict.fromkeys("abcd", 20241231),
    )
    out = _annual(raw, "d", "c", "b", "a", "unknown")
    assert out.loc[["a", "b", "c"], "interest_expense"].tolist() == [10.0, 20.0, 30.0]
    assert out["interest_source"].to_dict() == {
        "a": "expense", "b": "expense", "c": "paid", "d": "missing", "unknown": "missing"}
    assert out.loc[["d", "unknown"], "interest_expense"].isna().all()
    pd.testing.assert_frame_equal(rawtags.build_raw_interest(), raw)  # and again, from the cache


def test_last_years_interest_is_not_this_years(scan):
    raw = scan(
        [_num("a", "InterestExpense", 10.0, ddate=20231231), _num("a", "InterestPaidNet", 7.0),
         _num("b", "InterestExpense", 8.0), _num("b", "InterestExpense", 99.0, ddate=20231231)],
        {"a": 20241231, "b": 20241231},
    )
    assert _annual(raw, "a", "b")["interest_expense"].tolist() == [7.0, 8.0]


def test_only_the_consolidated_parent_in_dollars_counts(scan):
    raw = scan(
        [_num("a", "InterestExpense", 10.0), _num("a", "InterestExpense", 3.0, segments="Segment=X;"),
         _num("a", "InterestExpense", 4.0, coreg="Sub"), _num("a", "InterestExpense", 5.0, uom="EUR")],
        {"a": 20241231},
    )
    assert _annual(raw, "a")["interest_expense"].tolist() == [10.0]


def _raw(figures):
    rows = [{"adsh": a, f"{name}_{n}": v} for a, name, n, v in figures]
    cols = ["adsh", *[f"{f}_{n}" for f in rawtags.INTEREST_FLOWS for n in (1, 2, 3, 4)]]
    return pd.DataFrame(rows).groupby("adsh").first().reset_index().reindex(columns=cols)


def test_a_10q_sums_a_trailing_year_from_its_year_to_date():
    bs, is_, cf, idx, annual = _standardized()
    annual = annual.assign(interest_expensed=[36.0, 40.0], interest_paid=np.nan,
                           interest_expense=[36.0, 40.0], interest_source="expense")
    raw = _raw([("q2022-1", "interest_expensed", 1, 9.0), ("q2023-1", "interest_expensed", 1, 12.0),
                ("q2022-2", "interest_expensed", 2, 19.0), ("q2023-2", "interest_expensed", 2, 25.0),
                ("q2023-2", "interest_expensed", 1, 13.0)])
    q = quarterly.build_quarterly(bs, is_, cf, idx, annual, raw_interest=raw).set_index("adsh")
    assert q.loc["q2023-1", "interest_expense"] == pytest.approx(40 + 12 - 9)
    assert q.loc["q2023-2", "interest_expense"] == pytest.approx(40 + 25 - 19)  # six months, not the quarter
    assert q.loc["q2023-1", "interest_source"] == "expense"


def test_a_trailing_year_never_mixes_expense_with_cash_paid():
    bs, is_, cf, idx, annual = _standardized()
    annual = annual.assign(interest_expensed=40.0, interest_paid=np.nan, interest_expense=40.0, interest_source="expense")
    raw = _raw([("q2022-1", "interest_paid", 1, 9.0), ("q2023-1", "interest_paid", 1, 12.0)])
    q = quarterly.build_quarterly(bs, is_, cf, idx, annual, raw_interest=raw).set_index("adsh")
    assert np.isnan(q.loc["q2023-1", "interest_expense"]) and q.loc["q2023-1", "interest_source"] == "missing"


def test_a_trailing_year_is_never_less_than_its_own_year_to_date():
    bs, is_, cf, idx, annual = _standardized()
    # the 10-K recast the year's interest below what its own first quarter had shown
    annual = annual.assign(interest_expensed=4.0, interest_paid=30.0, interest_expense=4.0, interest_source="expense")
    raw = _raw([("q2022-1", "interest_expensed", 1, 7.9), ("q2023-1", "interest_expensed", 1, 4.6),
                ("q2022-1", "interest_paid", 1, 8.0), ("q2023-1", "interest_paid", 1, 9.0)])
    q = quarterly.build_quarterly(bs, is_, cf, idx, annual, raw_interest=raw).set_index("adsh")
    assert q.loc["q2023-1", "interest_expense"] == pytest.approx(30 + 9 - 8)  # not 4 + 4.6 - 7.9
    assert q.loc["q2023-1", "interest_source"] == "paid"
