"""Rebuild a 10-K's or 10-Q's financial statements from the SEC data sets.

The quarterly Financial Statement Data Sets already on disk under
``data/sec/parquet/quarter/<q>.zip/`` hold all three pieces of a filing's face
statements:

* ``sub`` — one row per filing: company, form, fiscal period, filing date;
* ``pre`` — how the filer laid each statement out: which report a line sits in,
  its statement type (``BS``, ``IS``, ``CI``, ``CF``, ``EQ``), its order, the
  filer's own label (``plabel``) and whether that label negates the value;
* ``num`` — every value the filing tagged, by period end (``ddate``) and
  duration in quarters (``qtrs``; 0 for a balance-sheet instant).

Joining them gives each statement as filed: the filer's line items, in the
filer's order and wording, across the columns the filing reported (this quarter,
year to date, and the same periods a year earlier). What the data sets cannot
give back is the prose — MD&A, risk factors, the text of the notes — and the
abstract headings ("Current assets:"), which ``pre`` does not record; a gap in
line numbers marks where one stood, and :func:`edgar_url` links to the original.

Nothing here is used by the screens; it is for reading a filing on the Filings page.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from lti import config

FORMS = ("10-K", "10-Q", "10-K/A", "10-Q/A", "10-KT", "10-KT/A", "10-QT", "10-QT/A")

# statement codes in ``pre``, in the order a reader looks for them
STATEMENTS: dict[str, str] = {
    "IS": "Income statement",
    "CI": "Comprehensive income",
    "BS": "Balance sheet",
    "CF": "Cash flow",
    "EQ": "Shareholders' equity",
}

# a column has to carry at least this share of the busiest column's values to be
# shown: num.txt also holds odd dates a single line reports (an opening balance,
# a date in a footnote), which would otherwise each become a mostly empty column
COLUMN_COVERAGE = 0.4
# how far an opening-balance date may sit from where the duration puts it
START_TOLERANCE_DAYS = 10



# --- the filing list ----------------------------------------------------------


def _quarter_root(root: Path | None) -> Path:
    return root if root is not None else config.get_paths().sec_parquet / "quarter"


def _nonempty(path: Path) -> bool:
    # 2009q1 is an empty placeholder whose null-typed columns a filter can't bind against
    return path.exists() and pq.ParquetFile(path).metadata.num_rows > 0


def filing_index(cik: int, root: Path | None = None, forms: tuple[str, ...] = FORMS) -> pd.DataFrame:
    """Every 10-K and 10-Q (amendments included) ``cik`` filed, newest first.

    One row per accession number (``adsh``), with ``q``, the quarter directory
    holding its statements. A filing listed in two quarters keeps the later copy.
    """
    root = _quarter_root(root)
    cols = ["adsh", "cik", "name", "form", "period", "fy", "fp", "filed"]
    frames = []
    for qdir in sorted(d for d in root.iterdir() if d.is_dir()):
        sub = qdir / "sub.txt.parquet"
        if not _nonempty(sub):
            continue
        rows = pd.read_parquet(
            sub, columns=cols, filters=[("cik", "==", int(cik)), ("form", "in", list(forms))]
        )
        if not rows.empty:
            frames.append(rows.assign(q=qdir.name))
    if not frames:
        return pd.DataFrame(columns=[*cols, "q"])
    out = pd.concat(frames, ignore_index=True).drop_duplicates("adsh", keep="last")
    for c in ("period", "filed"):
        out[c] = pd.to_datetime(out[c].astype("Int64").astype(str), format="%Y%m%d", errors="coerce")
    return out.sort_values(["filed", "adsh"], ascending=False).reset_index(drop=True)


def describe(row: pd.Series) -> str:
    """A filing as a one-line choice: ``10-Q · Q3 FY2026 · period Mar 31, 2026 · filed Apr 29, 2026``."""
    parts = [str(row["form"])]
    fp, fy = row.get("fp"), row.get("fy")
    if isinstance(fp, str) and fp and pd.notna(fy):
        parts.append(f"FY{int(fy)}" if fp == "FY" else f"{fp} FY{int(fy)}")
    if pd.notna(row.get("period")):
        parts.append(f"period {row['period']:%b %-d, %Y}")
    if pd.notna(row.get("filed")):
        parts.append(f"filed {row['filed']:%b %-d, %Y}")
    return " · ".join(parts)


def edgar_url(cik: int, adsh: str) -> str:
    """The filing's index page on EDGAR, which links the full document and exhibits."""
    return f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{adsh.replace('-', '')}/{adsh}-index.htm"


# --- one filing's statements --------------------------------------------------


@dataclass
class Statement:
    """One report of a filing, laid out as filed.

    ``lines`` has one row per presentation line — ``line``, ``tag``, ``label``,
    ``negating``, ``per_share``, ``gap_before`` (a skipped line number, where an
    abstract heading stood) — and one value column per period in ``columns``.
    Values are already sign-flipped where the filer's label negates them.
    """

    code: str
    report: int
    parenthetical: bool
    columns: list[str]
    lines: pd.DataFrame
    periods: list[tuple[int, int]] = field(default_factory=list)  # (ddate, qtrs) per column
    # equity statement only: per column, ``lines`` × equity component (plus "Total")
    components: dict[str, pd.DataFrame] = field(default_factory=dict)

    @property
    def title(self) -> str:
        name = STATEMENTS.get(self.code, self.code)
        return f"{name} (parenthetical)" if self.parenthetical else name


def _to_date(ddate: int) -> pd.Timestamp:
    return pd.Timestamp(str(int(ddate)))


def column_label(ddate: int, qtrs: int) -> str:
    """``3 months ended Mar 31, 2026``; ``Year ended Jun 30, 2025``; ``Mar 31, 2026`` for an instant."""
    d = _to_date(ddate)
    end = f"{d:%b %-d, %Y}"
    if qtrs == 0:
        return end
    if qtrs == 4:
        return f"Year ended {end}"
    return f"{qtrs * 3} months ended {end}"


def _is_currency(uom: pd.Series) -> pd.Series:
    return uom.fillna("").str.fullmatch(r"[A-Z]{3}")


def _reporting_currency(uom: pd.Series) -> str:
    """The currency most of a filing's figures are in; a few 10-K filers don't report in dollars."""
    counts = uom[_is_currency(uom)].value_counts()
    return "USD" if counts.empty or counts.get("USD", 0) == counts.iloc[0] else str(counts.index[0])


def _pick_uom(num: pd.DataFrame) -> pd.DataFrame:
    """One unit per tag: the reporting currency before per-share before shares before anything else."""
    cur = _reporting_currency(num["uom"])
    rank = {u: i for i, u in enumerate((cur, f"{cur}/shares", "shares", "pure"))}
    num = num.assign(_r=num["uom"].map(rank).fillna(len(rank)))
    best = num.groupby("tag")["_r"].transform("min")
    return num[num["_r"] == best].drop(columns="_r")


def _choose_columns(vals: pd.DataFrame, duration: bool, period: int | None = None,
                    year_ends: set[int] = frozenset()) -> list[tuple[int, int]]:
    """The (ddate, qtrs) columns a statement shows, shortest duration first, newest first.

    A balance sheet always keeps the filing's own date, however few lines have a
    value on it. ``year_ends`` are the dates an annual filing reports a full year
    to: a part-year column ending on one is the quarterly-data note's, not the
    statement's. (A stub period, with no full year ending on its date, stays.)
    """
    v = vals[vals["qtrs"] > 0] if duration else vals[vals["qtrs"] == 0]
    if duration:
        v = v[(v["qtrs"] >= 4) | ~v["ddate"].isin(year_ends)]
    if v.empty:
        return []
    counts = v.groupby(["ddate", "qtrs"])["tag"].nunique()
    own = (counts.index.get_level_values("ddate") == period) & (not duration)
    keep = counts[(counts >= COLUMN_COVERAGE * counts.max()) | own]
    return sorted(keep.index, key=lambda k: (-k[0], k[1]) if not duration else (k[1], -k[0]))


def _instant_role(lines: pd.DataFrame, instant_tags: set[str]) -> pd.Series:
    """For an instant line in a duration statement: does it show the period's start or end?

    A cash-flow statement ends on "cash, beginning of period" and "end of period",
    and an equity roll-forward starts and ends on a balance — the same tag twice.
    The label says which ("beginning", "opening"); failing that, the first of two
    lines with one tag is the opening one. The data sets often give both lines one
    wording ("Balance, beginning of period" twice): then first opens, last closes.
    """
    role = pd.Series("end", index=lines.index)
    is_inst = lines["tag"].isin(instant_tags)
    label = lines["label"].fillna("").str.lower()
    role[is_inst & label.str.contains(r"beginning|opening|start of", regex=True)] = "start"
    dup = is_inst & lines.duplicated("tag", keep=False)
    first = dup & ~lines.duplicated("tag", keep="first")
    named_end = label.str.contains(r"end of|ending|closing", regex=True)
    role[first & ~named_end] = "start"
    for _, same in lines[dup].groupby("tag"):
        if label[same.index].nunique() == 1:
            role[same.index[0]], role[same.index[-1]] = "start", "end"
    return role


def _lookup_start(inst: pd.DataFrame, tag: str, ddate: int, qtrs: int) -> float:
    """The instant value of ``tag`` at the start of a ``qtrs``-long period ending ``ddate``."""
    rows = inst[inst["tag"] == tag]
    if rows.empty:
        return np.nan
    start = _to_date(ddate) - pd.DateOffset(months=3 * qtrs)
    gap = (pd.to_datetime(rows["ddate"].astype(str)) - start).abs()
    close = gap <= pd.Timedelta(days=START_TOLERANCE_DAYS)
    if not close.any():
        return np.nan
    return float(rows.loc[gap[close].idxmin(), "value"])


def _main_period(ddate: int, period: int | None) -> bool:
    """Is ``ddate`` the filing's period end, or a whole number of years before it?

    A 10-Q's equity note can tag the dividends of each of the last few quarters;
    the statements themselves only show this period and the same one a year (or,
    in a 10-K, two) earlier.
    """
    if period is None:
        return True
    d, p = _to_date(ddate), _to_date(period)
    return any(abs((d - (p - pd.DateOffset(years=k))).days) <= START_TOLERANCE_DAYS for k in range(4))


def _components(num: pd.DataFrame) -> list[str]:
    """The single-axis breakdowns of an equity statement (``EquityComponents=RetainedEarnings;``), in filing order."""
    seg = num["segments"].dropna()
    seg = seg[seg.str.count("=") == 1]
    return list(dict.fromkeys(seg))


def component_label(segment: str) -> str:
    """``EquityComponents=RetainedEarnings;`` → ``Retained earnings``."""
    member = segment.split("=", 1)[-1].rstrip(";")
    words = re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", member).split()
    text = " ".join(w if w.isupper() and len(w) > 1 else w.lower() for w in words)
    return text[:1].upper() + text[1:]


def _component_labels(segments: list[str]) -> dict[str, str]:
    """A distinct heading per breakdown: ``ClassOfStock=CommonStock;`` next to
    ``EquityComponents=CommonStock;`` becomes ``Common stock (class of stock)``."""
    out: dict[str, str] = {}
    for sg in sorted(segments, key=lambda s: not s.startswith("EquityComponents=")):
        label = component_label(sg)
        if label in out.values():
            label = f"{label} ({component_label(sg.split('=', 1)[0]).lower()})"
        out[sg] = label
    return {sg: out[sg] for sg in segments}


def _fill(lines: pd.DataFrame, role: pd.Series, num: pd.DataFrame, instant_tags: set[str],
          ddate: int, qtrs: int, duration: bool) -> np.ndarray:
    """One column of values for ``lines`` from ``num`` (already cut to one breakdown)."""
    cell = num.set_index(["tag", "ddate", "qtrs"])["value"]
    inst = num[num["qtrs"] == 0]
    col = []
    for i, tag in lines["tag"].items():
        if duration and tag in instant_tags:
            v = (_lookup_start(inst, tag, ddate, qtrs) if role[i] == "start"
                 else cell.get((tag, ddate, 0), np.nan))
        else:
            v = cell.get((tag, ddate, qtrs), np.nan)
        col.append(v)
    col = np.asarray(col, dtype=float)
    return np.where(lines["negating"].to_numpy(), -col, col) + 0.0  # no "-0"


def build_statements(pre: pd.DataFrame, num: pd.DataFrame, period: int | None = None,
                     annual: bool = False) -> list[Statement]:
    """Lay out every face statement of one filing from its ``pre`` and ``num`` rows.

    ``period`` (YYYYMMDD, the filing's period end) keeps duration columns to the
    filing's own periods; ``annual`` (a 10-K) also drops quarterly ones. The equity statement also gets ``components``: per
    column, the values broken down by equity component, which is how most filers
    lay it out — many only tag a roll-forward line per component, never in total.
    """
    pre = pre[pre["stmt"].isin(list(STATEMENTS))]
    if pre.empty:
        return []
    # taken before subsidiaries' figures go: some filers tag the full year only there
    years = num[(num["qtrs"] == 4) & num["value"].notna()] if annual else num.iloc[:0]
    num = num[num["coreg"].isna() & num["value"].notna()]
    num = _pick_uom(num).drop_duplicates(["tag", "ddate", "qtrs", "segments"], keep="last")
    instant_tags = set(num.loc[num["qtrs"] == 0, "tag"])
    total = num[num["segments"].isna()]
    uom = num.drop_duplicates("tag").set_index("tag")["uom"]

    order = {c: i for i, c in enumerate(STATEMENTS)}
    out = []
    for (report, code, inpth), grp in sorted(
        pre.groupby(["report", "stmt", "inpth"]), key=lambda kv: (kv[0][2], order[kv[0][1]], kv[0][0])
    ):
        grp = grp.sort_values("line").reset_index(drop=True)
        tags = set(grp["tag"])
        vals = num[num["tag"].isin(tags)]
        duration = bool((vals["qtrs"] > 0).any()) and code != "BS"
        if not duration and code in ("IS", "CI", "CF"):
            continue  # nothing but a stray balance: the flows aren't in the consolidated figures
        # only the column choice is cut to the filing's periods: an opening balance
        # sits at the start of one, which is usually no period end of its own
        main = [d for d in vals["ddate"].unique() if _main_period(d, period)]
        candidates = vals[vals["ddate"].isin(main)] if duration else vals
        # the equity statement's columns can come from its components alone
        cols = _choose_columns(
            candidates if code == "EQ" else candidates[candidates["segments"].isna()],
            duration, period, set(years.loc[years["tag"].isin(tags), "ddate"]),
        )
        if not cols:
            continue

        lines = pd.DataFrame({
            "line": grp["line"].astype(int),
            "tag": grp["tag"],
            "label": grp["plabel"].fillna(grp["tag"]),
            "negating": grp["negating"].fillna(0).astype(int).astype(bool),
        })
        unit = lines["tag"].map(uom).fillna("")
        lines["per_share"] = lines["tag"].str.contains("PerShare", case=False) | unit.str.contains("/")
        lines["shares"] = unit.eq("shares")
        # a percentage or a count of something: never scaled to millions
        lines["plain"] = ~lines["per_share"] & ~lines["shares"] & ~_is_currency(unit)
        lines["unit"] = unit
        lines["gap_before"] = lines["line"].diff().fillna(1).gt(1)
        lines.loc[0, "gap_before"] = False
        role = _instant_role(lines, instant_tags) if duration else pd.Series("end", index=lines.index)

        labels = [column_label(d, q) for d, q in cols]
        for name, (ddate, qtrs) in zip(labels, cols):
            lines[name] = _fill(lines, role, total, instant_tags, ddate, qtrs, duration)

        components: dict[str, pd.DataFrame] = {}
        if code == "EQ":
            segs = _component_labels(_components(candidates))
            for name, (ddate, qtrs) in zip(labels, cols):
                block = pd.DataFrame(
                    {label: _fill(lines, role, vals[vals["segments"] == sg], instant_tags,
                                  ddate, qtrs, duration) for sg, label in segs.items()},
                    index=lines.index,
                )
                block = block.loc[:, block.notna().any()]
                block["Total"] = lines[name]
                components[name] = block

        # a line with nothing in any column (an axis member, an empty "other") adds nothing
        keep = lines[labels].notna().any(axis=1)
        for block in components.values():
            keep |= block.notna().any(axis=1)
        lines = lines[keep].reset_index(drop=True)
        components = {k: b[keep.to_numpy()].reset_index(drop=True) for k, b in components.items()}
        out.append(Statement(code, int(report), bool(inpth), labels, lines, list(cols), components))
    return out


def read_filing(adsh: str, q: str, root: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The ``pre`` and ``num`` rows of one filing, from its quarter directory."""
    qdir = _quarter_root(root) / q
    pre = pd.read_parquet(
        qdir / "pre.txt.parquet",
        columns=["adsh", "report", "line", "stmt", "inpth", "tag", "plabel", "negating"],
        filters=[("adsh", "==", adsh)],
    )
    num = pd.read_parquet(
        qdir / "num.txt.parquet",
        columns=["adsh", "tag", "ddate", "qtrs", "uom", "segments", "coreg", "value"],
        filters=[("adsh", "==", adsh)],
    )
    return pre, num


def statements(adsh: str, q: str, period: int | None = None, root: Path | None = None,
               annual: bool = False) -> list[Statement]:
    """:func:`build_statements` for one filing on disk."""
    return build_statements(*read_filing(adsh, q, root), period=period, annual=annual)


# --- presentation -------------------------------------------------------------

SCALES = {"Exact": 1.0, "Thousands": 1e3, "Millions": 1e6, "Billions": 1e9}


# share of a filing's dollar figures that must be round to a scale for it to count
# as the scale the filing was printed in: a stray exact figure (a per-unit amount
# tagged in dollars, a par value) shouldn't drop a statement in millions to dollars
SCALE_AGREEMENT = 0.9


def detect_scale(values: pd.Series | np.ndarray) -> str:
    """The scale a filer most likely printed in: the largest power of 1,000 nearly every value divides by."""
    v = pd.Series(values, dtype="float64").dropna()
    v = v[v != 0].abs()
    if v.empty:
        return "Exact"
    for name in ("Millions", "Thousands"):
        if (np.mod(v, SCALES[name]) == 0).mean() >= SCALE_AGREEMENT:
            return name
    return "Exact"


def money_scale(stmts: list[Statement]) -> str:
    """:func:`detect_scale` over every money figure of a filing (per-share lines and ratios left out)."""
    return _scale_of(stmts, lambda ln: ~ln["per_share"] & ~ln["shares"] & ~ln["plain"])


def currency(stmts: list[Statement]) -> str:
    """The currency code the statements are in."""
    return _reporting_currency(pd.concat([s.lines["unit"] for s in stmts]))


def share_scale(stmts: list[Statement]) -> str:
    """:func:`detect_scale` over every share count of a filing."""
    return _scale_of(stmts, lambda ln: ln["shares"])


def _scale_of(stmts: list[Statement], which) -> str:
    vals = [s.lines.loc[which(s.lines), s.columns].to_numpy(dtype=float).ravel() for s in stmts]
    return detect_scale(np.concatenate(vals)) if vals else "Exact"


def format_value(v: float, divisor: float = 1.0, *, per_share: bool = False, decimals: int = 0) -> str:
    """``1,234`` / ``(1,234)`` the way a filing prints it; per-share figures
    to the cent, or as fine as they were filed (a $0.001 par value, a $0.205 dividend).

    ``decimals`` is for a divisor coarser than the filing's own scale, where whole
    numbers would throw away digits the filing printed.
    """
    if v is None or pd.isna(v):
        return ""
    if per_share:
        whole, frac = f"{abs(v):,.6f}".split(".")
        s = f"{whole}.{frac.rstrip('0').ljust(2, '0')}"
    else:
        x = abs(v) / divisor
        s = f"{x:,.{decimals}f}" if divisor > 1 or float(x).is_integer() else f"{x:,.2f}"
    return f"({s})" if v < 0 else s


def to_frame(stmts: list[Statement]) -> pd.DataFrame:
    """Every statement of a filing stacked long, unscaled — for a CSV download."""
    rows = []
    for s in stmts:
        for col, (ddate, qtrs) in zip(s.columns, s.periods):
            part = s.lines[["line", "tag", "label", "negating"]].copy()
            part.insert(0, "statement", s.title)
            part["period_end"] = _to_date(ddate).date()
            part["quarters"] = qtrs
            part["column"] = col
            part["value"] = s.lines[col]
            rows.append(part)
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True).dropna(subset=["value"])
