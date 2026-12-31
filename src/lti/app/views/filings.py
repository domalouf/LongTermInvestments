"""Filings page — a 10-K's or 10-Q's financial statements, rebuilt as filed."""

from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from lti import config, filings as filings_mod
from lti.app import theme

theme.header(
    "📄 Filings",
    "Any 10-K or 10-Q since 2009, with its financial statements laid out the way the "
    "company filed them: its own line items, order and wording, every column it reported.",
    "Rebuilt from the SEC's financial statement data sets already on disk. The prose "
    "(MD&A, risk factors, the notes) isn't in those, and neither are the section headings "
    "(\"Current assets:\"); a thin gap marks where one stood. Lines a company tags only "
    "by business segment (most of Berkshire's income statement) are missing too. The link "
    "under the filing opens the original on EDGAR.",
)

# --- what's bold: the subtotals a reader's eye looks for ----------------------
_TOTAL_TAGS = {
    "GrossProfit", "OperatingIncomeLoss", "NetIncomeLoss", "ProfitLoss", "Assets", "AssetsCurrent",
    "Liabilities", "LiabilitiesCurrent", "LiabilitiesAndStockholdersEquity", "StockholdersEquity",
    "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
    "ComprehensiveIncomeNetOfTax", "NetCashProvidedByUsedInOperatingActivities",
    "NetCashProvidedByUsedInInvestingActivities", "NetCashProvidedByUsedInFinancingActivities",
}
_TOTAL_WORDS = ("total ", "net cash", "net income", "comprehensive income", "balance, end", "balance at end")

_CSS = f"""
<style>
  .lti-fs {{ width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums;
             font-size: .88rem; margin: .3rem 0 1.2rem; border: none; }}
  .lti-fs th, .lti-fs td {{ border-left: none !important; border-right: none !important;
                            border-top: none; }}
  .lti-fs td:first-child {{ width: 34%; min-width: 16rem; }}
  .lti-fs th {{ color: {theme.MUTED}; font-weight: 600; font-size: .74rem; text-transform: uppercase;
                letter-spacing: .05em; text-align: right; padding: .35rem .6rem;
                border-bottom: 1px solid {theme.AXIS}; vertical-align: bottom; }}
  .lti-fs th:first-child {{ text-align: left; }}
  .lti-fs td {{ padding: .22rem .6rem; color: {theme.INK_2}; border-bottom: 1px solid {theme.SURFACE}; }}
  .lti-fs td.n {{ text-align: right; white-space: nowrap; color: {theme.INK}; }}
  .lti-fs tr:hover td {{ background: {theme.CARD}; }}
  .lti-fs tr.total td {{ font-weight: 650; color: {theme.INK}; border-top: 1px solid {theme.AXIS}; }}
  .lti-fs tr.gap td {{ padding: 0; height: .7rem; border: none; background: none; }}
  .lti-fs .tag {{ color: {theme.MUTED}; font-size: .72rem; margin-left: .5rem; }}
</style>
"""
st.markdown(_CSS, unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def _ticker_map() -> pd.DataFrame:
    path = config.get_paths().cik_ticker_parquet
    return pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=["cik", "ticker", "tickers_all", "company"])


@st.cache_data(show_spinner="Finding filings…")
def _index(cik: int) -> pd.DataFrame:
    return filings_mod.filing_index(cik)


@st.cache_data(show_spinner="Reading the filing…", max_entries=64)
def _statements(adsh: str, q: str, period: int | None, annual: bool) -> list[filings_mod.Statement]:
    return filings_mod.statements(adsh, q, period, annual=annual)


def _resolve(text: str) -> int | None:
    """A ticker (primary or any listed share class) or a bare CIK number."""
    text = text.strip().upper()
    if text.isdigit():
        return int(text)
    m = _ticker_map()
    hit = m[m["ticker"].astype(str).str.upper() == text]
    if hit.empty and "tickers_all" in m.columns:
        hit = m[m["tickers_all"].astype(str).str.upper().str.split(",").apply(lambda xs: text in xs)]
    return int(hit["cik"].iloc[0]) if not hit.empty else None


def _table(lines: pd.DataFrame, columns: list[str], fmt, *, show_tags: bool, headers: list[str] | None = None) -> str:
    """The statement as an HTML table, so it reads like the filing: labels left, figures right, totals ruled."""
    heads = headers or columns
    out = ['<table class="lti-fs"><thead><tr><th></th>']
    out += [f"<th>{html.escape(h)}</th>" for h in heads]
    out.append("</tr></thead><tbody>")
    span = len(columns) + 1
    for _, ln in lines.iterrows():
        if ln["gap_before"]:
            out.append(f'<tr class="gap"><td colspan="{span}"></td></tr>')
        label = str(ln["label"])
        low = label.lower()
        total = (ln["tag"] in _TOTAL_TAGS or low.startswith(_TOTAL_WORDS)) and "beginning" not in low
        tag = f'<span class="tag">{html.escape(ln["tag"])}</span>' if show_tags else ""
        cells = "".join(f'<td class="n">{fmt(ln[c], ln)}</td>' for c in columns)
        out.append(f'<tr class="{"total" if total else ""}"><td>{html.escape(label)}{tag}</td>{cells}</tr>')
    out.append("</tbody></table>")
    return "".join(out)


# --- sidebar ------------------------------------------------------------------

with st.sidebar:
    st.header("Company")
    query = st.text_input("Ticker or CIK", value="MSFT")
    kinds = st.segmented_control(
        "Forms", ["10-K", "10-Q"], default=["10-K", "10-Q"], selection_mode="multi",
    ) or ["10-K", "10-Q"]
    amended = st.toggle("Include amendments (/A)", value=False)
    units = st.selectbox("Units", ["As filed", "Thousands", "Millions", "Billions", "Exact"])
    show_tags = st.toggle("Show XBRL tags", value=False,
                          help="The us-gaap (or company) element behind each line.")

if not query.strip():
    st.info("Enter a ticker or CIK in the sidebar.")
    st.stop()

cik = _resolve(query)
if cik is None:
    st.error(f"'{query.strip().upper()}' isn't in the CIK → ticker map. Try the company's CIK number.")
    st.stop()

idx = _index(cik)
if idx.empty:
    st.warning(f"No 10-K or 10-Q from CIK {cik} in the data sets on disk.")
    st.stop()

base = idx["form"].str.replace("/A", "", regex=False).str.replace("T", "", regex=False)
keep = base.isin(kinds) & (amended | ~idx["form"].str.endswith("/A"))
shown = idx[keep].reset_index(drop=True)
if shown.empty:
    st.warning("No filings of that kind. Change the Forms picker in the sidebar.")
    st.stop()

company = str(idx["name"].iloc[0]).title()
st.subheader(f"{company} · CIK {cik}")
pick = st.selectbox(
    f"Filing ({len(shown)} on disk)", shown.index,
    format_func=lambda i: filings_mod.describe(shown.loc[i]),
)
row = shown.loc[pick]
period = int(row["period"].strftime("%Y%m%d")) if pd.notna(row["period"]) else None
stmts = _statements(row["adsh"], row["q"], period, row["form"].startswith("10-K"))

c1, c2, c3 = st.columns([2, 2, 3])
c1.link_button("Open the original on EDGAR ↗", filings_mod.edgar_url(cik, row["adsh"]))
long = filings_mod.to_frame(stmts)
if not long.empty:
    c2.download_button(
        "Download statements CSV", long.to_csv(index=False).encode(),
        f"{row['adsh']}.csv", "text/csv",
    )
c3.caption(f"Accession {row['adsh']} · in the {row['q'].removesuffix('.zip')} data set")

if not stmts:
    st.warning(
        "This filing has no financial statements in the data sets (some small filers and "
        "older amendments don't). The original on EDGAR has them."
    )
    st.stop()

# --- scale --------------------------------------------------------------------
filed_money = filings_mod.money_scale(stmts)
filed_shares = filings_mod.share_scale(stmts)
money_div = filings_mod.SCALES[filed_money if units == "As filed" else units]
share_div = filings_mod.SCALES[filed_shares if units == "As filed" else units]
money_dec = 0 if money_div <= filings_mod.SCALES[filed_money] else 1
share_dec = 0 if share_div <= filings_mod.SCALES[filed_shares] else 1


def fmt(v, ln) -> str:
    if ln["per_share"] or ln["plain"]:
        return filings_mod.format_value(v, per_share=True)
    if ln["shares"]:
        return filings_mod.format_value(v, share_div, decimals=share_dec)
    return filings_mod.format_value(v, money_div, decimals=money_dec)


currency = filings_mod.currency(stmts)


def _scale_word(div: float) -> str:
    unit = {"USD": "dollars"}.get(currency, currency)
    return {1.0: unit, 1e3: "thousands", 1e6: "millions", 1e9: "billions"}[div]


share_word = "share counts in full" if share_div == 1 else f"shares in {_scale_word(share_div)}"
money_word = _scale_word(money_div) + ("" if currency == "USD" or money_div == 1 else f" of {currency}")
theme.note(f"In {money_word}, except per-share amounts; {share_word}. "
           "Negative figures in parentheses, signed as the filing presents them.")

# --- the statements -----------------------------------------------------------
main = [s for s in stmts if not s.parenthetical]
paren = {s.code: s for s in stmts if s.parenthetical}
main += [s for s in paren.values() if s.code not in {m.code for m in main}]  # no statement to sit under
# the SEC leaves some statements unclassified, or tagged only per subsidiary: say so
have = {s.code for s in main if not s.parenthetical}
missing = [filings_mod.STATEMENTS[c].lower() for c in ("IS", "BS", "CF")
           if c not in have and not (c == "IS" and "CI" in have)]
if missing:
    st.info(f"The data set has no usable {' or '.join(missing)} for this filing; see the original on EDGAR.")
tabs = st.tabs([s.title for s in main])
for tab, s in zip(tabs, main):
    with tab:
        st.markdown(_table(s.lines, s.columns, fmt, show_tags=show_tags), unsafe_allow_html=True)

        if s.components:
            st.markdown("**By equity component**")
            theme.note("Most companies lay this statement out by component (paid-in capital, "
                       "retained earnings, AOCI …), and many tag their roll-forward lines only "
                       "per component, which is why the total column above can be sparse.")
            col = st.selectbox("Period", list(s.components), key=f"eq-{row['adsh']}")
            block = s.components[col]
            lines = pd.concat([s.lines[["label", "tag", "gap_before", "per_share", "shares", "plain"]], block], axis=1)
            st.markdown(_table(lines, list(block.columns), fmt, show_tags=show_tags), unsafe_allow_html=True)

        if s.code in paren and not s.parenthetical:
            p = paren[s.code]
            with st.expander("Parenthetical"):
                st.markdown(_table(p.lines, p.columns, fmt, show_tags=show_tags), unsafe_allow_html=True)
