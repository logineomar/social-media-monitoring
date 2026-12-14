"""Statistics on collected and processed mentions (for testing and the report)."""
from __future__ import annotations

from collections import Counter


def _count(records, key, top=None):
    c = Counter((r.get(key) or "(none)") for r in records)
    return dict(c.most_common(top))


def brand_by_source(records: list[dict]) -> dict:
    """{brand: {source: count}}, brands in order of first appearance."""
    out: dict[str, Counter] = {}
    for r in records:
        out.setdefault(r.get("brand") or "(none)", Counter())[r.get("source") or "(none)"] += 1
    return {b: dict(c) for b, c in out.items()}


def collection_stats(records: list[dict]) -> dict:
    dates = sorted(r["created_at"][:10] for r in records if r.get("created_at"))
    return {
        "total": len(records),
        "by_brand": _count(records, "brand"),
        "by_source": _count(records, "source"),
        "by_kind": _count(records, "kind"),
        "by_keyword": _count(records, "keyword"),
        "top_channels": _count(records, "channel", top=15),
        "date_range": [dates[0], dates[-1]] if dates else None,
        "unique_ids": len({(r.get("brand"), r.get("source"), r.get("id")) for r in records}),
    }


def processed_stats(records: list[dict]) -> dict:
    n = len(records) or 1
    return {
        "total": len(records),
        "by_brand": _count(records, "brand"),
        "by_brand_and_source": brand_by_source(records),
        "by_source": _count(records, "source"),
        "by_source_type": _count(records, "source_type"),
        "by_language": _count(records, "lang"),
        "by_source_and_language": dict(Counter(f"{r['source']}/{r['lang']}" for r in records)),
        "avg_tokens": round(sum(r["n_tokens"] for r in records) / n, 1),
        "top_tokens": dict(Counter(t for r in records for t in r["tokens_nostop"]).most_common(30)),
    }


def _brand_table(by_brand_source: dict) -> str:
    sources = sorted({s for c in by_brand_source.values() for s in c})
    head = "| Brand | " + " | ".join(sources) + " | Total |\n|---|" + "---|" * (len(sources) + 1)
    rows = [f"| {b} | " + " | ".join(str(c.get(s, 0)) for s in sources) + f" | {sum(c.values())} |"
            for b, c in by_brand_source.items()]
    return head + "\n" + "\n".join(rows) + "\n"


FUNNEL_HEADERS = {"raw": "Raw records", "after_repeat_collections": "After repeat collections",
                  "after_quality_filters": "After quality filters",
                  "after_relevance_filter": "After relevance filter", "final": "Final"}


def funnel_table(funnel: dict) -> str:
    """funnel = {brand: {source: {step: rows}}} (from preprocess_by_brand) -> markdown table
    with one row per brand and source, a total row per brand and a grand total."""
    if not funnel:
        return "(no funnel)\n"
    steps = list(FUNNEL_HEADERS)
    lines = ["| Brand | Source | " + " | ".join(FUNNEL_HEADERS.values()) + " | Kept (of unique) |",
             "|---|---|" + "---:|" * (len(steps) + 1)]

    def row(brand: str, source: str, counts: dict) -> str:
        # Share of the unique posts that end up in the dataset; raw counts every daily
        # re-collection of the same post again, so it is not a fair base.
        unique = counts["after_repeat_collections"]
        kept = f"{100 * counts['final'] / unique:.1f}%" if unique else "-"
        return f"| {brand} | {source} | " + " | ".join(str(counts[s]) for s in steps) + f" | {kept} |"

    grand = dict.fromkeys(steps, 0)
    for brand, by_source in funnel.items():
        total = dict.fromkeys(steps, 0)
        for source, counts in by_source.items():
            lines.append(row(brand, source, counts))
            for s in steps:
                total[s] += counts[s]
                grand[s] += counts[s]
        lines.append(row(f"**{brand}**", "**all**", total))
    lines.append(row("**All brands**", "**all**", grand))
    return "\n".join(lines) + "\n"


def to_markdown(collected: dict, report: dict, processed: dict) -> str:
    def table(d: dict, h1: str, h2: str = "Count") -> str:
        rows = "\n".join(f"| {k} | {v} |" for k, v in d.items())
        return f"| {h1} | {h2} |\n|---|---|\n{rows}\n"

    removed_total = sum(report["removed"].values())
    return "\n".join([
        "# Data collection and preprocessing report\n",
        f"**Raw mentions collected:** {collected['total']}  ",
        f"**Date range:** {collected['date_range']}  ",
        f"**After preprocessing:** {report['output']} ({removed_total} removed)\n",
        "## Mentions per source (raw)\n", table(collected["by_source"], "Source"),
        "## Mentions per keyword (raw)\n", table(collected["by_keyword"], "Keyword"),
        "## Top channels (raw)\n", table(collected["top_channels"], "Channel"),
        "## Records removed during preprocessing\n", table(report["removed"], "Reason"),
        "## Data funnel (rows left after each step)\n",
        "- **Repeat collections:** the same post collected again by another daily run or keyword.\n"
        "- **Quality filters:** empty after cleaning, fewer than 2 tokens, not Arabic/English, "
        "older than `min_date`.\n"
        "- **Relevance filter:** not about the brand (keyword rules; comments and replies under a "
        "relevant video and reviews of the brand's app count as relevant).\n"
        "- **Final:** repeated texts removed (reposts, syndicated headlines, copy-paste spam). "
        "There is no other spam filter.\n",
        funnel_table(report.get("funnel", {})),
        "## Mentions per brand and source (clean)\n",
        _brand_table(processed.get("by_brand_and_source", {})),
        "These are **sampled** counts: every source has a cap per search, so they are not share of "
        "voice on their own. See the README section \"Share of voice\".\n",
        "## Mentions per source (clean)\n", table(processed["by_source"], "Source"),
        "## Mentions per source type (clean)\n",
        table(processed.get("by_source_type", {}), "Source type"),
        "## Mentions per language (clean)\n", table(processed["by_language"], "Language"),
        f"Average tokens per mention: **{processed['avg_tokens']}**\n",
        "## Most frequent words (stopwords removed)\n", table(processed["top_tokens"], "Token"),
    ])
