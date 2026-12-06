"""Statistics on collected and processed mentions (for testing and the report)."""
from __future__ import annotations

from collections import Counter


def _count(records, key, top=None):
    c = Counter((r.get(key) or "(none)") for r in records)
    return dict(c.most_common(top))


def collection_stats(records: list[dict]) -> dict:
    dates = sorted(r["created_at"][:10] for r in records if r.get("created_at"))
    return {
        "total": len(records),
        "by_source": _count(records, "source"),
        "by_kind": _count(records, "kind"),
        "by_keyword": _count(records, "keyword"),
        "top_channels": _count(records, "channel", top=15),
        "date_range": [dates[0], dates[-1]] if dates else None,
        "unique_ids": len({(r.get("source"), r.get("id")) for r in records}),
    }


def processed_stats(records: list[dict]) -> dict:
    n = len(records) or 1
    return {
        "total": len(records),
        "by_source": _count(records, "source"),
        "by_language": _count(records, "lang"),
        "by_source_and_language": dict(Counter(f"{r['source']}/{r['lang']}" for r in records)),
        "avg_tokens": round(sum(r["n_tokens"] for r in records) / n, 1),
        "top_tokens": dict(Counter(t for r in records for t in r["tokens_nostop"]).most_common(30)),
    }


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
        "## Mentions per source (clean)\n", table(processed["by_source"], "Source"),
        "## Mentions per language (clean)\n", table(processed["by_language"], "Language"),
        f"Average tokens per mention: **{processed['avg_tokens']}**\n",
        "## Most frequent words (stopwords removed)\n", table(processed["top_tokens"], "Token"),
    ])
