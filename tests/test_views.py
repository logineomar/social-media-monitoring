"""top_videos_views_relevant: views of each search's results without off-brand videos."""
import pandas as pd

from smm.views import METRIC, relevant_views, write_metric


def video(brand, kw, vid, views, ca="2026-12-08T21:31:26+00:00"):
    return {"source": "youtube", "kind": "video", "brand": brand, "keyword": kw, "id": vid,
            "collected_at": ca, "extra": {"view_count": views}}


RAW = [video("Etihad", "تجربة طيران الاتحاد", "v1", 100),
       video("Etihad", "تجربة طيران الاتحاد", "v_emirates", 1_000),     # an Emirates video
       video("Emirates", "Fly Emirates", "v_emirates", 1_000),
       video("Etihad", "تجربة طيران الاتحاد", "v1", 150, ca="2026-12-09T21:00:00+00:00"),
       {"source": "youtube", "kind": "comment", "brand": "Etihad", "keyword": "x", "id": "c1",
        "collected_at": "2026-12-08T21:31:26+00:00", "extra": {}}]
REJECTED = [{"brand": "Etihad", "id": "v_emirates", "kind": "video"}]


def test_off_brand_video_left_out_only_for_the_brand_that_rejected_it():
    rows = {(r["brand"], r["collected_at"][:10]): r for r in relevant_views(RAW, REJECTED)}
    assert len(rows) == 3                                          # one row per search, comments ignored
    assert rows[("Etihad", "2026-12-08")]["value"] == 100           # 1,000 off-brand views removed
    assert rows[("Emirates", "2026-12-08")]["value"] == 1_000       # still counts for Emirates
    assert rows[("Etihad", "2026-12-09")]["value"] == 150           # each run separately
    assert all(r["metric"] == METRIC and r["source"] == "youtube" for r in rows.values())


def test_without_rejections_it_equals_the_old_metric():
    assert sum(r["value"] for r in relevant_views(RAW, []) if r["brand"] == "Etihad") == 1_250


def test_write_metric_replaces_its_rows_and_keeps_the_others(tmp_path):
    path = tmp_path / "brand_metrics.csv"
    pd.DataFrame([{"date": "2026-12-08", "collected_at": "2026-12-08T17:10:00+00:00", "brand": "Etihad",
                   "source": "youtube", "metric": "top_videos_views", "detail": "x", "value": "1100"}]
                 ).to_csv(path, index=False, encoding="utf-8-sig")
    rows = relevant_views(RAW, REJECTED)
    write_metric(rows, path)
    write_metric(rows, path)                                       # a rerun does not duplicate
    out = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)
    assert (out["metric"] == METRIC).sum() == 3
    assert out[out["metric"] == "top_videos_views"]["value"].tolist() == [1100]
