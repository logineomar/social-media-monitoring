"""Task 1: frozen snapshots with a manifest."""
import json

import pytest

from smm.snapshot import freeze, sha256_of, verify_snapshot


@pytest.fixture
def project(tmp_path):
    (tmp_path / "data" / "processed").mkdir(parents=True)
    (tmp_path / "data" / "labelled").mkdir(parents=True)
    (tmp_path / "data" / "processed" / "mentions.csv").write_text(
        "id,brand,source,lang,split\n1,Emirates,youtube,en,train\n2,Etihad,youtube,ar,test\n"
        "3,Emirates,news_rss,en,train\n", encoding="utf-8-sig")
    (tmp_path / "data" / "processed" / "mentions.jsonl").write_text('{"id": 1}\n{"id": 2}\n', encoding="utf-8")
    (tmp_path / "data" / "processed" / ".gitkeep").write_text("")
    (tmp_path / "data" / "labelled" / "skytrax.csv").write_text(
        "id,brand,lang,label,split\n1,Emirates,en,positive,train\n", encoding="utf-8")
    return tmp_path


def test_freeze_copies_and_describes_files(project):
    out = project / "data" / "snapshots" / "2026-12-21"
    m = freeze(project, out)
    assert set(m["files"]) == {"processed/mentions.csv", "processed/mentions.jsonl", "labelled/skytrax.csv"}
    csv = m["files"]["processed/mentions.csv"]
    assert csv["rows"] == 3 and csv["counts"]["brand"] == {"Emirates": 2, "Etihad": 1}
    assert csv["counts"]["brand/source/lang"]["Emirates/youtube/en"] == 1
    assert csv["sha256"] == sha256_of(project / "data" / "processed" / "mentions.csv")
    assert m["files"]["processed/mentions.jsonl"]["rows"] == 2
    assert m["files"]["labelled/skytrax.csv"]["counts"]["label"] == {"positive": 1}
    assert json.loads((out / "manifest.json").read_text(encoding="utf-8"))["files"] == m["files"]
    assert set(m["git"]) == {"commit", "branch", "uncommitted_changes"}


def test_snapshot_is_not_overwritten_by_accident(project):
    out = project / "snap"
    freeze(project, out)
    with pytest.raises(FileExistsError):
        freeze(project, out)
    freeze(project, out, force=True)


def test_verify_detects_changes(project):
    out = project / "snap"
    freeze(project, out)
    assert set(verify_snapshot(out).values()) == {"ok"}
    (out / "processed" / "mentions.csv").write_text("changed", encoding="utf-8")
    (out / "labelled" / "skytrax.csv").unlink()
    v = verify_snapshot(out)
    assert v["processed/mentions.csv"] == "changed" and v["labelled/skytrax.csv"] == "missing"
