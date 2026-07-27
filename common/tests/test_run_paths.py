"""Tests for atlas_commons.runtime.run_paths."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from atlas_commons.runtime import run_paths


@pytest.fixture
def fake_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "fake-repo"\nversion = "0.0.0"\n')
    monkeypatch.setenv("ATLAS_PROJECT_ROOT", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_project_root_walks_up_from_env(fake_repo: Path) -> None:
    assert run_paths.project_root() == fake_repo


def test_project_root_with_repo_name_assertion(fake_repo: Path, caplog) -> None:
    run_paths.project_root("fake-repo")
    run_paths.project_root("wrong-name")
    assert any("repo_name mismatch" in m for m in caplog.messages)


def test_campaign_dir_creates_layout(fake_repo: Path) -> None:
    cd = run_paths.campaign_dir("test-desc")
    assert cd.exists()
    assert (cd / "seeds").is_dir()
    assert cd.name.endswith("_test-desc")


def test_campaign_dir_reuses_same_day(fake_repo: Path) -> None:
    a = run_paths.campaign_dir("dup-desc")
    b = run_paths.campaign_dir("dup-desc")
    assert a == b


def test_seed_dir_layout(fake_repo: Path) -> None:
    cd = run_paths.campaign_dir("seedtest")
    sd = run_paths.seed_dir(cd, "cond_a", 42)
    assert sd.name == "cond_a_seed_0042"
    assert (sd / "logs").is_dir()
    assert (sd / "checkpoints").is_dir()


def test_seed_dir_sanitises_condition(fake_repo: Path) -> None:
    cd = run_paths.campaign_dir("sani")
    sd = run_paths.seed_dir(cd, "weird/cond name", 1)
    assert sd.name == "weird_cond_name_seed_0001"


def test_write_seed_metadata_roundtrip(fake_repo: Path) -> None:
    cd = run_paths.campaign_dir("rt")
    sd = run_paths.seed_dir(cd, "cond", 0)
    p = run_paths.write_seed_metadata(sd, condition="cond", seed=0)
    meta = json.loads(p.read_text())
    assert meta["condition"] == "cond"
    assert meta["seed"] == 0
    assert meta["status"] == "running"
    assert "start_time" in meta


def test_write_seed_metadata_preserves_start_time(fake_repo: Path) -> None:
    cd = run_paths.campaign_dir("preserve")
    sd = run_paths.seed_dir(cd, "cond", 1)
    p1 = run_paths.write_seed_metadata(sd, condition="cond", seed=1)
    start = json.loads(p1.read_text())["start_time"]
    p2 = run_paths.write_seed_metadata(sd, condition="cond", seed=1, status="completed")
    meta = json.loads(p2.read_text())
    assert meta["start_time"] == start
    assert meta["status"] == "completed"
    assert "end_time" in meta


def test_write_seed_metadata_recovers_from_nul_padded_file(fake_repo: Path) -> None:
    """CIFS regression: a NUL-padded metadata.json must not crash; it gets overwritten."""
    cd = run_paths.campaign_dir("cifs")
    sd = run_paths.seed_dir(cd, "cond", 2)
    meta_path = sd / "metadata.json"
    meta_path.write_bytes(b'{"condition":"cond","seed":2,"status":"running"}\x00\x00\x00\x00\x00')
    p = run_paths.write_seed_metadata(sd, condition="cond", seed=2, status="completed")
    meta = json.loads(p.read_text())
    assert meta["status"] == "completed"


def test_write_seed_metadata_recovers_from_garbage_file(fake_repo: Path) -> None:
    cd = run_paths.campaign_dir("garbage")
    sd = run_paths.seed_dir(cd, "cond", 3)
    (sd / "metadata.json").write_bytes(b"\xff\xfe\xfd not valid utf-8")
    p = run_paths.write_seed_metadata(sd, condition="cond", seed=3)
    meta = json.loads(p.read_text())
    assert meta["status"] == "running"


def test_campaign_from_env_resolves_env_var(fake_repo: Path, monkeypatch) -> None:
    target = fake_repo / "runs" / "explicit-campaign"
    monkeypatch.setenv("ATLAS_CAMPAIGN_DIR", str(target))
    cd = run_paths.campaign_from_env("fallback-desc")
    assert cd == target
    assert (cd / "seeds").is_dir()


def test_campaign_from_env_fallback_when_unset(fake_repo: Path, monkeypatch) -> None:
    monkeypatch.delenv("ATLAS_CAMPAIGN_DIR", raising=False)
    cd = run_paths.campaign_from_env("fallback-desc")
    assert cd.name.endswith("_fallback-desc")


def test_write_campaign_artifacts_with_dict_config(fake_repo: Path) -> None:
    cd = run_paths.campaign_dir("artifacts")
    run_paths.write_campaign_artifacts(cd, {"foo": "bar", "baz": 1})
    assert (cd / "config.yaml").exists()
    text = (cd / "config.yaml").read_text()
    assert "foo: bar" in text


def test_write_campaign_artifacts_with_none_skips_config(fake_repo: Path) -> None:
    cd = run_paths.campaign_dir("none-cfg")
    run_paths.write_campaign_artifacts(cd, None)
    assert not (cd / "config.yaml").exists()
