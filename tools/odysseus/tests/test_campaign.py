from pathlib import Path

from odysseus.campaign import derive_campaign_id


def test_explicit_flag_wins():
    cwd = Path("/home/u/projects/exp-0/runs/2026-04-19_10-00_auto/seeds/c_seed_0000")
    assert derive_campaign_id("my-campaign", cwd=cwd) == "my-campaign"


def test_derives_from_runs_segment():
    cwd = Path("/home/u/projects/exp-0/runs/2026-04-19_10-00_auto/seeds/c_seed_0000")
    assert derive_campaign_id(None, cwd=cwd) == "2026-04-19_10-00_auto"


def test_derives_when_runs_is_last_segment():
    cwd = Path("/home/u/projects/exp-0/runs/a-campaign")
    assert derive_campaign_id(None, cwd=cwd) == "a-campaign"


def test_no_match_returns_none():
    assert derive_campaign_id(None, cwd=Path("/tmp")) is None


def test_empty_string_falls_through_to_cwd():
    cwd = Path("/home/u/projects/exp-0/runs/derived/seeds")
    assert derive_campaign_id("", cwd=cwd) == "derived"
