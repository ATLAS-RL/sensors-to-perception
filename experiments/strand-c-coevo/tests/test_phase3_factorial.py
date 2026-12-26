"""Phase 3 substitutions need a complete study-budget sample on both sides."""

import json
import sys

import pytest

from scripts.analyze_phase3 import _factorial_summary, _load_factorial, main


def save(root, variant, seed, train=50, evaluate=80, cap=500, completed=80):
    path = root / variant / f"seed_{seed:04d}" / "results.json"
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps(
            {
                "source_config_idx": 2,
                "label": variant,
                "variant_name": variant,
                "variant_axis": "sensor",
                "seed": seed,
                "args": {"training_episodes": train, "eval_episodes": evaluate, "max_steps": cap},
                "best_fitness_result": {"episodes_completed": completed},
                "best_fitness": 0.3 if train == 2 else 0.8 + seed / 100000,
            }
        )
    )


def test_mixed_budget_report(tmp_path, monkeypatch):
    for variant in ("self", "fixed_mild", "fixed_heavy"):
        for seed in (42, 123, 456, 789):
            save(tmp_path, variant, seed)
        if variant == "fixed_mild":
            save(tmp_path, variant, 1337, 2, 2, 50, 2)
        else:
            save(tmp_path, variant, 1337)
    out = tmp_path / "report"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys, "argv", ["analysis", "--factorial-only", "--phase3-dir", ".", "--out", str(out)]
    )
    assert main() == 0
    report = json.loads((out / "factorial_summary.json").read_text())
    cell = report["fixed_mild"]
    assert not cell["complete"] and cell["missing_seeds"] == [1337]
    assert cell["n"] == 4 and cell["mean"] == pytest.approx(0.803525)
    assert cell["excluded"][0]["fitness"] == 0.3
    assert cell["hedges_g_vs_self"] is None
    assert report["fixed_heavy"]["hedges_g_vs_self"] == 0
    text = (out / "analysis.md").read_text()
    assert "incomplete" in text and "fixed_mild/seed_1337/results.json" in text


@pytest.mark.parametrize("change", [{"train": 2}, {"evaluate": 2}, {"cap": 50}, {"completed": 2}])
def test_incomplete_control_blocks_effect(tmp_path, change):
    for seed in (42, 123):
        save(tmp_path, "self", seed, **change)
        save(tmp_path, "full_perception", seed)
    report = _factorial_summary(_load_factorial(tmp_path, seeds=(42, 123)))
    assert report["self"]["n"] == 0 and report["self"]["mean"] is None
    assert report["full_perception"]["complete"]
    assert report["full_perception"]["hedges_g_vs_self"] is None
