import csv

import pytest

from scripts.trial9_cohorts import MANIFEST, audit


def records():
    with MANIFEST.open() as file:
        return list(csv.DictReader(file))


def test_registered_and_fresh_contrasts(capsys):
    audit(list(reversed(records())))
    report = capsys.readouterr().out
    for label, effect in [
        ("June fresh", "+0.206323"),
        ("H1", "+0.365152"),
        ("later pool", "+0.188842"),
        ("later fresh", "+0.135358"),
        ("July vs learned", "-0.128367"),
    ]:
        assert any(line.startswith(label) and effect in line for line in report.splitlines())


@pytest.mark.parametrize("field,value", [("gaze_loss_weight", "0.001"), ("role", "fresh")])
def test_reject_mislabelled_selection_run(field, value):
    rows = records()
    next(r for r in rows if r["role"] == "selection")[field] = value
    with pytest.raises(ValueError, match="selection"):
        audit(rows)
