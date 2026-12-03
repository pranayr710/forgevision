import pytest

from decision.decide import (
    AnomalyThresholds, Verdict, check_dimension, decide, fit_thresholds, load_spec, triage_rates)

SPEC = load_spec("decision/specs/m16_banjo.json")


def test_dimension_bands():
    tol = SPEC["shaft_length"]                      # 47.0 +/- 0.20, review band 25%
    assert check_dimension("L", 47.10, tol, 0.25).verdict is Verdict.PASS     # 50%
    assert check_dimension("L", 47.17, tol, 0.25).verdict is Verdict.REVIEW   # 85%
    assert check_dimension("L", 46.79, tol, 0.25).verdict is Verdict.REJECT   # 105%
    d = check_dimension("L", None, tol, 0.25)
    assert d.verdict is Verdict.REVIEW and "not measured" in d.reasons[0]


def test_asymmetric_tolerance_uses_the_right_side():
    tol = {"nominal": 0.0, "tol_plus": 0.05, "tol_minus": 0.0}      # roundness
    assert check_dimension("R", 0.01, tol, 0.25).verdict is Verdict.PASS
    assert check_dimension("R", -0.001, tol, 0.25).verdict is Verdict.REJECT


def test_part_verdict_is_the_worst_check_with_all_reasons():
    m = {"shaft_length": 47.02, "shaft_diameter": 16.30}
    d = decide(SPEC, m)
    assert d.verdict is Verdict.REJECT and len(d.reasons) == 2
    thr = AnomalyThresholds(1.0, 2.0)
    assert decide(SPEC, {"shaft_length": 47.0, "shaft_diameter": 15.92}, 1.5, thr).verdict \
        is Verdict.REVIEW
    assert decide(SPEC, {"shaft_length": 47.0, "shaft_diameter": 15.92}, None, thr).verdict \
        is Verdict.REVIEW


def test_thresholds_from_validation():
    sep = fit_thresholds([0.1, 0.2, 0.3], [0.6, 0.9])
    assert sep.t_pass == sep.t_reject == pytest.approx(0.45)
    ov = fit_thresholds([0.1, 0.2, 0.7], [0.5, 0.9])          # overlap 0.5..0.7
    assert ov.t_pass < 0.5 and ov.t_reject > 0.7
    r = triage_rates(ov, [0.1, 0.2, 0.7], [0.5, 0.9])
    assert r["escaped_defects"] == 0 and r["false_rejects"] == 0
    assert r["review_rate"] == pytest.approx(2 / 5)            # 0.7 and 0.5 go to a person
    with pytest.raises(ValueError):
        fit_thresholds([], [1.0])
