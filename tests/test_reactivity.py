"""Tests for fusion reactivity ⟨σv⟩."""

import pytest
from nucleon.fusion.reactivity import reactivity, reactivity_numerical


def test_dt_reactivity_at_20kev():
    """D-T at 20 keV: ⟨σv⟩ ≈ 2.5-4.5 × 10⁻²² m³/s."""
    sv = reactivity('D-T', 20)
    assert 1e-22 < sv < 6e-22


def test_dt_reactivity_peak():
    """D-T peak ⟨σv⟩ around 60-80 keV."""
    sv_64 = reactivity('D-T', 64)
    assert 2e-22 < sv_64 < 1e-21


def test_dt_reactivity_increases_to_peak():
    """Reactivity should increase from 5 to 50 keV for D-T."""
    sv_5 = reactivity('D-T', 5)
    sv_50 = reactivity('D-T', 50)
    assert sv_50 > sv_5


def test_dd_much_smaller_than_dt():
    """D-D reactivity should be ~100× smaller than D-T."""
    sv_dt = reactivity('D-T', 20)
    sv_dd = reactivity('D-D', 20)
    assert sv_dt > 10 * sv_dd


def test_dd_combined():
    """D-D should be sum of D-D_a and D-D_b channels."""
    sv_a = reactivity('D-D_a', 50)
    sv_b = reactivity('D-D_b', 50)
    sv_total = reactivity('D-D', 50)
    assert abs(sv_total - (sv_a + sv_b)) < 1e-30


def test_zero_temperature():
    """Zero temperature should give zero reactivity."""
    assert reactivity('D-T', 0) == 0.0


def test_positive_values():
    """Reactivity should always be positive for T > 0."""
    for T in [1, 5, 10, 50, 100]:
        assert reactivity('D-T', T) > 0


def test_dhe3_reactivity():
    """D-He3 should give reasonable values."""
    sv = reactivity('D-He3', 50)
    assert sv > 0


def test_unknown_reaction():
    with pytest.raises(ValueError):
        reactivity('p-p', 20)
