"""Tests for fission neutron cross-sections."""

import pytest
from nucleon.fission.cross_sections import (
    fission_cross_section, capture_cross_section,
    total_cross_section, alpha_ratio,
)


def test_u235_thermal_fission():
    """U-235 thermal fission: σ_f ≈ 585 barn."""
    sigma = fission_cross_section('U-235', 0.0253)
    assert abs(sigma - 584.4) < 1.0


def test_u235_fast_fission():
    """U-235 at 1 MeV: σ_f ≈ 1.2 barn."""
    sigma = fission_cross_section('U-235', 1e6)
    assert 0.5 < sigma < 2.0


def test_pu239_thermal_fission():
    """Pu-239 thermal fission: σ_f ≈ 747 barn."""
    sigma = fission_cross_section('Pu-239', 0.0253)
    assert abs(sigma - 747.4) < 1.0


def test_u238_thermal_negligible():
    """U-238 thermal fission is negligible (< 0.001 barn)."""
    sigma = fission_cross_section('U-238', 0.0253)
    assert sigma < 0.001


def test_u238_fast_threshold():
    """U-238 has a fission threshold around 1 MeV."""
    sigma_slow = fission_cross_section('U-238', 1e5)
    sigma_fast = fission_cross_section('U-238', 1e6)
    assert sigma_fast > sigma_slow * 10


def test_u235_capture_thermal():
    """U-235 thermal capture: σ_γ ≈ 99 barn."""
    sigma = capture_cross_section('U-235', 0.0253)
    assert abs(sigma - 98.7) < 1.0


def test_u238_capture_thermal():
    """U-238 thermal capture: σ_γ ≈ 2.68 barn."""
    sigma = capture_cross_section('U-238', 0.0253)
    assert abs(sigma - 2.68) < 0.1


def test_total_greater_than_fission():
    """Total cross-section should be ≥ fission + capture."""
    sigma_t = total_cross_section('U-235', 0.0253)
    sigma_f = fission_cross_section('U-235', 0.0253)
    sigma_c = capture_cross_section('U-235', 0.0253)
    assert sigma_t >= sigma_f + sigma_c - 1  # small tolerance


def test_alpha_ratio_u235_thermal():
    """α = σ_γ/σ_f for U-235 thermal ≈ 0.169."""
    alpha = alpha_ratio('U-235', 0.0253)
    assert abs(alpha - 98.7/584.4) < 0.01


def test_cross_section_1_over_v():
    """At low energies, σ ∝ 1/v ∝ 1/√E (approximately)."""
    sigma1 = fission_cross_section('U-235', 0.0253)
    sigma2 = fission_cross_section('U-235', 0.1)
    # Should decrease with energy (1/v law)
    assert sigma1 > sigma2


def test_unknown_isotope():
    with pytest.raises(ValueError):
        fission_cross_section('Am-241', 0.0253)


def test_pu239_higher_than_u235_thermal():
    """Pu-239 has higher thermal fission cross-section than U-235."""
    assert fission_cross_section('Pu-239', 0.0253) > fission_cross_section('U-235', 0.0253)
