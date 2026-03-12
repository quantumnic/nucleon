"""Tests for fusion cross-sections (Bosch-Hale)."""

import pytest
from nucleon.fusion.cross_sections import fusion_cross_section, q_value, REACTIONS


def test_dt_peak_cross_section():
    """D-T cross-section peaks near 64 keV at ~5000 mb."""
    # The peak is broad; check value at 64 keV
    sigma = fusion_cross_section('D-T', 64)
    assert 3000 < sigma < 6000


def test_dt_cross_section_at_100kev():
    """D-T at 100 keV: ~4000 mb."""
    sigma = fusion_cross_section('D-T', 100)
    assert 2000 < sigma < 6000


def test_dt_low_energy():
    """D-T at 1 keV: very small cross-section."""
    sigma = fusion_cross_section('D-T', 1)
    assert sigma < 1  # mb


def test_dd_cross_section_1000kev():
    """D-D at 1000 keV: ~50-150 mb."""
    sigma_a = fusion_cross_section('D-D_a', 1000)
    sigma_b = fusion_cross_section('D-D_b', 1000)
    assert 10 < sigma_a < 200
    assert 10 < sigma_b < 200


def test_dt_larger_than_dd():
    """D-T has much larger cross-section than D-D at same energy."""
    sigma_dt = fusion_cross_section('D-T', 50)
    sigma_dd = fusion_cross_section('D-D_a', 50)
    assert sigma_dt > 10 * sigma_dd


def test_dhe3_cross_section():
    """D-He3 at 200 keV should be significant."""
    sigma = fusion_cross_section('D-He3', 200)
    assert sigma > 10  # mb


def test_cross_section_positive():
    """Cross-sections should always be non-negative."""
    for rxn in ['D-T', 'D-D_a', 'D-D_b', 'D-He3']:
        for E in [1, 10, 50, 100, 500, 1000]:
            assert fusion_cross_section(rxn, E) >= 0


def test_zero_energy():
    """Zero energy should return 0."""
    assert fusion_cross_section('D-T', 0) == 0


def test_q_value_dt():
    """D-T Q-value: 17.586 MeV."""
    assert abs(q_value('D-T') - 17.586) < 0.001


def test_q_value_dd_a():
    """D-D_a Q-value: 3.268 MeV."""
    assert abs(q_value('D-D_a') - 3.268) < 0.001


def test_reactions_list():
    """REACTIONS should contain expected entries."""
    assert 'D-T' in REACTIONS
    assert 'D-D_a' in REACTIONS
    assert 'D-He3' in REACTIONS


def test_unknown_reaction():
    with pytest.raises(ValueError):
        fusion_cross_section('p-p', 100)
