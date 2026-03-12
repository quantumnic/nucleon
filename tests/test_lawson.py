"""Tests for Lawson criterion and triple product."""

import pytest
from nucleon.fusion.lawson import (
    triple_product, ignition_condition, lawson_criterion,
)


def test_triple_product_calculation():
    """Basic triple product calculation."""
    tp = triple_product(1e20, 10, 3)
    assert tp == 1e20 * 10 * 3


def test_ignition_dt_triple_product():
    """D-T ignition requires n·T·τ > ~3 × 10²¹ keV·s·m⁻³."""
    crit = ignition_condition('D-T')
    assert crit['min_triple_product'] > 1e21
    assert crit['min_triple_product'] < 1e23


def test_ignition_optimal_temperature():
    """D-T optimal temperature for ignition ~15-50 keV."""
    crit = ignition_condition('D-T')
    assert 10 < crit['optimal_temperature_keV'] < 60


def test_ignition_q_infinite():
    """Ignition should have Q = infinity."""
    crit = ignition_condition('D-T')
    assert crit['Q_factor'] == float('inf')


def test_lawson_breakeven():
    """Test Lawson criterion evaluation at ITER-like parameters."""
    # ITER target: n=1e20 m⁻³, T=25 keV, τ=3.7s
    result = lawson_criterion(1e20, 25, 3.7, 'D-T', Q_target=10)
    assert result['triple_product'] > 0
    assert result['Q_achieved'] > 0
    assert result['P_fusion_density'] > 0


def test_lawson_subcritical():
    """Very poor confinement should give low Q."""
    result = lawson_criterion(1e18, 10, 0.001, 'D-T')
    assert result['Q_achieved'] < 1


def test_lawson_high_performance():
    """Very high n·T·τ should give high Q."""
    result = lawson_criterion(1e21, 25, 10, 'D-T')
    assert result['Q_achieved'] > 10


def test_dd_harder_than_dt():
    """D-D requires much higher triple product than D-T."""
    crit_dt = ignition_condition('D-T')
    crit_dd = ignition_condition('D-D_a')
    assert crit_dd['min_triple_product'] > crit_dt['min_triple_product']
