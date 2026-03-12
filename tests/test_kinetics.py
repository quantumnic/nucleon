"""Tests for point kinetics equations."""

import numpy as np
import pytest
from nucleon.fission.kinetics import (
    simulate_kinetics, get_delayed_data, inhour_equation,
    reactivity_dollars, dollars_to_reactivity,
)


def test_delayed_data_u235():
    """U-235 delayed neutron data should have 6 groups."""
    data = get_delayed_data('U-235')
    assert len(data.beta_i) == 6
    assert len(data.lambda_i) == 6
    assert abs(data.beta_eff - 0.0065) < 0.001


def test_delayed_data_pu239():
    """Pu-239: β_eff ≈ 0.0021."""
    data = get_delayed_data('Pu-239')
    assert abs(data.beta_eff - 0.0021) < 0.001


def test_beta_sum_approx():
    """Sum of β_i should approximately equal β_eff."""
    data = get_delayed_data('U-235')
    assert abs(sum(data.beta_i) - data.beta_eff) < 0.001


def test_steady_state():
    """At zero reactivity, neutron population should remain constant."""
    result = simulate_kinetics(
        rho_history=[(0.0, 0.0)],
        t_end=1.0, dt=0.01, n0=1.0
    )
    # Should stay near 1.0
    assert all(0.9 < n < 1.1 for n in result['neutron_pop'])


def test_subcritical_decrease():
    """Negative reactivity should decrease neutron population."""
    result = simulate_kinetics(
        rho_history=[(0.0, -0.01)],
        t_end=5.0, dt=0.01, n0=1.0
    )
    assert result['neutron_pop'][-1] < result['neutron_pop'][0]


def test_supercritical_increase():
    """Small positive reactivity should increase neutron population."""
    result = simulate_kinetics(
        rho_history=[(0.0, 0.001)],
        t_end=5.0, dt=0.01, n0=1.0
    )
    assert result['neutron_pop'][-1] > result['neutron_pop'][0]


def test_prompt_critical():
    """Prompt critical (ρ > β) should cause rapid increase."""
    data = get_delayed_data('U-235')
    rho = data.beta_eff * 1.5  # 1.5 dollars
    result = simulate_kinetics(
        rho_history=[(0.0, rho)],
        t_end=0.1, dt=0.0001, n0=1.0
    )
    # Should increase significantly (prompt supercritical)
    assert result['neutron_pop'][-1] > 10 * result['neutron_pop'][0]


def test_reactivity_dollars_conversion():
    """Dollar conversion should be consistent."""
    data = get_delayed_data('U-235')
    rho = 0.003
    dollars = reactivity_dollars(rho, 'U-235')
    rho_back = dollars_to_reactivity(dollars, 'U-235')
    assert abs(rho - rho_back) < 1e-15


def test_one_dollar():
    """1 dollar = β_eff."""
    rho = dollars_to_reactivity(1.0, 'U-235')
    assert abs(rho - 0.0065) < 0.001


def test_output_arrays():
    """Simulate should return properly sized arrays."""
    result = simulate_kinetics(
        rho_history=[(0.0, 0.0)],
        t_end=1.0, dt=0.01
    )
    assert len(result['time']) == len(result['neutron_pop'])
    assert result['precursors'].shape[0] == 6


def test_unknown_fuel():
    with pytest.raises(ValueError):
        get_delayed_data('Am-241')
