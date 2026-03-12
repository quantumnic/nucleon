"""Tests for criticality calculations."""

import pytest
from nucleon.fission.criticality import (
    critical_mass, four_factor_formula, six_factor_formula,
)


def test_u235_bare_sphere():
    """Bare sphere U-235: critical mass ~52 kg."""
    result = critical_mass('U-235', enrichment=1.0)
    assert 45 < result['critical_mass_kg'] < 60


def test_pu239_bare_sphere():
    """Bare sphere Pu-239: critical mass ~10 kg."""
    result = critical_mass('Pu-239', enrichment=1.0)
    assert 7 < result['critical_mass_kg'] < 15


def test_u233_bare_sphere():
    """Bare sphere U-233: critical mass ~16 kg."""
    result = critical_mass('U-233', enrichment=1.0)
    assert 12 < result['critical_mass_kg'] < 22


def test_reflected_less_than_bare():
    """Reflected critical mass should be less than bare."""
    bare = critical_mass('U-235', enrichment=1.0)
    reflected = critical_mass('U-235', enrichment=1.0, reflector='beryllium')
    assert reflected['critical_mass_kg'] < bare['critical_mass_kg']


def test_beryllium_reflector_u235():
    """U-235 with Be reflector: ~15 kg (literature range 7-20 kg)."""
    result = critical_mass('U-235', enrichment=1.0, reflector='beryllium')
    assert 5 < result['critical_mass_kg'] < 25


def test_k_effective_at_critical():
    """At critical, k_eff should be 1.0."""
    result = critical_mass('U-235')
    assert result['k_effective'] == 1.0


def test_low_enrichment_higher_mass():
    """Lower enrichment requires more mass."""
    high = critical_mass('U-235', enrichment=0.9)
    low = critical_mass('U-235', enrichment=0.5)
    assert low['critical_mass_kg'] > high['critical_mass_kg']


def test_four_factor_u235():
    """Four-factor formula for U-235: η ≈ 2.07."""
    result = four_factor_formula(fuel='U-235')
    assert abs(result['eta'] - 2.07) < 0.1


def test_four_factor_k_inf():
    """k_inf with ideal parameters should equal η."""
    result = four_factor_formula(fuel='U-235', epsilon=1.0, p=1.0, f=1.0)
    assert abs(result['k_inf'] - result['eta']) < 1e-10


def test_four_factor_typical_lwr():
    """Typical LWR: k_inf ≈ 1.0-1.4."""
    result = four_factor_formula(fuel='U-235', epsilon=1.03, p=0.87, f=0.90)
    assert 0.9 < result['k_inf'] < 1.8


def test_six_factor_leakage():
    """Six-factor with leakage should give k_eff < k_inf."""
    result = six_factor_formula(fuel='U-235', epsilon=1.03, p=0.87, f=0.90,
                                 P_FNL=0.97, P_TNL=0.95)
    assert result['k_eff'] < result['k_inf']


def test_unknown_isotope():
    with pytest.raises(ValueError):
        critical_mass('Am-241')


def test_cylinder_geometry():
    """Cylinder should work without error."""
    result = critical_mass('U-235', geometry='cylinder')
    assert result['critical_mass_kg'] > 0


def test_slab_geometry():
    """Slab geometry should work."""
    result = critical_mass('U-235', geometry='slab')
    assert result['critical_mass_kg'] > 0
