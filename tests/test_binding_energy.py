"""Tests for binding energy calculations (Bethe-Weizsäcker)."""

import pytest
from nucleon.fission.binding_energy import (
    binding_energy, binding_energy_per_nucleon, mass_excess, separation_energy,
)


def test_hydrogen_no_binding():
    """Single nucleon has zero binding energy."""
    assert binding_energy(1, 1) == 0.0


def test_he4_binding():
    """He-4 binding energy ~28.3 MeV experimentally.
    Semi-empirical formula is known to be inaccurate for light nuclei (A<12).
    Expect ~20-30 MeV."""
    be = binding_energy(2, 4)
    assert 15 < be < 35  # semi-empirical is poor for very light nuclei


def test_fe56_binding_per_nucleon():
    """Fe-56 has highest B/A ≈ 8.79 MeV (semi-empirical)."""
    ba = binding_energy_per_nucleon(26, 56)
    assert abs(ba - 8.79) < 0.15


def test_u235_binding():
    """U-235 total binding energy ~1784 MeV."""
    be = binding_energy(92, 235)
    assert 1750 < be < 1830


def test_u238_binding():
    """U-238 total binding energy ~1802 MeV."""
    be = binding_energy(92, 238)
    assert 1770 < be < 1840


def test_c12_binding_per_nucleon():
    """C-12: B/A ≈ 7.68 MeV."""
    ba = binding_energy_per_nucleon(6, 12)
    assert abs(ba - 7.68) < 0.3


def test_o16_binding_per_nucleon():
    """O-16: B/A ≈ 7.98 MeV."""
    ba = binding_energy_per_nucleon(8, 16)
    assert abs(ba - 7.98) < 0.3


def test_binding_energy_increases_with_A():
    """Total binding energy should generally increase with A."""
    be_12 = binding_energy(6, 12)
    be_56 = binding_energy(26, 56)
    be_238 = binding_energy(92, 238)
    assert be_12 < be_56 < be_238


def test_per_nucleon_peak_near_iron():
    """B/A should peak near Fe-56 (A≈56), not at light or heavy nuclei."""
    ba_he = binding_energy_per_nucleon(2, 4)
    ba_fe = binding_energy_per_nucleon(26, 56)
    ba_u = binding_energy_per_nucleon(92, 238)
    assert ba_fe > ba_he
    assert ba_fe > ba_u


def test_even_even_pairing():
    """Even-even nuclei should have higher B than even-odd neighbors."""
    be_even = binding_energy(26, 56)   # Fe-56 (even-even)
    be_odd = binding_energy(25, 55)    # Mn-55 (odd-even)
    # B/A of Fe-56 should be higher
    assert be_even / 56 > be_odd / 55


def test_mass_excess_c12():
    """Mass excess of C-12 should be near 0 (definition of AMU)."""
    delta = mass_excess(6, 12)
    assert abs(delta) < 5  # MeV, semi-empirical won't be exact


def test_separation_energy_positive():
    """Neutron separation energy should be positive for stable nuclei."""
    sn = separation_energy(26, 56, 'n')
    assert sn > 0


def test_separation_energy_proton():
    """Proton separation energy should be positive for stable nuclei."""
    sp = separation_energy(26, 56, 'p')
    assert sp > 0


def test_invalid_nucleus():
    with pytest.raises(ValueError):
        binding_energy(10, 5)  # Z > A


def test_invalid_particle():
    with pytest.raises(ValueError):
        separation_energy(26, 56, 'alpha')
