"""Tests for radioactive decay calculations."""

import math
import numpy as np
import pytest
from nucleon.fission.decay import (
    activity, specific_activity, decay_chain_simulation,
    decay_constant, DECAY_CHAINS,
)
from nucleon.units import YEAR_SECONDS


def test_u238_halflife_chain():
    """U-238 decay chain starts with correct half-life."""
    chain = DECAY_CHAINS['U-238']
    t_half = chain[0][1]  # seconds
    t_half_years = t_half / YEAR_SECONDS
    assert abs(t_half_years - 4.468e9) / 4.468e9 < 0.01  # 1% tolerance


def test_u238_chain_ends_pb206():
    """U-238 chain should end at Pb-206 (stable)."""
    chain = DECAY_CHAINS['U-238']
    assert chain[-1][0] == 'Pb-206'
    assert chain[-1][1] is None  # stable


def test_u235_chain_ends_pb207():
    """U-235 chain should end at Pb-207."""
    chain = DECAY_CHAINS['U-235']
    assert chain[-1][0] == 'Pb-207'


def test_th232_chain_ends_pb208():
    """Th-232 chain ends at Pb-208."""
    chain = DECAY_CHAINS['Th-232']
    assert chain[-1][0] == 'Pb-208'


def test_decay_constant_positive():
    """Decay constant should be positive for any half-life."""
    lam = decay_constant(1000.0)
    assert lam > 0
    assert abs(lam - math.log(2) / 1000.0) < 1e-15


def test_decay_constant_zero_for_stable():
    """Stable isotope (None half-life) gives λ = 0."""
    assert decay_constant(None) == 0.0


def test_activity_u238():
    """Activity of 1 g U-238: ~12,400 Bq."""
    A = activity('U-238', 1.0)
    assert 10000 < A < 15000  # Bq


def test_activity_cs137():
    """Specific activity of Cs-137: ~3.2e12 Bq/g."""
    A = activity('Cs-137', 1.0)
    assert 2e12 < A < 5e12


def test_activity_decay_over_time():
    """Activity should decrease exponentially."""
    A0 = activity('Sr-90', 1.0, t_seconds=0)
    # Half-life of Sr-90 ≈ 28.8 years
    t_half = 28.8 * YEAR_SECONDS
    A_half = activity('Sr-90', 1.0, t_seconds=t_half)
    assert abs(A_half / A0 - 0.5) < 0.01


def test_activity_stable_isotope():
    """Stable isotope should have zero activity."""
    A = activity('Pb-206', 1.0)
    assert A == 0.0


def test_specific_activity_u238():
    """Specific activity of U-238 ≈ 12,400 Bq/g."""
    sa = specific_activity('U-238')
    assert 10000 < sa < 15000


def test_decay_chain_parent_decay():
    """In U-238 chain simulation, parent should decay exponentially."""
    times = np.array([0, 1e9 * YEAR_SECONDS, 4.468e9 * YEAR_SECONDS])
    result = decay_chain_simulation('U-238', 1.0, times)

    atoms_u238 = result['atoms']['U-238']
    # At t = 0, all atoms are U-238
    assert atoms_u238[0] > 0
    # At one half-life, should be ~50%
    ratio = atoms_u238[2] / atoms_u238[0]
    assert abs(ratio - 0.5) < 0.05


def test_decay_chain_conservation():
    """Total atoms should be approximately conserved."""
    times = np.array([0.0, 1e6 * YEAR_SECONDS])
    result = decay_chain_simulation('U-238', 1.0, times)

    total_0 = sum(result['atoms'][iso][0] for iso in result['isotopes'])
    total_1 = sum(result['atoms'][iso][1] for iso in result['isotopes'])

    # Conservation should hold within ~10% for short times
    assert abs(total_0 - total_1) / total_0 < 0.15


def test_unknown_chain():
    with pytest.raises(ValueError):
        decay_chain_simulation('Fe-56', 1.0, [0, 1000])
