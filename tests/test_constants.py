"""Tests for physical constants."""

from nucleon import constants as C


def test_speed_of_light():
    assert C.SPEED_OF_LIGHT == 299_792_458.0


def test_planck_constant():
    assert C.PLANCK == 6.62607015e-34


def test_hbar():
    assert abs(C.HBAR - C.PLANCK / (2 * C.PI)) < 1e-43


def test_electron_charge():
    assert C.ELECTRON_CHARGE == 1.602176634e-19


def test_avogadro():
    assert C.AVOGADRO == 6.02214076e23


def test_boltzmann():
    assert C.BOLTZMANN == 1.380649e-23


def test_amu_mev():
    # AMU should be ~931.494 MeV/c²
    assert 931.4 < C.AMU_MEV < 931.6


def test_neutron_heavier_than_proton():
    assert C.NEUTRON_MASS > C.PROTON_MASS


def test_electron_mass_mev():
    assert abs(C.ELECTRON_MASS_MEV - 0.511) < 0.001


def test_fine_structure():
    assert abs(C.FINE_STRUCTURE - 1/137.036) < 1e-5
