"""
Unit conversion utilities for nuclear physics.

Covers energy, cross-section, mass, time, and temperature conversions
commonly needed in fission and fusion calculations.
"""

from . import constants as C


# ---------------------------------------------------------------------------
# Energy conversions
# ---------------------------------------------------------------------------

def MeV_to_J(E_MeV: float) -> float:
    """Convert energy from MeV to Joules."""
    return E_MeV * 1e6 * C.ELECTRON_CHARGE


def J_to_MeV(E_J: float) -> float:
    """Convert energy from Joules to MeV."""
    return E_J / (1e6 * C.ELECTRON_CHARGE)


def eV_to_J(E_eV: float) -> float:
    """Convert energy from eV to Joules."""
    return E_eV * C.ELECTRON_CHARGE


def J_to_eV(E_J: float) -> float:
    """Convert energy from Joules to eV."""
    return E_J / C.ELECTRON_CHARGE


def keV_to_MeV(E_keV: float) -> float:
    """Convert energy from keV to MeV."""
    return E_keV * 1e-3


def MeV_to_keV(E_MeV: float) -> float:
    """Convert energy from MeV to keV."""
    return E_MeV * 1e3


def keV_to_J(E_keV: float) -> float:
    """Convert energy from keV to Joules."""
    return E_keV * 1e3 * C.ELECTRON_CHARGE


def J_to_keV(E_J: float) -> float:
    """Convert energy from Joules to keV."""
    return E_J / (1e3 * C.ELECTRON_CHARGE)


# ---------------------------------------------------------------------------
# Cross-section conversions
# ---------------------------------------------------------------------------

def barn_to_m2(sigma_barn: float) -> float:
    """Convert cross-section from barn to m²."""
    return sigma_barn * 1e-28


def m2_to_barn(sigma_m2: float) -> float:
    """Convert cross-section from m² to barn."""
    return sigma_m2 * 1e28


def mbarn_to_m2(sigma_mb: float) -> float:
    """Convert cross-section from millibarn to m²."""
    return sigma_mb * 1e-31


def m2_to_mbarn(sigma_m2: float) -> float:
    """Convert cross-section from m² to millibarn."""
    return sigma_m2 * 1e31


# ---------------------------------------------------------------------------
# Mass conversions
# ---------------------------------------------------------------------------

def amu_to_kg(mass_u: float) -> float:
    """Convert mass from atomic mass units (u) to kg."""
    return mass_u * C.AMU


def kg_to_amu(mass_kg: float) -> float:
    """Convert mass from kg to atomic mass units (u)."""
    return mass_kg / C.AMU


def amu_to_MeV(mass_u: float) -> float:
    """Convert mass from atomic mass units to MeV/c²."""
    return mass_u * C.AMU_MEV


def MeV_to_amu(mass_MeV: float) -> float:
    """Convert mass from MeV/c² to atomic mass units."""
    return mass_MeV / C.AMU_MEV


# ---------------------------------------------------------------------------
# Temperature ↔ Energy
# ---------------------------------------------------------------------------

def keV_to_K(T_keV: float) -> float:
    """Convert temperature from keV to Kelvin."""
    return T_keV * 1e3 * C.ELECTRON_CHARGE / C.BOLTZMANN


def K_to_keV(T_K: float) -> float:
    """Convert temperature from Kelvin to keV."""
    return T_K * C.BOLTZMANN / (1e3 * C.ELECTRON_CHARGE)


# ---------------------------------------------------------------------------
# Time conversions
# ---------------------------------------------------------------------------

YEAR_SECONDS = 365.25 * 24 * 3600  # Julian year in seconds


def years_to_seconds(t_years: float) -> float:
    """Convert time from years to seconds."""
    return t_years * YEAR_SECONDS


def seconds_to_years(t_seconds: float) -> float:
    """Convert time from seconds to years."""
    return t_seconds / YEAR_SECONDS
