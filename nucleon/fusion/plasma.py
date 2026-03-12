"""
Plasma physics fundamentals for fusion applications.

Includes plasma beta, Debye length, plasma frequency,
Larmor radius, and pressure equilibrium.

References:
    F.F. Chen, "Introduction to Plasma Physics and Controlled Fusion" (3rd ed.)
    J. Wesson, "Tokamaks" (4th ed.)
"""

import math
from ..constants import (
    BOLTZMANN, ELECTRON_CHARGE, ELECTRON_MASS,
    EPSILON_0, PI, AMU, PROTON_MASS,
)


def plasma_beta(n: float, T_keV: float, B: float) -> float:
    """
    Plasma beta: ratio of plasma pressure to magnetic pressure.

    β = 2μ₀ · n · kT / B²

    Parameters
    ----------
    n : float
        Total plasma density in m⁻³ (electrons + ions).
    T_keV : float
        Temperature in keV (assumed equal for ions and electrons).
    B : float
        Magnetic field strength in Tesla.

    Returns
    -------
    float
        Dimensionless beta.

    Notes
    -----
    Tokamaks typically operate at β ≈ 1-5%.
    """
    mu_0 = 4 * PI * 1e-7  # H/m
    kT = T_keV * 1e3 * ELECTRON_CHARGE  # Joules
    p_plasma = n * kT  # Pa (using total density)
    p_magnetic = B**2 / (2 * mu_0)  # Pa
    return p_plasma / p_magnetic


def debye_length(n_e: float, T_e_keV: float) -> float:
    """
    Debye length λ_D in meters.

    λ_D = √(ε₀ · kT_e / (n_e · e²))

    Parameters
    ----------
    n_e : float
        Electron density in m⁻³.
    T_e_keV : float
        Electron temperature in keV.
    """
    kT = T_e_keV * 1e3 * ELECTRON_CHARGE  # J
    return math.sqrt(EPSILON_0 * kT / (n_e * ELECTRON_CHARGE**2))


def plasma_frequency(n_e: float) -> float:
    """
    Electron plasma frequency ω_pe in rad/s.

    ω_pe = √(n_e · e² / (ε₀ · m_e))
    """
    m_e = ELECTRON_MASS * AMU  # kg
    return math.sqrt(n_e * ELECTRON_CHARGE**2 / (EPSILON_0 * m_e))


def ion_plasma_frequency(n_i: float, A: float = 2.0) -> float:
    """
    Ion plasma frequency ω_pi in rad/s.

    Parameters
    ----------
    n_i : float
        Ion density in m⁻³.
    A : float
        Ion mass number (default 2 for deuterium).
    """
    m_i = A * AMU  # kg
    return math.sqrt(n_i * ELECTRON_CHARGE**2 / (EPSILON_0 * m_i))


def larmor_radius(T_keV: float, B: float, A: float = 2.0, Z: int = 1) -> float:
    """
    Ion Larmor radius (gyro-radius) in meters.

    r_L = √(2·m·kT) / (|Z|·e·B)

    Parameters
    ----------
    T_keV : float
        Ion temperature in keV.
    B : float
        Magnetic field in Tesla.
    A : float
        Ion mass number.
    Z : int
        Ion charge number.
    """
    m_i = A * AMU  # kg
    kT = T_keV * 1e3 * ELECTRON_CHARGE  # J
    v_th = math.sqrt(2 * kT / m_i)  # thermal velocity
    omega_c = abs(Z) * ELECTRON_CHARGE * B / m_i  # cyclotron frequency
    return v_th / omega_c


def collision_frequency_ei(n_e: float, T_e_keV: float, Z_eff: float = 1.0) -> float:
    """
    Electron-ion Coulomb collision frequency ν_ei in s⁻¹.

    Uses the Spitzer formula (simplified).

    ν_ei ≈ n_e · Z_eff · e⁴ · ln(Λ) / (12π^(3/2) · ε₀² · m_e^(1/2) · (kT_e)^(3/2))
    """
    kT = T_e_keV * 1e3 * ELECTRON_CHARGE  # J
    m_e = ELECTRON_MASS * AMU  # kg

    # Coulomb logarithm (approximate)
    ln_Lambda = 17.0  # typical for fusion plasmas

    nu = (n_e * Z_eff * ELECTRON_CHARGE**4 * ln_Lambda /
          (12 * PI**(1.5) * EPSILON_0**2 * math.sqrt(m_e) * kT**1.5))
    return nu


def thermal_velocity(T_keV: float, A: float = 2.0) -> float:
    """
    Ion thermal velocity v_th = √(2kT/m) in m/s.

    Parameters
    ----------
    T_keV : float
        Temperature in keV.
    A : float
        Particle mass number.
    """
    m = A * AMU
    kT = T_keV * 1e3 * ELECTRON_CHARGE
    return math.sqrt(2 * kT / m)


def magnetic_pressure(B: float) -> float:
    """Magnetic pressure B²/(2μ₀) in Pascals."""
    mu_0 = 4 * PI * 1e-7
    return B**2 / (2 * mu_0)


def plasma_parameter(n_e: float, T_e_keV: float) -> float:
    """
    Plasma parameter Λ = n_e · λ_D³.

    For a plasma to be well-described by collective behavior, Λ >> 1.
    Fusion plasmas: Λ ~ 10⁸ - 10¹⁰.
    """
    lam_D = debye_length(n_e, T_e_keV)
    return n_e * lam_D**3
