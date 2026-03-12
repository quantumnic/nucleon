"""
Plasma confinement models for fusion reactors.

Magnetic confinement (Tokamak): ITER-98y2 (IPB98(y,2)) scaling law.
Inertial confinement: Simplified ICF model.

References:
    ITER Physics Basis, Nuclear Fusion 39 (1999) 2175
    IPB98(y,2): ITER Physics Expert Group on Confinement and Transport
    Atzeni & Meyer-ter-Vehn, "The Physics of Inertial Fusion" (Oxford, 2004)
"""

import math
from ..constants import ELECTRON_CHARGE, PI


def tokamak_energy_confinement(
    R: float,
    a: float,
    B: float,
    I_p: float,
    n: float,
    P_heat: float,
    kappa: float = 1.7,
    M: float = 2.5,
) -> dict:
    """
    Energy confinement time using ITER-98y2 (IPB98(y,2)) H-mode scaling.

    τ_E = 0.0562 · I_p^0.93 · B^0.15 · n_{19}^0.41 · P^{-0.69}
          · R^1.97 · ε^0.58 · κ^0.78 · M^0.19

    where ε = a/R (inverse aspect ratio), n_{19} in 10^19 m^-3.

    Parameters
    ----------
    R : float
        Major radius in meters.
    a : float
        Minor radius in meters.
    B : float
        Toroidal magnetic field on axis in Tesla.
    I_p : float
        Plasma current in MA.
    n : float
        Line-averaged density in 10²⁰ m⁻³.
    P_heat : float
        Total heating power in MW.
    kappa : float
        Plasma elongation (default 1.7, typical for H-mode).
    M : float
        Effective ion mass in AMU (2.5 for 50-50 D-T).

    Returns
    -------
    dict with:
        'tau_E'         Energy confinement time (s)
        'tau_E_ms'      Energy confinement time (ms)
        'aspect_ratio'  R/a
        'epsilon'       a/R (inverse aspect ratio)
        'plasma_volume' Approximate plasma volume (m³)

    Examples
    --------
    >>> # ITER-like: R=6.2, a=2.0, B=5.3, I=15, n=1.0, P=50
    >>> result = tokamak_energy_confinement(6.2, 2.0, 5.3, 15.0, 1.0, 50.0)
    >>> 2.0 < result['tau_E'] < 6.0
    True
    """
    if P_heat <= 0:
        raise ValueError("Heating power must be positive")

    epsilon = a / R  # inverse aspect ratio
    n_19 = n * 10.0   # convert from 10²⁰ to 10¹⁹ m⁻³

    tau_E = (0.0562
             * I_p**0.93
             * B**0.15
             * n_19**0.41
             * P_heat**(-0.69)
             * R**1.97
             * epsilon**0.58
             * kappa**0.78
             * M**0.19)

    # Plasma volume (torus with elliptical cross-section)
    V = 2 * PI**2 * R * a**2 * kappa

    return {
        'tau_E': tau_E,
        'tau_E_ms': tau_E * 1000,
        'aspect_ratio': R / a,
        'epsilon': epsilon,
        'plasma_volume': V,
    }


def iter_parameters() -> dict:
    """
    Return ITER design parameters for reference.

    Returns a dict with ITER's key design values.
    """
    return {
        'R_m': 6.2,           # Major radius (m)
        'a_m': 2.0,           # Minor radius (m)
        'B_T': 5.3,           # Toroidal field (T)
        'I_p_MA': 15.0,       # Plasma current (MA)
        'kappa': 1.7,         # Elongation
        'n_20': 1.0,          # Density (10²⁰ m⁻³)
        'T_keV': 25.0,        # Central temperature
        'P_heat_MW': 50.0,    # Auxiliary heating (MW)
        'P_fusion_MW': 500.0, # Target fusion power
        'Q_target': 10.0,     # Target Q factor
        'tau_E_s': 3.7,       # Expected confinement time (s)
    }


def icf_confinement(
    rho_R: float,
    T_keV: float,
) -> dict:
    """
    Inertial confinement fusion (ICF) parameters.

    In ICF, the fuel is compressed to extreme densities and burns
    during its inertial disassembly time.

    Parameters
    ----------
    rho_R : float
        Areal density ρR product in kg/m².
        NIF target: ρR ≈ 3 kg/m² (= 3 g/cm²)
    T_keV : float
        Ion temperature in keV.

    Returns
    -------
    dict with:
        'confinement_time'     Inertial confinement time τ (s)
        'burn_fraction'        Estimated fuel burn fraction
        'gain_estimate'        Approximate energy gain G

    Notes
    -----
    Confinement time: τ ≈ R / c_s where c_s is sound speed.
    Burn fraction: φ ≈ ρR / (ρR + H_B) where H_B ≈ 7 kg/m² for D-T at 20 keV.
    """
    from ..constants import AMU

    # Sound speed in D-T plasma
    # c_s = √(2kT/m_i), m_i ≈ 2.5 AMU for D-T
    kT_J = T_keV * 1e3 * ELECTRON_CHARGE
    m_i = 2.5 * AMU
    c_s = math.sqrt(2 * kT_J / m_i)

    # For a compressed sphere: ρR = ρ · R
    # τ ≈ R / c_s = ρR / (ρ · c_s)
    # At typical ICF densities ρ ~ 300-1000 g/cm³ = 3e5-1e6 kg/m³
    rho_typical = 3e5  # kg/m³ (300 g/cm³)
    R = rho_R / rho_typical
    tau = R / c_s

    # Burn fraction (Atzeni & Meyer-ter-Vehn)
    # φ = ρR / (ρR + H_B), H_B ≈ 60-90 kg/m² depends on T
    # At T ≈ 20 keV, H_B ≈ 70 kg/m² (7 g/cm²)
    H_B = 70.0  # kg/m²
    burn_fraction = rho_R / (rho_R + H_B)

    # Energy gain estimate
    # G ≈ φ · E_fusion_per_mass / E_driver_per_mass
    # Very rough: for NIF-scale, G ≈ burn_fraction * some factor
    E_fus_per_kg = 3.39e14  # J/kg for D-T (17.6 MeV per reaction, 2.5 AMU)
    G_estimate = burn_fraction * 100  # order of magnitude

    return {
        'confinement_time': tau,
        'burn_fraction': burn_fraction,
        'gain_estimate': G_estimate,
        'sound_speed': c_s,
        'compressed_radius': R,
    }
