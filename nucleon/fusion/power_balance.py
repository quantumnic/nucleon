"""
Plasma energy balance for fusion reactors.

Computes fusion power, alpha heating, bremsstrahlung losses,
conduction losses, and determines ignition conditions.

References:
    Wesson, "Tokamaks" (4th ed., Oxford, 2011)
    Freidberg, "Plasma Physics and Fusion Energy" (Cambridge, 2007)
    NRL Plasma Formulary (2019)
"""

import math
from ..constants import ELECTRON_CHARGE, PI
from .reactivity import reactivity as _reactivity
from .cross_sections import _Q_VALUES


def fusion_power_density(
    reaction: str,
    n1: float,
    n2: float,
    T_keV: float,
) -> float:
    """
    Volumetric fusion power density in W/m³.

    P_fus = n₁ · n₂ · ⟨σv⟩ · Q_fus

    Parameters
    ----------
    reaction : str
        Fusion reaction.
    n1, n2 : float
        Reactant densities in m⁻³.
    T_keV : float
        Ion temperature in keV.

    Returns
    -------
    float
        Power density in W/m³.
    """
    Q_fus = _Q_VALUES.get(reaction, 17.586)
    E_fus_J = Q_fus * 1e6 * ELECTRON_CHARGE

    sv = _reactivity(reaction, T_keV)

    return n1 * n2 * sv * E_fus_J


def bremsstrahlung_power(
    n_e: float,
    n_i: float,
    T_keV: float,
    Z_eff: float = 1.0,
) -> float:
    """
    Bremsstrahlung radiation power density in W/m³.

    P_brem = C_B · n_e · n_i · Z_eff · √T_keV

    where C_B = 5.35 × 10⁻³⁷ W·m³·keV⁻¹/²
    (NRL Plasma Formulary)

    Parameters
    ----------
    n_e : float
        Electron density in m⁻³.
    n_i : float
        Ion density in m⁻³.
    T_keV : float
        Electron temperature in keV.
    Z_eff : float
        Effective charge number.
    """
    C_B = 5.35e-37  # W·m³·keV^(-1/2)
    return C_B * n_e * n_i * Z_eff * math.sqrt(T_keV)


def cyclotron_radiation_power(
    n_e: float,
    T_keV: float,
    B: float,
    wall_reflectivity: float = 0.9,
) -> float:
    """
    Electron cyclotron radiation power density in W/m³.

    Simplified estimate; in tokamaks, wall reflection absorbs most (>90%).

    P_cyc ≈ 6.21e-17 · n_e · B² · T_keV · (1 - R_wall)

    Parameters
    ----------
    n_e : float
        Electron density in m⁻³.
    B : float
        Magnetic field in Tesla.
    T_keV : float
        Electron temperature in keV.
    wall_reflectivity : float
        Fraction of cyclotron radiation reflected back (0-1).
    """
    C_cyc = 6.21e-17
    return C_cyc * n_e * B**2 * T_keV * (1.0 - wall_reflectivity)


def plasma_power_balance(
    n: float,
    T_keV: float,
    tau_E: float,
    reaction: str = 'D-T',
    Z_eff: float = 1.0,
) -> dict:
    """
    Complete plasma power balance for a fusion reactor.

    Assumes 50-50 fuel mix for two-component reactions.

    Parameters
    ----------
    n : float
        Total ion density in m⁻³ (each species = n/2).
    T_keV : float
        Plasma temperature in keV (T_i = T_e assumed).
    tau_E : float
        Energy confinement time in seconds.
    reaction : str
        Fusion reaction.
    Z_eff : float
        Effective charge number.

    Returns
    -------
    dict with:
        P_fusion_density    Total fusion power density (W/m³)
        P_alpha_density     Alpha heating power density (W/m³)
        P_bremsstrahlung    Bremsstrahlung loss (W/m³)
        P_conduction        Conduction/transport loss (W/m³)
        Q_factor            Fusion Q
        ignited             True if self-sustaining
    """
    # Densities for 50-50 mix
    n1 = n / 2.0
    n2 = n / 2.0
    n_e = n  # quasi-neutrality for Z=1 ions

    # Fusion power
    P_fus = fusion_power_density(reaction, n1, n2, T_keV)

    # Alpha heating (fraction of fusion energy carried by alphas)
    alpha_fractions = {
        'D-T': 3.52 / 17.586,
        'D-D_a': 0.82 / 3.268,
        'D-D_b': 1.01 / 4.032,
        'D-He3': 3.67 / 18.354,
    }
    f_alpha = alpha_fractions.get(reaction, 0.2)
    P_alpha = P_fus * f_alpha

    # Bremsstrahlung
    P_brem = bremsstrahlung_power(n_e, n, T_keV, Z_eff)

    # Conduction / transport losses
    kT_J = T_keV * 1e3 * ELECTRON_CHARGE
    P_cond = 3.0 * n * kT_J / tau_E

    # Total heating vs losses
    P_heat = P_alpha
    P_loss = P_brem + P_cond

    # Q factor: P_fus / P_external
    P_ext = P_loss - P_alpha
    if P_ext > 0:
        Q = P_fus / P_ext
    else:
        Q = float('inf')

    ignited = P_alpha >= P_loss

    return {
        'P_fusion_density': P_fus,
        'P_alpha_density': P_alpha,
        'P_bremsstrahlung': P_brem,
        'P_conduction': P_cond,
        'Q_factor': Q,
        'ignited': ignited,
    }
