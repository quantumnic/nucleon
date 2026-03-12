"""
Maxwell-averaged fusion reactivity ⟨σv⟩.

Computes the Maxwellian-averaged reactivity either by direct numerical
integration over the cross-section, or using the Bosch-Hale analytic
parameterization for ⟨σv⟩.

Reference:
    H.-S. Bosch and G.M. Hale, Nuclear Fusion 32 (1992) 611–631.
"""

import math
import numpy as np


# ---------------------------------------------------------------------------
# Bosch-Hale ⟨σv⟩ parameterization coefficients
# ⟨σv⟩ = C1 · θ · √(ξ/(μ_c2·T³)) · exp(-3ξ)
# where θ = T / (1 - T·(C2+T·(C4+T·C6)) / (1+T·(C3+T·(C5+T·C7))))
#       ξ = (B_G²/(4θ))^(1/3)
# T in keV, ⟨σv⟩ in cm³/s
# ---------------------------------------------------------------------------

_REACTIVITY_PARAMS = {
    'D-T': {
        'B_G': 34.3827,
        'mu_c2': 1124656.0,  # reduced mass × c² in keV
        'C1': 1.17302e-9, 'C2': 1.51361e-2, 'C3': 7.51886e-2,
        'C4': 4.60643e-3, 'C5': 1.35000e-2, 'C6': -1.06750e-4,
        'C7': 1.36600e-5,
    },
    'D-D_a': {
        'B_G': 31.3970,
        'mu_c2': 937814.0,
        'C1': 5.43360e-12, 'C2': 5.85778e-3, 'C3': 7.68222e-3,
        'C4': 0.0, 'C5': -2.96400e-6, 'C6': 0.0, 'C7': 0.0,
    },
    'D-D_b': {
        'B_G': 31.3970,
        'mu_c2': 937814.0,
        'C1': 5.65718e-12, 'C2': 3.41267e-3, 'C3': 1.99167e-3,
        'C4': 0.0, 'C5': 1.05060e-5, 'C6': 0.0, 'C7': 0.0,
    },
    'D-He3': {
        'B_G': 68.7508,
        'mu_c2': 1124572.0,
        'C1': 5.51036e-10, 'C2': 6.41918e-3, 'C3': -2.02896e-3,
        'C4': -1.91080e-5, 'C5': 1.35776e-4, 'C6': 0.0, 'C7': 0.0,
    },
}


def reactivity(reaction: str, T_keV: float) -> float:
    """
    Maxwellian-averaged reactivity ⟨σv⟩ in m³/s.

    Uses the Bosch-Hale analytic parameterization.

    Parameters
    ----------
    reaction : str
        Reaction identifier: 'D-T', 'D-D_a', 'D-D_b', 'D-He3', 'D-D' (sum of a+b).
    T_keV : float
        Ion temperature in keV.

    Returns
    -------
    float
        Reactivity ⟨σv⟩ in m³/s.

    Notes
    -----
    For 'D-D', returns the sum of D-D_a and D-D_b channels.

    D-T peak: ~4.2e-22 m³/s at T ≈ 64 keV
    D-D total at 100 keV: ~3.3e-24 m³/s

    Examples
    --------
    >>> reactivity('D-T', 20)  # 20 keV, good for ITER
    2.8...e-22
    """
    if reaction == 'D-D':
        return reactivity('D-D_a', T_keV) + reactivity('D-D_b', T_keV)

    if reaction not in _REACTIVITY_PARAMS:
        raise ValueError(f"Unknown reaction '{reaction}'. "
                         f"Available: {list(_REACTIVITY_PARAMS.keys()) + ['D-D']}")

    if T_keV <= 0:
        return 0.0

    p = _REACTIVITY_PARAMS[reaction]
    T = T_keV

    # Modified temperature θ
    denom = 1.0 + T * (p['C3'] + T * (p['C5'] + T * p['C7']))
    numer = p['C2'] + T * (p['C4'] + T * p['C6'])
    if denom == 0:
        return 0.0
    theta = T / (1.0 - T * numer / denom)

    if theta <= 0:
        return 0.0

    # ξ parameter
    xi = (p['B_G']**2 / (4.0 * theta))**(1.0/3.0)

    # ⟨σv⟩ in cm³/s
    sv_cgs = p['C1'] * theta * math.sqrt(xi / (p['mu_c2'] * T**3)) * math.exp(-3.0 * xi)

    # Convert cm³/s → m³/s
    return sv_cgs * 1e-6


def reactivity_numerical(reaction: str, T_keV: float, n_points: int = 500) -> float:
    """
    ⟨σv⟩ by direct numerical integration over Maxwell-Boltzmann distribution.

    ⟨σv⟩ = (8/(π·μ))^(1/2) · (1/(kT))^(3/2) · ∫₀^∞ E·σ(E)·exp(-E/kT) dE

    This is slower but can be used for reactions without Bosch-Hale ⟨σv⟩ params.
    """
    from .cross_sections import fusion_cross_section

    if T_keV <= 0:
        return 0.0

    # Integration range: 0.1 to 10*T (most of the Gamow peak)
    E_max = max(10 * T_keV, 500.0)
    E_arr = np.linspace(0.1, E_max, n_points)
    dE = E_arr[1] - E_arr[0]

    # Cross-section array in mb
    sigma_arr = np.array([fusion_cross_section(reaction, E) for E in E_arr])

    # Convert mb to m² (1 mb = 1e-31 m²)
    sigma_m2 = sigma_arr * 1e-31

    # Convert keV to Joules for velocity calculation
    from ..constants import ELECTRON_CHARGE, AMU
    keV_to_J = 1e3 * ELECTRON_CHARGE

    # Reduced mass (approximate)
    _mu_u = {
        'D-T': 2*3/(2+3), 'D-D_a': 1.0, 'D-D_b': 1.0,
        'D-He3': 2*3/(2+3), 'T-T': 3*3/(3+3), 'p-B11': 1*11/(1+11),
    }
    mu = _mu_u.get(reaction, 1.0) * AMU  # kg

    # Integrand: E · σ(E) · exp(-E/kT)
    # where E is in keV, we need consistent units
    E_J = E_arr * keV_to_J
    kT_J = T_keV * keV_to_J

    integrand = E_J * sigma_m2 * np.exp(-E_J / kT_J)

    # ⟨σv⟩ = sqrt(8/(π·mu)) · (1/kT)^(3/2) · ∫ E σ(E) exp(-E/kT) dE
    prefactor = math.sqrt(8.0 / (math.pi * mu)) * kT_J**(-1.5)

    sv = prefactor * np.trapz(integrand, E_J)
    return sv
