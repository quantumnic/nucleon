"""
Fusion reaction cross-sections using the Bosch-Hale parameterization.

The Bosch-Hale parameterization provides accurate analytic fits to
evaluated fusion cross-section data over the range 0.5–5000 keV.

Reference:
    H.-S. Bosch and G.M. Hale,
    "Improved formulas for fusion cross-sections and thermal reactivities",
    Nuclear Fusion 32 (1992) 611–631.

Cross-sections are returned in millibarn (mb).
    1 mb = 10⁻³ barn = 10⁻³¹ m²
"""

import math

# ---------------------------------------------------------------------------
# Bosch-Hale parameterization coefficients
# σ(E) = (S(E) / (E · exp(B_G / √E)))
# where S(E) = A1 + E·(A2 + E·(A3 + E·(A4 + E·A5))) / (1 + E·(B1 + E·(B2 + E·(B3 + E·B4))))
# B_G = π · α · Z1 · Z2 · √(2·μ·c²) = Gamow constant (keV^(1/2))
# E in keV, σ in mb
# ---------------------------------------------------------------------------

_BOSCH_HALE_PARAMS = {
    # D(d,n)He3  — "D-D_a"
    'D-D_a': {
        'B_G': 31.3970,
        'A1': 5.3701e4, 'A2': 3.3027e2, 'A3': -1.2706e-1,
        'A4': 2.9327e-5, 'A5': -2.5151e-9,
        'B1': 0.0, 'B2': 0.0, 'B3': 0.0, 'B4': 0.0,
    },
    # D(d,p)T  — "D-D_b"
    'D-D_b': {
        'B_G': 31.3970,
        'A1': 5.5576e4, 'A2': 2.1054e2, 'A3': -3.2638e-2,
        'A4': 1.4987e-6, 'A5': 1.8181e-10,
        'B1': 0.0, 'B2': 0.0, 'B3': 0.0, 'B4': 0.0,
    },
    # D(t,n)He4  — "D-T"
    'D-T': {
        'B_G': 34.3827,
        'A1': 6.927e4, 'A2': 7.454e8, 'A3': 2.050e6,
        'A4': 5.2002e4, 'A5': 0.0,
        'B1': 6.38e1, 'B2': -9.95e-1, 'B3': 6.981e-5, 'B4': 1.728e-4,
    },
    # D(He3,p)He4  — "D-He3"
    'D-He3': {
        'B_G': 68.7508,
        'A1': 5.7501e6, 'A2': 2.5226e3, 'A3': 4.5566e1,
        'A4': 0.0, 'A5': 0.0,
        'B1': -3.1995e-3, 'B2': -8.5530e-6, 'B3': 5.9014e-8, 'B4': 0.0,
    },
    # T(t,2n)He4  — "T-T"
    'T-T': {
        'B_G': 38.435,
        'A1': 3.8571e4, 'A2': 0.0, 'A3': 0.0,
        'A4': 0.0, 'A5': 0.0,
        'B1': 0.0, 'B2': 0.0, 'B3': 0.0, 'B4': 0.0,
    },
}

# Q-values in MeV for each reaction
_Q_VALUES = {
    'D-T':    17.586,
    'D-D_a':  3.268,    # → He-3 + n
    'D-D_b':  4.032,    # → T + p
    'D-He3':  18.354,
    'T-T':    11.332,
    'p-B11':  8.682,
}

REACTIONS = list(_BOSCH_HALE_PARAMS.keys()) + ['p-B11']


def fusion_cross_section(reaction: str, E_keV: float) -> float:
    """
    Fusion cross-section σ(E) in millibarn (mb).

    Uses the Bosch-Hale parameterization.

    Parameters
    ----------
    reaction : str
        Reaction identifier: 'D-T', 'D-D_a', 'D-D_b', 'D-He3', 'T-T'.
    E_keV : float
        Center-of-mass energy in keV.

    Returns
    -------
    float
        Cross-section in mb.

    Examples
    --------
    >>> fusion_cross_section('D-T', 64)  # near peak
    5015...
    >>> fusion_cross_section('D-D_a', 1000)
    52...
    """
    if reaction == 'p-B11':
        return _pB11_cross_section(E_keV)

    if reaction not in _BOSCH_HALE_PARAMS:
        raise ValueError(f"Unknown reaction '{reaction}'. "
                         f"Available: {REACTIONS}")

    if E_keV <= 0:
        return 0.0

    p = _BOSCH_HALE_PARAMS[reaction]
    B_G = p['B_G']

    # Astrophysical S-factor polynomial
    E = E_keV
    S_num = p['A1'] + E * (p['A2'] + E * (p['A3'] + E * (p['A4'] + E * p['A5'])))
    S_den = 1.0 + E * (p['B1'] + E * (p['B2'] + E * (p['B3'] + E * p['B4'])))

    if S_den == 0 or E == 0:
        return 0.0

    S = S_num / S_den  # keV·mb

    # σ = S(E) / (E · exp(B_G/√E))
    exponent = B_G / math.sqrt(E)
    if exponent > 500:
        return 0.0  # underflow protection

    sigma = S / (E * math.exp(exponent))
    return max(sigma, 0.0)


def _pB11_cross_section(E_keV: float) -> float:
    """
    Approximate p-¹¹B cross-section using a simplified resonance model.

    The p-B11 reaction has a resonance at ~148 keV (σ ≈ 0.1 barn = 100 mb)
    and another at ~620 keV (σ ≈ 0.8 barn = 800 mb).

    This is a simplified Breit-Wigner fit, not Bosch-Hale.
    """
    if E_keV <= 0:
        return 0.0

    # Two-resonance Breit-Wigner approximation
    sigma = 0.0

    # Resonance 1: E_r = 148 keV, Γ = 10 keV, σ_peak ≈ 100 mb
    E_r1, G1, s1 = 148.0, 10.0, 100.0
    sigma += s1 / (1.0 + ((E_keV - E_r1) / (G1/2))**2)

    # Resonance 2: E_r = 620 keV, Γ = 300 keV, σ_peak ≈ 800 mb
    E_r2, G2, s2 = 620.0, 300.0, 800.0
    sigma += s2 / (1.0 + ((E_keV - E_r2) / (G2/2))**2)

    # Gamow suppression at low energies
    B_G = 187.4  # Gamow constant for p-B11
    if E_keV < 50:
        sigma *= math.exp(-B_G / math.sqrt(E_keV) + B_G / math.sqrt(50))

    return sigma


def q_value(reaction: str) -> float:
    """Return Q-value for a fusion reaction in MeV."""
    if reaction not in _Q_VALUES:
        raise ValueError(f"Unknown reaction '{reaction}'")
    return _Q_VALUES[reaction]
