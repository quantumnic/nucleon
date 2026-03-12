"""
Lawson criterion and fusion triple product.

The Lawson criterion defines the minimum conditions for a fusion plasma
to produce net energy gain. The triple product n·T·τ_E is the standard
figure of merit.

References:
    J.D. Lawson, Proc. Phys. Soc. B 70, 6 (1957)
    J. Wesson, "Tokamaks" (4th ed., Oxford University Press, 2011)
    ITER Physics Basis, Nuclear Fusion 39 (1999)
"""

import math
from .reactivity import reactivity as _reactivity
from .cross_sections import _Q_VALUES
from ..constants import ELECTRON_CHARGE


def triple_product(n: float, T_keV: float, tau_E: float) -> float:
    """
    Compute the fusion triple product n·T·τ_E.

    Parameters
    ----------
    n : float
        Plasma density in m⁻³.
    T_keV : float
        Ion temperature in keV.
    tau_E : float
        Energy confinement time in seconds.

    Returns
    -------
    float
        Triple product in keV·s·m⁻³.
    """
    return n * T_keV * tau_E


def ignition_condition(reaction: str = 'D-T') -> dict:
    """
    Compute the minimum triple product for ignition (self-sustaining burn).

    Ignition: alpha-particle heating balances all losses.

    For D-T:
        P_alpha = n²/4 · ⟨σv⟩ · E_alpha
        P_loss  = 3nkT / τ_E

    At ignition: P_alpha ≥ P_loss  →  n·τ_E ≥ 12kT / (⟨σv⟩·E_alpha)

    Parameters
    ----------
    reaction : str
        Fusion reaction.

    Returns
    -------
    dict with:
        'min_triple_product'     keV·s·m⁻³
        'optimal_temperature_keV'  temperature that minimizes required n·τ_E
        'Q_factor'               Q at ignition (∞ for true ignition)
    """
    if reaction not in _Q_VALUES:
        raise ValueError(f"Unknown reaction '{reaction}'")

    Q_fus = _Q_VALUES[reaction]  # MeV

    # Alpha energy fraction (for D-T: alpha carries 3.5 MeV out of 17.6)
    alpha_fractions = {
        'D-T': 3.52 / 17.586,
        'D-D_a': 0.82 / 3.268,
        'D-D_b': 1.01 / 4.032,
        'D-He3': 3.67 / 18.354,
    }
    f_alpha = alpha_fractions.get(reaction, 0.2)
    E_alpha_MeV = Q_fus * f_alpha
    E_alpha_keV = E_alpha_MeV * 1000  # keV

    # Scan temperatures to find minimum n·τ_E and hence minimum n·T·τ_E
    best_nT_tau = float('inf')
    best_T = 10.0
    best_n_tau = float('inf')

    for T_keV in [float(t) for t in range(1, 200)]:
        sv = _reactivity(reaction, T_keV)  # m³/s
        if sv <= 0:
            continue

        # n·τ_E ≥ 12·kT / (⟨σv⟩·E_alpha)
        # Using keV directly: 12·T_keV / (⟨σv⟩·E_alpha_keV) [units: s·m⁻³]
        # For 50-50 D-T mix: reaction rate = n_D·n_T·⟨σv⟩ = (n/2)²·⟨σv⟩
        n_tau = 12.0 * T_keV / (sv * E_alpha_keV)  # s/m³ ... but needs factor

        # More precisely: P_alpha = (n/2)²·⟨σv⟩·E_alpha, P_loss = 3·n·T / τ_E
        # n²/4 · ⟨σv⟩ · E_alpha = 3·n·T/τ_E
        # → n·τ_E = 12·T / (⟨σv⟩·E_alpha)
        nT_tau = n_tau * T_keV  # keV·s·m⁻³... wait this is n·τ·T

        # Actually: n·T·τ = (n·τ)·T = [12T/(⟨σv⟩·E_α)] · T
        nT_tau = 12.0 * T_keV**2 / (sv * E_alpha_keV)

        if nT_tau < best_nT_tau:
            best_nT_tau = nT_tau
            best_T = T_keV
            best_n_tau = n_tau

    return {
        'min_triple_product': best_nT_tau,
        'optimal_temperature_keV': best_T,
        'Q_factor': float('inf'),  # ignition = self-sustaining
    }


def lawson_criterion(
    n: float,
    T_keV: float,
    tau_E: float,
    reaction: str = 'D-T',
    Q_target: float = 1.0,
) -> dict:
    """
    Evaluate the Lawson criterion for given plasma parameters.

    Parameters
    ----------
    n : float
        Plasma density in m⁻³.
    T_keV : float
        Ion temperature in keV.
    tau_E : float
        Energy confinement time in seconds.
    reaction : str
        Fusion reaction.
    Q_target : float
        Target Q-factor. Q=1 is breakeven, Q→∞ is ignition.

    Returns
    -------
    dict with:
        'triple_product'    actual n·T·τ_E (keV·s·m⁻³)
        'Q_achieved'        estimated Q factor
        'meets_criterion'   bool
        'P_fusion_density'  fusion power density (W/m³)
        'P_loss_density'    loss power density (W/m³)
    """
    Q_fus = _Q_VALUES.get(reaction, 17.586)
    E_fus_J = Q_fus * 1e6 * ELECTRON_CHARGE  # Joules

    sv = _reactivity(reaction, T_keV)  # m³/s

    # Fusion power density for 50-50 mix
    P_fus = (n / 2)**2 * sv * E_fus_J  # W/m³

    # Loss power: P_loss = 3 n k T / τ_E
    kT_J = T_keV * 1e3 * ELECTRON_CHARGE
    P_loss = 3.0 * n * kT_J / tau_E  # W/m³

    # Q = P_fusion / P_external = P_fusion / (P_loss - P_alpha)
    # Alpha fraction for D-T
    alpha_fractions = {
        'D-T': 3.52 / 17.586,
        'D-D_a': 0.82 / 3.268,
        'D-D_b': 1.01 / 4.032,
        'D-He3': 3.67 / 18.354,
    }
    f_alpha = alpha_fractions.get(reaction, 0.2)
    P_alpha = P_fus * f_alpha

    P_ext = P_loss - P_alpha
    if P_ext > 0:
        Q = P_fus / P_ext
    elif P_alpha >= P_loss:
        Q = float('inf')  # ignition
    else:
        Q = 0.0

    tp = triple_product(n, T_keV, tau_E)

    return {
        'triple_product': tp,
        'Q_achieved': Q,
        'meets_criterion': Q >= Q_target,
        'P_fusion_density': P_fus,
        'P_loss_density': P_loss,
    }
