"""
Point-kinetics equations with delayed neutron groups.

Solves the coupled ODEs for neutron population and delayed precursor
concentrations using a 4th-order Runge-Kutta integrator.

    dn/dt  = (ρ - β) / Λ · n  +  Σᵢ λᵢ Cᵢ  +  S
    dCᵢ/dt = βᵢ / Λ · n  -  λᵢ Cᵢ

References:
    Keepin, "Physics of Nuclear Kinetics" (1965)
    Hetrick, "Dynamics of Nuclear Reactors" (1993)
    IAEA-TECDOC-1496, "Delayed Neutron Data" (2006)
"""

import numpy as np
from dataclasses import dataclass


# ---------------------------------------------------------------------------
# Delayed neutron group data (6-group parameters)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DelayedNeutronData:
    """Delayed neutron parameters for a fissile isotope."""
    beta_i: tuple[float, ...]    # group fractions βᵢ
    lambda_i: tuple[float, ...]  # decay constants λᵢ (s⁻¹)
    beta_eff: float              # total delayed fraction β_eff
    Lambda: float                # prompt neutron generation time Λ (s)


# U-235 thermal — Keepin (1965) 6-group data
U235_DELAYED = DelayedNeutronData(
    beta_i=(0.000215, 0.001424, 0.001274, 0.002568, 0.000748, 0.000273),
    lambda_i=(0.0124, 0.0305, 0.111, 0.301, 1.14, 3.01),
    beta_eff=0.0065,
    Lambda=1.08e-4,  # seconds (typical thermal reactor)
)

# Pu-239 thermal — Keepin (1965)
PU239_DELAYED = DelayedNeutronData(
    beta_i=(0.000072, 0.000626, 0.000444, 0.000685, 0.000181, 0.000092),
    lambda_i=(0.0129, 0.0311, 0.134, 0.331, 1.26, 3.21),
    beta_eff=0.0021,
    Lambda=4.0e-5,
)

# U-233 thermal
U233_DELAYED = DelayedNeutronData(
    beta_i=(0.000225, 0.000790, 0.000670, 0.000730, 0.000135, 0.000090),
    lambda_i=(0.0126, 0.0337, 0.139, 0.325, 1.13, 2.50),
    beta_eff=0.0026,
    Lambda=7.0e-5,
)

_FUEL_DATA = {
    'U-235':  U235_DELAYED,
    'Pu-239': PU239_DELAYED,
    'U-233':  U233_DELAYED,
}


def get_delayed_data(fuel: str = 'U-235') -> DelayedNeutronData:
    """Get delayed neutron parameters for a fuel isotope."""
    if fuel not in _FUEL_DATA:
        raise ValueError(f"No delayed neutron data for '{fuel}'. "
                         f"Available: {list(_FUEL_DATA.keys())}")
    return _FUEL_DATA[fuel]


def _rho_at_time(t: float, rho_history: list[tuple[float, float]]) -> float:
    """Interpolate reactivity ρ from a (t, ρ) history using piecewise linear."""
    if len(rho_history) == 0:
        return 0.0
    if len(rho_history) == 1:
        return rho_history[0][1]

    # Before first point
    if t <= rho_history[0][0]:
        return rho_history[0][1]
    # After last point
    if t >= rho_history[-1][0]:
        return rho_history[-1][1]

    # Interpolate
    for i in range(len(rho_history) - 1):
        t0, r0 = rho_history[i]
        t1, r1 = rho_history[i + 1]
        if t0 <= t <= t1:
            frac = (t - t0) / (t1 - t0) if t1 != t0 else 0.0
            return r0 + frac * (r1 - r0)

    return rho_history[-1][1]


def simulate_kinetics(
    rho_history: list[tuple[float, float]],
    t_end: float,
    dt: float = 0.001,
    n0: float = 1.0,
    fuel: str = 'U-235',
    source: float = 0.0,
) -> dict:
    """
    Simulate reactor neutron flux using point kinetics with 6 delayed groups.

    Uses 4th-order Runge-Kutta integration.

    Parameters
    ----------
    rho_history : list of (t, ρ)
        Reactivity insertion profile. ρ in absolute units (not dollars).
        E.g. [(0.0, 0.0), (0.1, 0.003)] means ramp from 0 to 0.003 over 0.1s.
    t_end : float
        Simulation end time (seconds).
    dt : float
        Time step (seconds). Default 0.001.
    n0 : float
        Initial neutron population (normalized). Default 1.0.
    fuel : str
        Fuel isotope for delayed neutron parameters.
    source : float
        External neutron source rate S (s⁻¹). Default 0.

    Returns
    -------
    dict with keys:
        'time'          np.ndarray of time points
        'neutron_pop'   np.ndarray of neutron population n(t)
        'precursors'    np.ndarray of shape (N_groups, N_time) with Cᵢ(t)
        'reactivity'    np.ndarray of ρ(t)
        'period'        np.ndarray of reactor period T(t) = n/(dn/dt)
        'fuel'          str
        'beta_eff'      float
        'Lambda'        float
    """
    data = get_delayed_data(fuel)
    n_groups = len(data.beta_i)
    beta = np.array(data.beta_i)
    lam = np.array(data.lambda_i)
    beta_eff = data.beta_eff
    Lambda = data.Lambda

    n_steps = int(t_end / dt) + 1
    t_arr = np.linspace(0, t_end, n_steps)

    n_arr = np.zeros(n_steps)
    C_arr = np.zeros((n_groups, n_steps))
    rho_arr = np.zeros(n_steps)

    # Initial conditions: equilibrium precursors
    n_arr[0] = n0
    for i in range(n_groups):
        C_arr[i, 0] = beta[i] * n0 / (Lambda * lam[i])

    def derivatives(t, n, C):
        rho = _rho_at_time(t, rho_history)
        dn = (rho - beta_eff) / Lambda * n + np.sum(lam * C) + source
        dC = beta / Lambda * n - lam * C
        return dn, dC

    # RK4 integration
    for k in range(n_steps - 1):
        t = t_arr[k]
        n_val = n_arr[k]
        C_val = C_arr[:, k]
        h = dt

        k1_n, k1_C = derivatives(t, n_val, C_val)
        k2_n, k2_C = derivatives(t + h/2, n_val + h/2*k1_n, C_val + h/2*k1_C)
        k3_n, k3_C = derivatives(t + h/2, n_val + h/2*k2_n, C_val + h/2*k2_C)
        k4_n, k4_C = derivatives(t + h, n_val + h*k3_n, C_val + h*k3_C)

        n_arr[k+1] = n_val + h/6 * (k1_n + 2*k2_n + 2*k3_n + k4_n)
        C_arr[:, k+1] = C_val + h/6 * (k1_C + 2*k2_C + 2*k3_C + k4_C)
        rho_arr[k] = _rho_at_time(t, rho_history)

        # Prevent negative populations
        n_arr[k+1] = max(n_arr[k+1], 0.0)
        C_arr[:, k+1] = np.maximum(C_arr[:, k+1], 0.0)

    rho_arr[-1] = _rho_at_time(t_arr[-1], rho_history)

    # Compute reactor period
    dn_dt = np.gradient(n_arr, t_arr)
    with np.errstate(divide='ignore', invalid='ignore'):
        period = np.where(np.abs(dn_dt) > 1e-30, n_arr / dn_dt, np.inf)

    return {
        'time': t_arr,
        'neutron_pop': n_arr,
        'precursors': C_arr,
        'reactivity': rho_arr,
        'period': period,
        'fuel': fuel,
        'beta_eff': beta_eff,
        'Lambda': Lambda,
    }


def inhour_equation(rho: float, fuel: str = 'U-235') -> float:
    """
    Solve the inhour equation for the stable reactor period T.

    ρ = Λ/T + Σᵢ βᵢ / (1 + λᵢ T)

    Uses Newton's method.

    Parameters
    ----------
    rho : float
        Reactivity in absolute units (Δk/k).
    fuel : str
        Fuel isotope.

    Returns
    -------
    float
        Stable reactor period in seconds.
    """
    data = get_delayed_data(fuel)
    beta = np.array(data.beta_i)
    lam = np.array(data.lambda_i)
    Lambda = data.Lambda

    if abs(rho) < 1e-12:
        return float('inf')

    # Initial guess
    T = Lambda / (rho - data.beta_eff) if rho > data.beta_eff else 80.0

    for _ in range(100):
        f = Lambda / T + sum(beta[i] / (1 + lam[i] * T) for i in range(len(beta))) - rho
        df = -Lambda / T**2 - sum(beta[i] * lam[i] / (1 + lam[i] * T)**2 for i in range(len(beta)))
        if abs(df) < 1e-30:
            break
        T_new = T - f / df
        if abs(T_new - T) < 1e-10:
            break
        T = T_new

    return T


def reactivity_dollars(rho: float, fuel: str = 'U-235') -> float:
    """Convert reactivity from Δk/k to dollars (ρ/β_eff)."""
    data = get_delayed_data(fuel)
    return rho / data.beta_eff


def dollars_to_reactivity(dollars: float, fuel: str = 'U-235') -> float:
    """Convert reactivity from dollars to Δk/k."""
    data = get_delayed_data(fuel)
    return dollars * data.beta_eff
