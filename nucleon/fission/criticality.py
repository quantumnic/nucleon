"""
Nuclear criticality calculations.

Includes:
    - Critical mass estimation for bare and reflected geometries
    - Four-factor formula (k_eff = η·ε·p·f)
    - Six-factor formula with leakage

References:
    Lamarsh & Baratta, "Introduction to Nuclear Engineering" (4th ed.)
    Glasstone & Sesonske, "Nuclear Reactor Engineering" (4th ed.)
    IAEA Safety Series / Criticality Safety Handbooks
"""

import math
import numpy as np


# ---------------------------------------------------------------------------
# Material properties
# ---------------------------------------------------------------------------

# Standard densities (kg/m³)
_DENSITIES = {
    'U-235':  18950.0,   # metallic uranium (enriched)
    'U-238':  19050.0,
    'U-nat':  19050.0,
    'Pu-239': 19816.0,   # alpha-phase plutonium
    'Pu-241': 19816.0,
    'U-233':  18950.0,
}

# Neutrons per fission (ν) — thermal neutrons
_NU = {
    'U-235':  2.432,
    'U-233':  2.492,
    'Pu-239': 2.871,
    'Pu-241': 2.927,
}

# Thermal fission cross-sections (barn)
_SIGMA_F_TH = {
    'U-235':  584.4,
    'U-233':  531.3,
    'Pu-239': 747.4,
    'Pu-241': 1012.0,
}

# Thermal capture cross-sections (barn)
_SIGMA_C_TH = {
    'U-235':  98.7,
    'U-233':  45.5,
    'Pu-239': 270.3,
    'Pu-241': 362.0,
}

# Eta (η = ν · σ_f / σ_a) — neutrons produced per absorption in fuel
_ETA = {}
for _iso in _NU:
    _sigma_a = _SIGMA_F_TH.get(_iso, 0) + _SIGMA_C_TH.get(_iso, 0)
    if _sigma_a > 0:
        _ETA[_iso] = _NU[_iso] * _SIGMA_F_TH[_iso] / _sigma_a

# Transport mean free path and migration length (cm) for bare metal
# From Serber, "The Los Alamos Primer" and Glasstone
_MIGRATION_LENGTH = {
    'U-235':  0.0356,    # m (~3.56 cm) — migration length M
    'Pu-239': 0.0318,    # m (~3.18 cm)
    'U-233':  0.0340,    # m
}

# Critical radii for bare metal spheres (m)
# From validated criticality benchmarks (ICSBEP)
_BARE_SPHERE_CRIT_RADIUS = {
    'U-235':  0.0870,    # ~8.7 cm → mass ~52 kg
    'Pu-239': 0.0501,    # ~5.01 cm → mass ~10.5 kg
    'U-233':  0.0560,    # ~5.6 cm → mass ~16 kg
}

# Reflector savings (reduction in critical radius, in m)
_REFLECTOR_SAVINGS = {
    'water':      0.020,   # ~2 cm
    'beryllium':  0.040,   # ~4 cm
    'graphite':   0.035,   # ~3.5 cm
    'natural_U':  0.030,   # ~3 cm (U-238 tamper)
}


def critical_mass(
    isotope: str = 'U-235',
    enrichment: float = 1.0,
    geometry: str = 'sphere',
    reflector: str | None = None,
    density: float | None = None,
) -> dict:
    """
    Estimate the critical mass of a fissile material.

    Parameters
    ----------
    isotope : str
        Fissile isotope: 'U-235', 'Pu-239', 'U-233'.
    enrichment : float
        Enrichment fraction (0-1). Only affects uranium isotopes.
        1.0 = weapons-grade, 0.035 = typical LWR enrichment.
    geometry : str
        'sphere' (default), 'cylinder', or 'slab'.
    reflector : str or None
        Reflector material: None (bare), 'water', 'beryllium', 'graphite'.
    density : float or None
        Material density in kg/m³. None = standard metallic density.

    Returns
    -------
    dict with keys:
        'critical_mass_kg'    Estimated critical mass in kg
        'critical_radius_m'   Critical radius (or half-thickness for slab) in m
        'k_effective'         k_eff at critical (≈ 1.0)
        'migration_length_m'  Migration length in m
    """
    if isotope not in _BARE_SPHERE_CRIT_RADIUS:
        raise ValueError(f"No criticality data for '{isotope}'. "
                         f"Available: {list(_BARE_SPHERE_CRIT_RADIUS.keys())}")

    rho = density if density is not None else _DENSITIES.get(isotope, 19000.0)
    rho_ref = _DENSITIES.get(isotope, 19000.0)

    # Start with bare sphere critical radius
    R_c = _BARE_SPHERE_CRIT_RADIUS[isotope]

    # Enrichment scaling (for uranium only)
    if isotope in ('U-235', 'U-233') and enrichment < 1.0:
        if enrichment < 0.01:
            raise ValueError("Enrichment below 1% — subcritical for any practical mass")
        # Critical mass scales roughly as 1/enrichment² for moderate enrichments
        # More accurate: M_c ∝ 1/(enrichment)² (Serber approximation)
        R_c = R_c / enrichment**(2.0/3.0)

    # Density scaling: R_c ∝ 1/ρ (critical mass ∝ 1/ρ²)
    R_c = R_c * (rho_ref / rho)

    # Reflector savings
    if reflector is not None:
        if reflector not in _REFLECTOR_SAVINGS:
            raise ValueError(f"Unknown reflector '{reflector}'. "
                             f"Available: {list(_REFLECTOR_SAVINGS.keys())}")
        delta_R = _REFLECTOR_SAVINGS[reflector]
        R_c = max(R_c - delta_R, R_c * 0.3)  # don't go below 30% of bare

    # Geometry corrections
    if geometry == 'sphere':
        volume = (4.0/3.0) * math.pi * R_c**3
        mass = rho * volume
    elif geometry == 'cylinder':
        # For an equilateral cylinder (H = 2R), buckling is ~1.49× sphere
        R_cyl = R_c * 1.14  # cylinder radius slightly larger
        H = 2 * R_cyl
        volume = math.pi * R_cyl**2 * H
        mass = rho * volume
    elif geometry == 'slab':
        # Infinite slab: critical half-thickness
        # Buckling ratio gives slab thickness ≈ π/2.405 × sphere radius
        t = R_c * math.pi / 2.405
        # Mass per unit area (kg/m²) — report as mass for 1 m² slab
        volume = t * 2 * 1.0  # 2t thickness, 1 m² area
        mass = rho * volume
        R_c = t  # report half-thickness
    else:
        raise ValueError(f"Unknown geometry '{geometry}'. Use 'sphere', 'cylinder', 'slab'.")

    M = _MIGRATION_LENGTH.get(isotope, 0.035)

    return {
        'critical_mass_kg': mass,
        'critical_radius_m': R_c,
        'k_effective': 1.0,
        'migration_length_m': M,
    }


def four_factor_formula(
    eta: float | None = None,
    epsilon: float = 1.0,
    p: float = 1.0,
    f: float = 1.0,
    fuel: str | None = None,
) -> dict:
    """
    Four-factor formula: k_inf = η · ε · p · f

    Parameters
    ----------
    eta : float or None
        Reproduction factor η = ν·σ_f/σ_a. If None, computed from fuel.
    epsilon : float
        Fast fission factor ε (typically 1.02-1.08 for thermal reactors).
    p : float
        Resonance escape probability (0-1, typically 0.75-0.90).
    f : float
        Thermal utilization factor (0-1, typically 0.70-0.95).
    fuel : str or None
        Fuel isotope for automatic η lookup.

    Returns
    -------
    dict with keys:
        'k_inf'     Infinite multiplication factor
        'eta'       Reproduction factor
        'epsilon'   Fast fission factor
        'p'         Resonance escape probability
        'f'         Thermal utilization factor
    """
    if eta is None:
        if fuel is None:
            raise ValueError("Provide either eta or fuel")
        if fuel not in _ETA:
            raise ValueError(f"No eta data for '{fuel}'")
        eta = _ETA[fuel]

    k_inf = eta * epsilon * p * f

    return {
        'k_inf': k_inf,
        'eta': eta,
        'epsilon': epsilon,
        'p': p,
        'f': f,
    }


def six_factor_formula(
    eta: float | None = None,
    epsilon: float = 1.0,
    p: float = 1.0,
    f: float = 1.0,
    P_FNL: float = 1.0,
    P_TNL: float = 1.0,
    fuel: str | None = None,
) -> dict:
    """
    Six-factor formula: k_eff = η · ε · p · f · P_FNL · P_TNL

    Additional factors account for neutron leakage:
        P_FNL  Fast non-leakage probability
        P_TNL  Thermal non-leakage probability
    """
    four = four_factor_formula(eta=eta, epsilon=epsilon, p=p, f=f, fuel=fuel)
    k_eff = four['k_inf'] * P_FNL * P_TNL

    return {
        **four,
        'k_eff': k_eff,
        'P_FNL': P_FNL,
        'P_TNL': P_TNL,
    }
