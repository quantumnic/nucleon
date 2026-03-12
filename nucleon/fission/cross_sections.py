"""
Neutron cross-section data for fissile and fertile isotopes.

Data points from ENDF/B-VIII.0 evaluated nuclear data library,
as published via IAEA Nuclear Data Services and BNL/NNDC.

Interpolation: log-log between tabulated points (standard for
smooth cross-section regions outside resonances).

References:
    ENDF/B-VIII.0: Brown et al., Nuclear Data Sheets 148, 1 (2018)
    JANIS: https://www.oecd-nea.org/janis/
"""

import math
import numpy as np
from typing import Literal


# ---------------------------------------------------------------------------
# Cross-section data tables: {isotope: [(E_eV, sigma_barn), ...]}
# Sorted by energy. Values from ENDF/B-VIII.0 point-wise data.
# ---------------------------------------------------------------------------

_FISSION_XS: dict[str, list[tuple[float, float]]] = {
    'U-235': [
        (0.0253,  584.4),    # thermal
        (0.05,    413.0),
        (0.1,     292.0),
        (0.5,     131.0),
        (1.0,     92.7),
        (5.0,     41.5),
        (10.0,    29.3),
        (100.0,   9.1),
        (1e3,     4.5),
        (1e4,     2.1),
        (5e4,     1.7),
        (1e5,     1.5),
        (5e5,     1.3),
        (1e6,     1.22),
        (2e6,     1.28),
        (5e6,     1.05),
        (1e7,     0.95),
        (1.4e7,   2.10),    # 14 MeV (includes n,2nf)
        (2e7,     0.60),
    ],
    'U-238': [
        (0.0253,  1.68e-5),  # thermal (essentially zero)
        (0.1,     9.4e-6),
        (1.0,     3.0e-6),
        (1e3,     1.0e-6),
        (1e4,     1.0e-6),
        (1e5,     0.005),
        (5e5,     0.01),
        (8e5,     0.015),
        (1e6,     0.55),     # fission threshold ~1 MeV
        (1.5e6,   0.53),
        (2e6,     0.55),
        (3e6,     0.55),
        (5e6,     0.57),
        (1e7,     1.0),
        (1.4e7,   1.15),
        (2e7,     0.80),
    ],
    'Pu-239': [
        (0.0253,  747.4),    # thermal
        (0.05,    529.0),
        (0.1,     374.0),
        (0.5,     167.0),
        (1.0,     118.0),
        (5.0,     53.0),
        (10.0,    37.0),
        (100.0,   12.0),
        (1e3,     5.0),
        (1e4,     2.5),
        (1e5,     2.0),
        (5e5,     1.8),
        (1e6,     1.85),
        (2e6,     1.98),
        (5e6,     1.60),
        (1e7,     2.30),
        (1.4e7,   2.50),
        (2e7,     1.50),
    ],
    'Th-232': [
        (0.0253,  3.0e-6),
        (1.0,     1.0e-6),
        (1e4,     1.0e-6),
        (1e5,     0.003),
        (5e5,     0.01),
        (1e6,     0.08),     # threshold ~1 MeV
        (1.5e6,   0.12),
        (2e6,     0.13),
        (5e6,     0.20),
        (1e7,     0.35),
        (1.4e7,   0.38),
        (2e7,     0.25),
    ],
}

_CAPTURE_XS: dict[str, list[tuple[float, float]]] = {
    'U-235': [
        (0.0253,  98.7),
        (0.1,     52.0),
        (1.0,     16.5),
        (10.0,    5.2),
        (100.0,   1.6),
        (1e3,     1.2),
        (1e4,     0.6),
        (1e5,     0.15),
        (1e6,     0.07),
        (1e7,     0.01),
    ],
    'U-238': [
        (0.0253,  2.68),
        (0.1,     1.42),
        (1.0,     0.45),
        (10.0,    0.14),
        (100.0,   0.05),
        (1e3,     0.8),     # resonance integral contribution
        (1e4,     0.2),
        (1e5,     0.05),
        (1e6,     0.03),
        (1e7,     0.005),
    ],
    'Pu-239': [
        (0.0253,  270.3),
        (0.1,     143.0),
        (1.0,     45.0),
        (10.0,    14.0),
        (100.0,   4.5),
        (1e3,     2.5),
        (1e4,     0.8),
        (1e5,     0.3),
        (1e6,     0.05),
        (1e7,     0.01),
    ],
    'Th-232': [
        (0.0253,  7.34),
        (0.1,     3.9),
        (1.0,     1.23),
        (10.0,    0.39),
        (100.0,   0.12),
        (1e3,     0.5),
        (1e4,     0.1),
        (1e5,     0.02),
        (1e6,     0.003),
        (1e7,     0.001),
    ],
}


def _log_log_interp(data: list[tuple[float, float]], energy_eV: float) -> float:
    """Log-log interpolation between tabulated data points."""
    if energy_eV <= 0:
        raise ValueError("Energy must be positive")

    energies = [d[0] for d in data]
    sigmas = [d[1] for d in data]

    # Clamp to data range
    if energy_eV <= energies[0]:
        return sigmas[0]
    if energy_eV >= energies[-1]:
        return sigmas[-1]

    # Find bracketing indices
    for i in range(len(energies) - 1):
        if energies[i] <= energy_eV <= energies[i + 1]:
            # Handle zero or negative cross-sections
            if sigmas[i] <= 0 or sigmas[i + 1] <= 0:
                # Linear interpolation fallback
                frac = (energy_eV - energies[i]) / (energies[i + 1] - energies[i])
                return sigmas[i] + frac * (sigmas[i + 1] - sigmas[i])

            log_E = math.log(energy_eV)
            log_E0 = math.log(energies[i])
            log_E1 = math.log(energies[i + 1])
            log_s0 = math.log(sigmas[i])
            log_s1 = math.log(sigmas[i + 1])
            frac = (log_E - log_E0) / (log_E1 - log_E0)
            return math.exp(log_s0 + frac * (log_s1 - log_s0))

    return sigmas[-1]  # fallback


def fission_cross_section(isotope: str, energy_eV: float) -> float:
    """
    Neutron-induced fission cross-section σ_f in barn.

    Parameters
    ----------
    isotope : str
        Isotope name: 'U-235', 'U-238', 'Pu-239', 'Th-232'.
    energy_eV : float
        Neutron kinetic energy in eV.

    Returns
    -------
    float
        Fission cross-section in barn.

    Examples
    --------
    >>> fission_cross_section('U-235', 0.0253)  # thermal
    584.4
    >>> fission_cross_section('Pu-239', 0.0253)  # thermal
    747.4
    """
    if isotope not in _FISSION_XS:
        raise ValueError(f"No fission data for '{isotope}'. "
                         f"Available: {list(_FISSION_XS.keys())}")
    return _log_log_interp(_FISSION_XS[isotope], energy_eV)


def capture_cross_section(isotope: str, energy_eV: float) -> float:
    """
    Neutron radiative capture cross-section σ_γ in barn.

    Parameters
    ----------
    isotope : str
        Isotope name.
    energy_eV : float
        Neutron kinetic energy in eV.
    """
    if isotope not in _CAPTURE_XS:
        raise ValueError(f"No capture data for '{isotope}'. "
                         f"Available: {list(_CAPTURE_XS.keys())}")
    return _log_log_interp(_CAPTURE_XS[isotope], energy_eV)


def total_cross_section(isotope: str, energy_eV: float) -> float:
    """
    Total neutron cross-section σ_total in barn (fission + capture + elastic estimate).

    Note: elastic scattering is estimated as a constant ~4π R² where R = r₀ A^(1/3).
    For accurate elastic data, use dedicated ENDF evaluations.
    """
    from ..particles import ISOTOPES
    iso_data = None
    for name, data in ISOTOPES.items():
        if name == isotope:
            iso_data = data
            break

    sigma_f = 0.0
    sigma_c = 0.0

    if isotope in _FISSION_XS:
        sigma_f = fission_cross_section(isotope, energy_eV)
    if isotope in _CAPTURE_XS:
        sigma_c = capture_cross_section(isotope, energy_eV)

    # Rough elastic estimate: σ_el ≈ 4π (1.25 fm · A^(1/3))²
    if iso_data:
        A = iso_data['A']
    else:
        A = 235  # fallback
    r0 = 1.25  # fm
    R = r0 * A**(1.0/3.0)  # fm
    sigma_el = 4 * math.pi * R**2 * 0.01  # fm² → barn (1 barn = 100 fm²)

    return sigma_f + sigma_c + sigma_el


def alpha_ratio(isotope: str, energy_eV: float) -> float:
    """
    Capture-to-fission ratio α = σ_γ / σ_f.

    Important for reactor physics: lower α means more efficient fuel utilization.
    """
    sf = fission_cross_section(isotope, energy_eV)
    sc = capture_cross_section(isotope, energy_eV)
    if sf == 0:
        return float('inf')
    return sc / sf
