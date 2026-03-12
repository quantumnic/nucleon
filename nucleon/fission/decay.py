"""
Radioactive decay chains and Bateman equations.

Simulates the time evolution of nuclide inventories in decay chains
using the Bateman equations (analytical solution for linear chains).

References:
    H. Bateman, Proc. Cambridge Phil. Soc. 15, 423 (1910)
    IAEA Nuclear Data Services (half-life data)
    NNDC/BNL chart of nuclides
"""

import math
import numpy as np

from ..constants import AVOGADRO
from ..units import YEAR_SECONDS

# ---------------------------------------------------------------------------
# Decay chain definitions: list of (isotope, half_life_seconds, decay_mode)
# Complete chains from parent to stable end product.
# ---------------------------------------------------------------------------

DECAY_CHAINS: dict[str, list[tuple[str, float, str]]] = {
    'U-238': [
        ('U-238',   4.468e9 * YEAR_SECONDS,   'α'),
        ('Th-234',  24.10 * 86400,             'β-'),
        ('Pa-234m', 1.17 * 60,                 'β-'),
        ('U-234',   2.455e5 * YEAR_SECONDS,    'α'),
        ('Th-230',  7.538e4 * YEAR_SECONDS,    'α'),
        ('Ra-226',  1600 * YEAR_SECONDS,       'α'),
        ('Rn-222',  3.8235 * 86400,            'α'),
        ('Po-218',  186.0,                     'α'),
        ('Pb-214',  26.8 * 60,                 'β-'),
        ('Bi-214',  19.9 * 60,                 'β-'),
        ('Po-214',  1.643e-4,                  'α'),
        ('Pb-210',  22.2 * YEAR_SECONDS,       'β-'),
        ('Bi-210',  5.012 * 86400,             'β-'),
        ('Po-210',  138.376 * 86400,           'α'),
        ('Pb-206',  None,                      'stable'),
    ],
    'U-235': [
        ('U-235',   7.038e8 * YEAR_SECONDS,    'α'),
        ('Th-231',  25.52 * 3600,              'β-'),
        ('Pa-231',  3.276e4 * YEAR_SECONDS,    'α'),
        ('Ac-227',  21.772 * YEAR_SECONDS,     'β-'),
        ('Th-227',  18.68 * 86400,             'α'),
        ('Ra-223',  11.43 * 86400,             'α'),
        ('Rn-219',  3.96,                      'α'),
        ('Po-215',  1.781e-3,                  'α'),
        ('Pb-211',  36.1 * 60,                 'β-'),
        ('Bi-211',  2.14 * 60,                 'α'),
        ('Tl-207',  4.77 * 60,                 'β-'),
        ('Pb-207',  None,                      'stable'),
    ],
    'Th-232': [
        ('Th-232',  1.405e10 * YEAR_SECONDS,   'α'),
        ('Ra-228',  5.75 * YEAR_SECONDS,       'β-'),
        ('Ac-228',  6.15 * 3600,               'β-'),
        ('Th-228',  1.9116 * YEAR_SECONDS,     'α'),
        ('Ra-224',  3.66 * 86400,              'α'),
        ('Rn-220',  55.6,                      'α'),
        ('Po-216',  0.145,                     'α'),
        ('Pb-212',  10.64 * 3600,              'β-'),
        ('Bi-212',  60.55 * 60,                'β-/α'),
        ('Po-212',  2.99e-7,                   'α'),
        ('Pb-208',  None,                      'stable'),
    ],
}


def decay_constant(half_life_s: float) -> float:
    """Compute decay constant λ = ln(2) / t½."""
    if half_life_s is None or half_life_s <= 0:
        return 0.0
    return math.log(2) / half_life_s


def activity(isotope: str, mass_g: float, t_seconds: float = 0.0) -> float:
    """
    Activity of a radioactive isotope in Becquerel (disintegrations/s).

    A(t) = λ · N(t) = λ · N₀ · exp(-λt)

    Parameters
    ----------
    isotope : str
        Isotope name (e.g. 'U-238', 'Sr-90').
    mass_g : float
        Initial mass in grams.
    t_seconds : float
        Time elapsed in seconds (default 0 = initial activity).
    """
    from ..particles import ISOTOPES

    if isotope not in ISOTOPES:
        raise KeyError(f"Isotope '{isotope}' not in database")

    iso = ISOTOPES[isotope]
    t_half = iso['half_life']
    if t_half is None:
        return 0.0  # stable

    A = iso['A']
    lam = math.log(2) / t_half
    N0 = (mass_g / A) * AVOGADRO
    return lam * N0 * math.exp(-lam * t_seconds)


def specific_activity(isotope: str) -> float:
    """
    Specific activity in Bq/g (activity per gram).

    A_sp = λ · N_A / M
    """
    from ..particles import ISOTOPES

    iso = ISOTOPES[isotope]
    t_half = iso['half_life']
    if t_half is None:
        return 0.0

    A = iso['A']
    lam = math.log(2) / t_half
    return lam * AVOGADRO / A


def decay_chain_simulation(
    start_isotope: str,
    initial_mass_g: float,
    time_points: list[float] | np.ndarray,
) -> dict:
    """
    Simulate a complete decay chain using Bateman equations.

    Computes the number of atoms of each nuclide in the chain
    as a function of time.

    Parameters
    ----------
    start_isotope : str
        Starting isotope (e.g. 'U-238'). Must be a key in DECAY_CHAINS.
    initial_mass_g : float
        Initial mass of the parent isotope in grams.
    time_points : array-like
        Times at which to evaluate (seconds).

    Returns
    -------
    dict with keys:
        'times'       np.ndarray of time points
        'isotopes'    list of isotope names in chain
        'atoms'       dict of {isotope: np.ndarray of atom counts}
        'activities'  dict of {isotope: np.ndarray of activity in Bq}
    """
    if start_isotope not in DECAY_CHAINS:
        raise ValueError(f"No decay chain for '{start_isotope}'. "
                         f"Available: {list(DECAY_CHAINS.keys())}")

    chain = DECAY_CHAINS[start_isotope]
    times = np.asarray(time_points, dtype=float)
    n_members = len(chain)

    # Get decay constants
    lambdas = []
    names = []
    for name, t_half, mode in chain:
        names.append(name)
        lambdas.append(decay_constant(t_half) if t_half is not None else 0.0)

    # Initial number of atoms
    parent_A = chain[0][0]  # name
    from ..particles import ISOTOPES
    if parent_A in ISOTOPES:
        mass_number = ISOTOPES[parent_A]['A']
    else:
        # Extract A from name
        mass_number = int(parent_A.split('-')[1])
    N0 = (initial_mass_g / mass_number) * AVOGADRO

    # Bateman solution for linear chain
    atoms = {name: np.zeros_like(times) for name in names}
    activities = {name: np.zeros_like(times) for name in names}

    for t_idx, t in enumerate(times):
        for n_idx in range(n_members):
            if lambdas[n_idx] == 0 and n_idx < n_members - 1:
                # Stable intermediate (shouldn't happen in real chains)
                continue

            # Bateman coefficient for member n
            # N_n(t) = N_0 · (Π_{j=0}^{n-1} λ_j) · Σ_{j=0}^{n} [exp(-λ_j t) / Π_{k≠j} (λ_k - λ_j)]
            if n_idx == 0:
                # Parent: simple exponential
                if lambdas[0] > 0:
                    atoms[names[0]][t_idx] = N0 * math.exp(-lambdas[0] * t)
                else:
                    atoms[names[0]][t_idx] = N0
            else:
                # Use Bateman formula
                prod_lambda = 1.0
                for j in range(n_idx):
                    prod_lambda *= lambdas[j]

                total = 0.0
                for j in range(n_idx + 1):
                    if lambdas[j] == 0:
                        continue
                    denom = 1.0
                    skip = False
                    for k in range(n_idx + 1):
                        if k != j:
                            diff = lambdas[k] - lambdas[j]
                            if abs(diff) < 1e-30 * max(abs(lambdas[k]), abs(lambdas[j]), 1e-50):
                                skip = True
                                break
                            denom *= diff
                    if skip:
                        continue
                    if abs(denom) > 0:
                        total += math.exp(-lambdas[j] * t) / denom

                atoms[names[n_idx]][t_idx] = N0 * prod_lambda * total

                # Handle stable end product by conservation
                if n_idx == n_members - 1 and lambdas[n_idx] == 0:
                    total_others = sum(atoms[names[i]][t_idx] for i in range(n_members - 1))
                    atoms[names[n_idx]][t_idx] = max(0.0, N0 - total_others)

            # Activity
            activities[names[n_idx]][t_idx] = lambdas[n_idx] * atoms[names[n_idx]][t_idx]

    return {
        'times': times,
        'isotopes': names,
        'atoms': atoms,
        'activities': activities,
    }
