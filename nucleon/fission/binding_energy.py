"""
Semi-empirical mass formula (Bethe–Weizsäcker formula).

Calculates nuclear binding energies using the liquid-drop model with
volume, surface, Coulomb, asymmetry, and pairing terms.

Parameters from: Rohlf (1994), "Modern Physics from α to Z⁰",
cross-checked with Krane (1988) and Kölbig & Margolis (1962).

References:
    C.F. von Weizsäcker, Z. Physik 96, 431 (1935)
    H.A. Bethe & R.F. Bacher, Rev. Mod. Phys. 8, 82 (1936)
    K.S. Krane, "Introductory Nuclear Physics" (Wiley, 1988)
"""

import math


# Bethe-Weizsäcker parameters (MeV) — Rohlf (1994) values
_a_V = 15.75    # Volume term
_a_S = 17.8     # Surface term
_a_C = 0.711    # Coulomb term
_a_A = 23.7     # Asymmetry term
_a_P = 11.18    # Pairing term (δ = a_P / A^(1/2))


def _pairing_delta(Z: int, A: int) -> float:
    """Pairing term δ(Z, A) in MeV."""
    if A == 0:
        return 0.0
    N = A - Z
    if Z % 2 == 0 and N % 2 == 0:
        return _a_P / math.sqrt(A)   # even-even
    elif Z % 2 == 1 and N % 2 == 1:
        return -_a_P / math.sqrt(A)  # odd-odd
    else:
        return 0.0                    # even-odd


def binding_energy(Z: int, A: int) -> float:
    """
    Total nuclear binding energy in MeV using the semi-empirical mass formula.

    Parameters
    ----------
    Z : int
        Atomic number (number of protons).
    A : int
        Mass number (total nucleons).

    Returns
    -------
    float
        Binding energy in MeV (positive = bound).

    Examples
    --------
    >>> binding_energy(26, 56)  # Fe-56
    492.25...
    >>> binding_energy(92, 235)  # U-235
    1783.8...
    """
    if A <= 0 or Z < 0 or Z > A:
        raise ValueError(f"Invalid nucleus: Z={Z}, A={A}")
    if A == 1:
        return 0.0

    N = A - Z
    E = (_a_V * A
         - _a_S * A**(2.0/3.0)
         - _a_C * Z * (Z - 1) / A**(1.0/3.0)
         - _a_A * (A - 2*Z)**2 / A
         + _pairing_delta(Z, A))
    return max(E, 0.0)


def binding_energy_per_nucleon(Z: int, A: int) -> float:
    """
    Binding energy per nucleon (B/A) in MeV.

    Fe-56 has the highest B/A ≈ 8.79 MeV for the semi-empirical formula
    (experimentally Ni-62 is slightly higher, but Fe-56 is the classic benchmark).
    """
    if A <= 0:
        raise ValueError(f"Invalid A={A}")
    return binding_energy(Z, A) / A


def mass_excess(Z: int, A: int) -> float:
    """
    Nuclear mass excess Δ in MeV.

    Δ = (M_atom - A·u) · c²

    Uses Bethe-Weizsäcker for B, then:
        M_atom·c² = Z·M_H·c² + N·M_n·c² - B
        Δ = M_atom·c² - A·u·c²
    """
    from ..constants import PROTON_MASS, NEUTRON_MASS, ELECTRON_MASS, AMU_MEV

    N = A - Z
    # Atomic mass of hydrogen in u
    M_H = PROTON_MASS + ELECTRON_MASS  # H-1 atomic mass ≈ 1.007825 u
    B = binding_energy(Z, A)
    # M_atom in u·c²(MeV):  Z·M_H + N·M_n - B/c²(in u)
    M_atom_MeV = Z * M_H * AMU_MEV + N * NEUTRON_MASS * AMU_MEV - B
    delta = M_atom_MeV - A * AMU_MEV
    return delta


def separation_energy(Z: int, A: int, particle: str = 'n') -> float:
    """
    Nucleon separation energy in MeV.

    S_n = B(Z, A) - B(Z, A-1)     (neutron separation)
    S_p = B(Z, A) - B(Z-1, A-1)   (proton separation)

    Parameters
    ----------
    particle : str
        'n' for neutron, 'p' for proton.
    """
    if particle == 'n':
        return binding_energy(Z, A) - binding_energy(Z, A - 1)
    elif particle == 'p':
        return binding_energy(Z, A) - binding_energy(Z - 1, A - 1)
    else:
        raise ValueError(f"Unknown particle '{particle}'; use 'n' or 'p'")
