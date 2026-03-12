"""
Q-value calculation for nuclear reactions.

The Q-value is the energy released (or absorbed) in a nuclear reaction:
    Q = (Σ m_reactants − Σ m_products) · c²

Positive Q → exothermic reaction.
Negative Q → endothermic reaction.

Uses atomic masses from the isotope database when available,
otherwise falls back to the semi-empirical mass formula.
"""

from ..constants import AMU_MEV
from .. import particles as _p


def _get_mass_u(Z: int, A: int, count: int = 1) -> float:
    """Get atomic mass in u for a nuclide (Z, A). Multiplied by count."""
    # Special case: neutron
    if Z == 0 and A == 1:
        return count * _p.ISOTOPES['n']['mass_u']

    # Try to find in isotope database
    for iso in _p.ISOTOPES.values():
        if iso['Z'] == Z and iso['A'] == A:
            return count * iso['mass_u']

    # Fallback: use semi-empirical formula
    from .binding_energy import binding_energy
    from ..constants import PROTON_MASS, NEUTRON_MASS, ELECTRON_MASS
    N = A - Z
    M_H = PROTON_MASS + ELECTRON_MASS
    B = binding_energy(Z, A)
    m = Z * M_H + N * NEUTRON_MASS - B / AMU_MEV
    return count * m


def q_value(
    reactants: list[tuple[int, int]],
    products: list[tuple[int, int]],
) -> float:
    """
    Calculate the Q-value of a nuclear reaction in MeV.

    Each reactant/product is specified as (Z, A).
    For multiple identical particles, repeat the tuple or use q_value_counted().

    Parameters
    ----------
    reactants : list of (Z, A)
        List of reactant nuclides. E.g. [(92, 235), (0, 1)] for U-235 + n.
    products : list of (Z, A)
        List of product nuclides. E.g. [(56, 141), (36, 92), (0, 1), (0, 1), (0, 1)]
        for Ba-141 + Kr-92 + 3n.

    Returns
    -------
    float
        Q-value in MeV. Positive = exothermic.

    Examples
    --------
    >>> # U-235 fission: U-235 + n → Ba-141 + Kr-92 + 3n
    >>> q_value([(92, 235), (0, 1)], [(56, 141), (36, 92), (0, 1), (0, 1), (0, 1)])
    173.2...
    """
    m_react = sum(_get_mass_u(Z, A) for Z, A in reactants)
    m_prod = sum(_get_mass_u(Z, A) for Z, A in products)
    return (m_react - m_prod) * AMU_MEV


def q_value_counted(
    reactants: list[tuple[int, int, int]],
    products: list[tuple[int, int, int]],
) -> float:
    """
    Q-value with explicit particle counts.

    Each entry is (Z, A, count).

    Examples
    --------
    >>> # U-235 + n → Ba-141 + Kr-92 + 3n
    >>> q_value_counted([(92, 235, 1), (0, 1, 1)], [(56, 141, 1), (36, 92, 1), (0, 1, 3)])
    173.2...
    """
    m_react = sum(_get_mass_u(Z, A, n) for Z, A, n in reactants)
    m_prod = sum(_get_mass_u(Z, A, n) for Z, A, n in products)
    return (m_react - m_prod) * AMU_MEV


def q_value_fusion(reaction: str) -> float:
    """
    Q-value for common fusion reactions in MeV.

    Supported reactions: 'D-T', 'D-D_a', 'D-D_b', 'D-He3', 'p-B11'

    Literature values (used as cross-check):
        D-T:   17.59 MeV
        D-D_a:  3.27 MeV (→ He-3 + n)
        D-D_b:  4.03 MeV (→ T + p)
        D-He3: 18.35 MeV
    """
    reactions = {
        'D-T':   ([(1, 2), (1, 3)], [(2, 4), (0, 1)]),
        'D-D_a': ([(1, 2), (1, 2)], [(2, 3), (0, 1)]),
        'D-D_b': ([(1, 2), (1, 2)], [(1, 3), (1, 1)]),
        'D-He3': ([(1, 2), (2, 3)], [(2, 4), (1, 1)]),
        'p-B11': ([(1, 1), (5, 11)], [(2, 4), (2, 4), (2, 4)]),
    }
    if reaction not in reactions:
        raise ValueError(f"Unknown reaction '{reaction}'. "
                         f"Available: {list(reactions.keys())}")
    r, p = reactions[reaction]
    return q_value(r, p)
