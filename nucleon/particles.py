"""
Isotope database with nuclear properties.

Data sources:
    - AME2020 atomic mass evaluation (Wang et al., Chinese Physics C 45, 030003, 2021)
    - NUBASE2020 (Kondev et al., Chinese Physics C 45, 030001, 2021)
    - NNDC / Brookhaven National Laboratory

Each isotope is stored as a dict with keys:
    Z           atomic number
    A           mass number
    mass_u      atomic mass in unified atomic mass units (u)
    half_life   half-life in seconds (None = stable)
    spin        ground-state spin (as string, e.g. '0+', '7/2-')
    abundance   natural isotopic abundance (0-1, 0 if radioactive)
"""

import math
from . import constants as C

# ---------------------------------------------------------------------------
# Isotope data  {symbol: {properties}}
# Masses are *atomic* masses in u (include electrons).
# ---------------------------------------------------------------------------

ISOTOPES: dict[str, dict] = {
    # ---- Hydrogen ----
    'n':     {'Z': 0, 'A': 1, 'mass_u': 1.00866491595, 'half_life': 611.0, 'spin': '1/2+', 'abundance': 0.0},
    'H-1':   {'Z': 1, 'A': 1, 'mass_u': 1.00782503207, 'half_life': None, 'spin': '1/2+', 'abundance': 0.999885},
    'H-2':   {'Z': 1, 'A': 2, 'mass_u': 2.01410177812, 'half_life': None, 'spin': '1+',   'abundance': 0.000115},
    'H-3':   {'Z': 1, 'A': 3, 'mass_u': 3.01604928199, 'half_life': 3.888e8, 'spin': '1/2+', 'abundance': 0.0},
    # ---- Helium ----
    'He-3':  {'Z': 2, 'A': 3, 'mass_u': 3.01602932265, 'half_life': None, 'spin': '1/2+', 'abundance': 1.34e-6},
    'He-4':  {'Z': 2, 'A': 4, 'mass_u': 4.00260325413, 'half_life': None, 'spin': '0+',   'abundance': 0.99999987},
    # ---- Lithium ----
    'Li-6':  {'Z': 3, 'A': 6, 'mass_u': 6.01512279, 'half_life': None, 'spin': '1+',   'abundance': 0.0759},
    'Li-7':  {'Z': 3, 'A': 7, 'mass_u': 7.01600344, 'half_life': None, 'spin': '3/2-', 'abundance': 0.9241},
    # ---- Boron ----
    'B-10':  {'Z': 5, 'A': 10, 'mass_u': 10.0129369, 'half_life': None, 'spin': '3+', 'abundance': 0.199},
    'B-11':  {'Z': 5, 'A': 11, 'mass_u': 11.0093054, 'half_life': None, 'spin': '3/2-', 'abundance': 0.801},
    # ---- Carbon ----
    'C-12':  {'Z': 6, 'A': 12, 'mass_u': 12.000000000, 'half_life': None, 'spin': '0+', 'abundance': 0.9893},
    # ---- Iron ----
    'Fe-56': {'Z': 26, 'A': 56, 'mass_u': 55.9349375, 'half_life': None, 'spin': '0+', 'abundance': 0.9175},
    # ---- Nickel ----
    'Ni-62': {'Z': 28, 'A': 62, 'mass_u': 61.9283451, 'half_life': None, 'spin': '0+', 'abundance': 0.0363},
    # ---- Krypton (fission product) ----
    'Kr-85': {'Z': 36, 'A': 85, 'mass_u': 84.9125273, 'half_life': 3.394e8, 'spin': '9/2+', 'abundance': 0.0},
    'Kr-92': {'Z': 36, 'A': 92, 'mass_u': 91.9261528, 'half_life': 1.84, 'spin': '0+', 'abundance': 0.0},
    # ---- Strontium (fission product) ----
    'Sr-90': {'Z': 38, 'A': 90, 'mass_u': 89.9077386, 'half_life': 9.084e8, 'spin': '0+', 'abundance': 0.0},
    # ---- Iodine (fission product) ----
    'I-131': {'Z': 53, 'A': 131, 'mass_u': 130.9061246, 'half_life': 6.933e5, 'spin': '7/2+', 'abundance': 0.0},
    # ---- Xenon (fission product / neutron poison) ----
    'Xe-135': {'Z': 54, 'A': 135, 'mass_u': 134.9072078, 'half_life': 3.291e4, 'spin': '3/2+', 'abundance': 0.0},
    # ---- Caesium (fission product) ----
    'Cs-137': {'Z': 55, 'A': 137, 'mass_u': 136.9070895, 'half_life': 9.489e8, 'spin': '7/2+', 'abundance': 0.0},
    # ---- Barium (fission product) ----
    'Ba-141': {'Z': 56, 'A': 141, 'mass_u': 140.914411, 'half_life': 1098.0, 'spin': '3/2-', 'abundance': 0.0},
    # ---- Lead (end of decay chains) ----
    'Pb-206': {'Z': 82, 'A': 206, 'mass_u': 205.9744657, 'half_life': None, 'spin': '0+', 'abundance': 0.241},
    'Pb-207': {'Z': 82, 'A': 207, 'mass_u': 206.9758973, 'half_life': None, 'spin': '1/2-', 'abundance': 0.221},
    'Pb-208': {'Z': 82, 'A': 208, 'mass_u': 207.9766525, 'half_life': None, 'spin': '0+', 'abundance': 0.524},
    # ---- Bismuth ----
    'Bi-209': {'Z': 83, 'A': 209, 'mass_u': 208.9803991, 'half_life': 6.01e26, 'spin': '9/2-', 'abundance': 1.0},
    # ---- Polonium ----
    'Po-210': {'Z': 84, 'A': 210, 'mass_u': 209.9828741, 'half_life': 1.196e7, 'spin': '0+', 'abundance': 0.0},
    'Po-214': {'Z': 84, 'A': 214, 'mass_u': 213.9952014, 'half_life': 1.643e-4, 'spin': '0+', 'abundance': 0.0},
    'Po-218': {'Z': 84, 'A': 218, 'mass_u': 218.0089735, 'half_life': 186.0, 'spin': '0+', 'abundance': 0.0},
    # ---- Radon ----
    'Rn-222': {'Z': 86, 'A': 222, 'mass_u': 222.0175782, 'half_life': 3.303e5, 'spin': '0+', 'abundance': 0.0},
    # ---- Radium ----
    'Ra-226': {'Z': 88, 'A': 226, 'mass_u': 226.0254103, 'half_life': 5.049e10, 'spin': '0+', 'abundance': 0.0},
    # ---- Thorium ----
    'Th-230': {'Z': 90, 'A': 230, 'mass_u': 230.0331341, 'half_life': 2.379e12, 'spin': '0+', 'abundance': 0.0},
    'Th-232': {'Z': 90, 'A': 232, 'mass_u': 232.0380558, 'half_life': 4.434e17, 'spin': '0+', 'abundance': 1.0},
    'Th-234': {'Z': 90, 'A': 234, 'mass_u': 234.0435997, 'half_life': 2.082e6, 'spin': '0+', 'abundance': 0.0},
    # ---- Protactinium ----
    'Pa-231': {'Z': 91, 'A': 231, 'mass_u': 231.0358842, 'half_life': 1.034e12, 'spin': '3/2-', 'abundance': 0.0},
    'Pa-234m': {'Z': 91, 'A': 234, 'mass_u': 234.0433080, 'half_life': 70.2, 'spin': '0-', 'abundance': 0.0},
    # ---- Uranium ----
    'U-233':  {'Z': 92, 'A': 233, 'mass_u': 233.0396355, 'half_life': 5.024e12, 'spin': '5/2+', 'abundance': 0.0},
    'U-234':  {'Z': 92, 'A': 234, 'mass_u': 234.0409523, 'half_life': 7.747e12, 'spin': '0+', 'abundance': 5.4e-5},
    'U-235':  {'Z': 92, 'A': 235, 'mass_u': 235.0439301, 'half_life': 2.221e16, 'spin': '7/2-', 'abundance': 0.0072},
    'U-238':  {'Z': 92, 'A': 238, 'mass_u': 238.0507884, 'half_life': 1.410e17, 'spin': '0+', 'abundance': 0.9927},
    # ---- Neptunium ----
    'Np-237': {'Z': 93, 'A': 237, 'mass_u': 237.0481736, 'half_life': 6.77e13, 'spin': '5/2+', 'abundance': 0.0},
    # ---- Plutonium ----
    'Pu-239': {'Z': 94, 'A': 239, 'mass_u': 239.0521636, 'half_life': 7.600e11, 'spin': '1/2+', 'abundance': 0.0},
    'Pu-241': {'Z': 94, 'A': 241, 'mass_u': 241.0568517, 'half_life': 4.525e8, 'spin': '5/2+', 'abundance': 0.0},
}


def get_isotope(name: str) -> dict:
    """
    Look up isotope data by name (e.g. 'U-235', 'He-4', 'n').

    Returns a copy of the isotope dict. Raises KeyError if not found.
    """
    if name not in ISOTOPES:
        raise KeyError(f"Isotope '{name}' not in database. "
                       f"Available: {', '.join(sorted(ISOTOPES.keys()))}")
    return dict(ISOTOPES[name])


def atomic_mass(name: str) -> float:
    """Return atomic mass in unified atomic mass units (u)."""
    return ISOTOPES[name]['mass_u']


def nuclear_mass_u(name: str) -> float:
    """
    Return *nuclear* mass in u (atomic mass minus electron masses,
    ignoring electron binding energy which is negligible at MeV scale).
    """
    iso = ISOTOPES[name]
    return iso['mass_u'] - iso['Z'] * C.ELECTRON_MASS


def half_life(name: str) -> float | None:
    """Return half-life in seconds, or None if stable."""
    return ISOTOPES[name]['half_life']


def decay_constant(name: str) -> float:
    """Return decay constant λ = ln(2)/t½ in s⁻¹. Raises ValueError for stable isotopes."""
    t_half = ISOTOPES[name]['half_life']
    if t_half is None:
        raise ValueError(f"{name} is stable (no decay constant)")
    return math.log(2) / t_half
