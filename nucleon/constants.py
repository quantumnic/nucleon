"""
CODATA 2022 physical constants for nuclear physics calculations.

All values in SI units unless noted otherwise.
References:
    CODATA 2022: https://physics.nist.gov/cuu/Constants/
    Tiesinga et al., Rev. Mod. Phys. 93, 025010 (2021) [CODATA 2018]
    Updated with 2022 recommended values where available.
"""

# Fundamental constants (exact after 2019 SI redefinition)
SPEED_OF_LIGHT = 299_792_458.0          # m/s (exact)
PLANCK = 6.62607015e-34                 # J·s (exact)
HBAR = 1.054571817e-34                  # J·s (ℏ = h/2π)
ELECTRON_CHARGE = 1.602176634e-19       # C (exact)
AVOGADRO = 6.02214076e23               # mol⁻¹ (exact)
BOLTZMANN = 1.380649e-23               # J/K (exact)

# Atomic mass unit
AMU = 1.66053906892e-27                # kg
AMU_MEV = 931.49410372                 # MeV/c²

# Particle masses in atomic mass units (u)
NEUTRON_MASS = 1.00866491606           # u
PROTON_MASS = 1.00727646677            # u
ELECTRON_MASS = 5.48579909065e-4       # u

# Particle masses in MeV/c²
NEUTRON_MASS_MEV = 939.56542052        # MeV/c²
PROTON_MASS_MEV = 938.27208816         # MeV/c²
ELECTRON_MASS_MEV = 0.51099895069      # MeV/c²

# Fine structure constant
FINE_STRUCTURE = 7.2973525643e-3       # dimensionless (α)

# Classical electron radius
ELECTRON_RADIUS = 2.8179403205e-15     # m

# Bohr radius
BOHR_RADIUS = 5.29177210544e-11       # m

# Vacuum permittivity
EPSILON_0 = 8.8541878188e-12           # F/m

# Coulomb constant
COULOMB_K = 8.9875517923e9             # N·m²/C²

# Pi (for convenience)
PI = 3.141592653589793
