"""
Example: Critical mass calculations for various configurations.
"""

from nucleon.fission.criticality import critical_mass, four_factor_formula


def main():
    print("=" * 60)
    print("Critical Mass Calculator")
    print("=" * 60)

    # Bare sphere calculations
    for isotope in ['U-235', 'Pu-239', 'U-233']:
        result = critical_mass(isotope, enrichment=1.0)
        print(f"\n{isotope} (bare sphere):")
        print(f"  Critical mass:   {result['critical_mass_kg']:.1f} kg")
        print(f"  Critical radius: {result['critical_radius_m']*100:.1f} cm")

    # Effect of reflector
    print("\n" + "-" * 40)
    print("U-235 with various reflectors:")
    for reflector in [None, 'water', 'graphite', 'beryllium']:
        result = critical_mass('U-235', reflector=reflector)
        name = reflector or 'bare'
        print(f"  {name:12s}: {result['critical_mass_kg']:6.1f} kg")

    # Four-factor formula
    print("\n" + "-" * 40)
    print("Four-Factor Formula (typical LWR):")
    result = four_factor_formula(
        fuel='U-235', epsilon=1.03, p=0.87, f=0.90
    )
    print(f"  η = {result['eta']:.3f}")
    print(f"  ε = {result['epsilon']:.3f}")
    print(f"  p = {result['p']:.3f}")
    print(f"  f = {result['f']:.3f}")
    print(f"  k_inf = {result['k_inf']:.4f}")


if __name__ == "__main__":
    main()
