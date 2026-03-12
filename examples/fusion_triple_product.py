"""
Example: Fusion triple product and Lawson criterion.
"""

from nucleon.fusion.lawson import ignition_condition, lawson_criterion, triple_product
from nucleon.fusion.reactivity import reactivity
from nucleon.fusion.confinement import tokamak_energy_confinement, iter_parameters


def main():
    print("=" * 60)
    print("Fusion Triple Product & Lawson Criterion")
    print("=" * 60)

    # Ignition conditions
    for rxn in ['D-T', 'D-D_a', 'D-He3']:
        crit = ignition_condition(rxn)
        print(f"\n{rxn} Ignition:")
        print(f"  Min triple product: {crit['min_triple_product']:.2e} keV·s·m⁻³")
        print(f"  Optimal temperature: {crit['optimal_temperature_keV']:.0f} keV")

    # ITER-like parameters
    print("\n" + "-" * 40)
    print("ITER-like scenario:")
    iter_p = iter_parameters()
    tau = tokamak_energy_confinement(
        R=iter_p['R_m'], a=iter_p['a_m'], B=iter_p['B_T'],
        I_p=iter_p['I_p_MA'], n=iter_p['n_20'], P_heat=iter_p['P_heat_MW']
    )
    print(f"  Confinement time: {tau['tau_E']:.2f} s")
    print(f"  Plasma volume: {tau['plasma_volume']:.0f} m³")

    result = lawson_criterion(
        n=1e20, T_keV=25, tau_E=tau['tau_E'], reaction='D-T', Q_target=10
    )
    print(f"  Triple product: {result['triple_product']:.2e} keV·s·m⁻³")
    print(f"  Q achieved: {result['Q_achieved']:.1f}")
    print(f"  Meets Q=10 target: {result['meets_criterion']}")

    # Reactivity comparison
    print("\n" + "-" * 40)
    print("Reactivity ⟨σv⟩ at 20 keV:")
    for rxn in ['D-T', 'D-D', 'D-He3']:
        sv = reactivity(rxn, 20)
        print(f"  {rxn:6s}: {sv:.3e} m³/s")


if __name__ == "__main__":
    main()
