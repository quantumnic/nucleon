"""
Example: Simulating a neutron chain reaction.

Demonstrates the Monte Carlo chain reaction simulator for
subcritical, critical, and supercritical configurations.
"""

from nucleon.fission.chain_reaction import simulate_chain_reaction


def main():
    print("=" * 60)
    print("Neutron Chain Reaction Simulation")
    print("=" * 60)

    configs = [
        ("Subcritical (k=0.95)", 0.95),
        ("Critical (k=1.00)", 1.00),
        ("Supercritical (k=1.05)", 1.05),
        ("Prompt critical (k=1.01)", 1.01),
    ]

    for name, k in configs:
        result = simulate_chain_reaction(
            n_neutrons=1000, k_effective=k,
            generations=30, seed=42
        )
        print(f"\n{name}:")
        print(f"  Initial neutrons:  {result['neutron_counts'][0]}")
        print(f"  Final neutrons:    {result['final_neutrons']}")
        print(f"  Measured k:        {result['multiplication_factor']:.4f}")
        print(f"  Prompt critical:   {result['prompt_critical']}")
        print(f"  Doubling time:     {result['doubling_time_gen']:.1f} generations")


if __name__ == "__main__":
    main()
