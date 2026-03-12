"""
Example: U-238 decay chain simulation.
"""

import numpy as np
from nucleon.fission.decay import activity, decay_chain_simulation, DECAY_CHAINS
from nucleon.units import YEAR_SECONDS


def main():
    print("=" * 60)
    print("U-238 Decay Chain Simulation")
    print("=" * 60)

    # Activity of 1 g U-238
    A = activity('U-238', 1.0)
    print(f"\nActivity of 1 g U-238: {A:.0f} Bq ({A/1e3:.1f} kBq)")

    # Print the chain
    print("\nU-238 Decay Chain:")
    for iso, t_half, mode in DECAY_CHAINS['U-238']:
        if t_half is not None:
            if t_half > YEAR_SECONDS:
                t_str = f"{t_half/YEAR_SECONDS:.3g} years"
            elif t_half > 86400:
                t_str = f"{t_half/86400:.2f} days"
            elif t_half > 3600:
                t_str = f"{t_half/3600:.2f} hours"
            elif t_half > 60:
                t_str = f"{t_half/60:.2f} min"
            else:
                t_str = f"{t_half:.4g} s"
        else:
            t_str = "stable"
        print(f"  {iso:8s} → {mode:4s}  t½ = {t_str}")

    # Simulate decay over geological time
    print("\n" + "-" * 40)
    print("Simulation: 1 g U-238 over 4.5 billion years")
    times = np.linspace(0, 4.5e9 * YEAR_SECONDS, 5)
    result = decay_chain_simulation('U-238', 1.0, times)

    print(f"  {'Time (Gyr)':>12s}  {'U-238 atoms':>15s}  {'Pb-206 atoms':>15s}")
    for i, t in enumerate(times):
        t_gyr = t / (1e9 * YEAR_SECONDS)
        n_u = result['atoms']['U-238'][i]
        n_pb = result['atoms']['Pb-206'][i]
        print(f"  {t_gyr:12.2f}  {n_u:15.4e}  {n_pb:15.4e}")


if __name__ == "__main__":
    main()
