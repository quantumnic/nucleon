"""
Simplified Monte Carlo chain reaction simulation.

Models neutron multiplication over successive generations with
statistical fluctuations. Useful for understanding criticality
behavior and demonstrating exponential growth/decay.

This is a pedagogical tool, not a replacement for production
Monte Carlo transport codes (MCNP, OpenMC, Serpent).
"""

import numpy as np
from dataclasses import dataclass


def simulate_chain_reaction(
    n_neutrons: int = 1000,
    k_effective: float = 1.05,
    generations: int = 50,
    track_history: bool = True,
    seed: int | None = None,
) -> dict:
    """
    Monte Carlo simulation of a neutron chain reaction.

    Each generation, every neutron produces a Poisson-distributed
    number of next-generation neutrons with mean k_effective.

    Parameters
    ----------
    n_neutrons : int
        Initial number of neutrons.
    k_effective : float
        Effective multiplication factor. >1 supercritical, <1 subcritical.
    generations : int
        Number of generations to simulate.
    track_history : bool
        If True, record neutron count at each generation.
    seed : int or None
        Random seed for reproducibility.

    Returns
    -------
    dict with keys:
        'generations'           list of generation numbers
        'neutron_counts'        list of neutron counts per generation
        'multiplication_factor' measured k from simulation
        'prompt_critical'       bool, True if k > 1 + β_eff (assumed β ≈ 0.0065)
        'doubling_time_gen'     generations to double (if supercritical)
        'final_neutrons'        neutron count at last generation
    """
    rng = np.random.default_rng(seed)

    gen_list = [0]
    count_list = [n_neutrons]
    current = n_neutrons

    for g in range(1, generations + 1):
        if current <= 0:
            gen_list.append(g)
            count_list.append(0)
            continue

        # Cap to prevent memory issues
        if current > 1_000_000:
            # Sample statistically
            next_count = int(rng.poisson(k_effective * current))
        else:
            # Each neutron produces Poisson(k) new neutrons
            next_count = int(np.sum(rng.poisson(k_effective, size=current)))

        current = next_count
        if track_history:
            gen_list.append(g)
            count_list.append(current)

    # Compute measured multiplication factor
    if len(count_list) >= 3 and count_list[0] > 0:
        # Average k from last few generations
        k_values = []
        for i in range(max(1, len(count_list) - 10), len(count_list)):
            if count_list[i - 1] > 0:
                k_values.append(count_list[i] / count_list[i - 1])
        k_measured = float(np.mean(k_values)) if k_values else k_effective
    else:
        k_measured = k_effective

    # Prompt critical if k > 1 + β_eff
    beta_eff = 0.0065  # typical U-235
    prompt_critical = k_effective > (1.0 + beta_eff)

    # Doubling time in generations
    if k_effective > 1.0:
        doubling = np.log(2) / np.log(k_effective)
    else:
        doubling = float('inf')

    return {
        'generations': gen_list,
        'neutron_counts': count_list,
        'multiplication_factor': k_measured,
        'prompt_critical': prompt_critical,
        'doubling_time_gen': doubling,
        'final_neutrons': count_list[-1] if count_list else 0,
    }
