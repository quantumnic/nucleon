"""
Visualization utilities for nuclear physics.

Provides ready-made plots for binding energy curves, cross-sections,
reactivity, decay chains, and more.

All functions return (fig, ax) tuples for further customization.
"""

import numpy as np


def plot_binding_energy_curve(Z_max: int = 92, ax=None):
    """
    Plot binding energy per nucleon vs mass number A.

    Shows the classic nuclear physics curve with Fe-56 peak.
    """
    import matplotlib.pyplot as plt
    from ..fission.binding_energy import binding_energy_per_nucleon

    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))
    else:
        fig = ax.figure

    # Select representative nuclei
    nuclei = [
        (1, 2, 'H-2'), (1, 3, 'H-3'), (2, 3, 'He-3'), (2, 4, 'He-4'),
        (3, 6, 'Li-6'), (3, 7, 'Li-7'), (4, 9, 'Be-9'), (5, 10, 'B-10'),
        (6, 12, 'C-12'), (7, 14, 'N-14'), (8, 16, 'O-16'),
        (10, 20, 'Ne-20'), (12, 24, 'Mg-24'), (14, 28, 'Si-28'),
        (16, 32, 'S-32'), (20, 40, 'Ca-40'), (26, 56, 'Fe-56'),
        (28, 62, 'Ni-62'), (29, 63, 'Cu-63'), (50, 120, 'Sn-120'),
        (82, 208, 'Pb-208'), (92, 235, 'U-235'), (92, 238, 'U-238'),
    ]

    As, BAs, labels = [], [], []
    for Z, A, label in nuclei:
        if Z <= Z_max:
            ba = binding_energy_per_nucleon(Z, A)
            As.append(A)
            BAs.append(ba)
            labels.append(label)

    ax.plot(As, BAs, 'o-', markersize=5, color='steelblue')
    for i, label in enumerate(labels):
        if label in ('He-4', 'C-12', 'O-16', 'Fe-56', 'U-238'):
            ax.annotate(label, (As[i], BAs[i]),
                        textcoords="offset points", xytext=(5, 5), fontsize=8)

    ax.set_xlabel('Mass Number A')
    ax.set_ylabel('Binding Energy per Nucleon (MeV)')
    ax.set_title('Nuclear Binding Energy Curve')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, max(As) + 10)
    ax.set_ylim(0, 10)

    return fig, ax


def plot_fusion_cross_sections(reactions=None, E_range=(1, 1000), ax=None):
    """Plot fusion cross-sections vs center-of-mass energy."""
    import matplotlib.pyplot as plt
    from ..fusion.cross_sections import fusion_cross_section

    if reactions is None:
        reactions = ['D-T', 'D-D_a', 'D-He3']

    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))
    else:
        fig = ax.figure

    E_arr = np.logspace(np.log10(E_range[0]), np.log10(E_range[1]), 500)

    for rxn in reactions:
        sigma = [fusion_cross_section(rxn, E) for E in E_arr]
        ax.loglog(E_arr, sigma, label=rxn, linewidth=2)

    ax.set_xlabel('Center-of-mass Energy (keV)')
    ax.set_ylabel('Cross-section (mb)')
    ax.set_title('Fusion Cross-sections (Bosch-Hale)')
    ax.legend()
    ax.grid(True, alpha=0.3, which='both')

    return fig, ax


def plot_reactivity(reactions=None, T_range=(1, 200), ax=None):
    """Plot Maxwellian-averaged reactivity ⟨σv⟩ vs temperature."""
    import matplotlib.pyplot as plt
    from ..fusion.reactivity import reactivity

    if reactions is None:
        reactions = ['D-T', 'D-D', 'D-He3']

    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))
    else:
        fig = ax.figure

    T_arr = np.linspace(T_range[0], T_range[1], 500)

    for rxn in reactions:
        sv = [reactivity(rxn, T) for T in T_arr]
        ax.semilogy(T_arr, sv, label=rxn, linewidth=2)

    ax.set_xlabel('Temperature (keV)')
    ax.set_ylabel('⟨σv⟩ (m³/s)')
    ax.set_title('Fusion Reactivity')
    ax.legend()
    ax.grid(True, alpha=0.3, which='both')

    return fig, ax


def plot_fission_cross_sections(isotopes=None, ax=None):
    """Plot fission cross-sections vs neutron energy."""
    import matplotlib.pyplot as plt
    from ..fission.cross_sections import fission_cross_section

    if isotopes is None:
        isotopes = ['U-235', 'U-238', 'Pu-239']

    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))
    else:
        fig = ax.figure

    E_arr = np.logspace(-2, 7, 500)  # 0.01 eV to 10 MeV

    for iso in isotopes:
        sigma = [fission_cross_section(iso, E) for E in E_arr]
        ax.loglog(E_arr, sigma, label=iso, linewidth=2)

    ax.set_xlabel('Neutron Energy (eV)')
    ax.set_ylabel('Fission Cross-section (barn)')
    ax.set_title('Neutron Fission Cross-sections')
    ax.legend()
    ax.grid(True, alpha=0.3, which='both')

    return fig, ax
