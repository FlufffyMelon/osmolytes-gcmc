#!/usr/bin/env python3
"""
Test 6: NaCl crystal Madelung constant validation.

The Ewald energy per ion pair of an N x N x N NaCl cell is compared with
the Madelung energy -M * lB / a (M = 1.74756 for NaCl). This is the
quantitative validation of the Ewald3D sums described in Sec. S2.4 of the
Supplementary Material.
"""

import sys
from pathlib import Path
import numpy as np
from typing import Dict, Any

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from base_test import BaseEwaldTest
from src.molecule import Particle


class TestNaClCrystal(BaseEwaldTest):
    """NaCl crystal: Ewald energy vs the Madelung energy."""

    def __init__(self, config_file: str = "configs/test_6_nacl_crystal.yaml", **kwargs):
        """Initialize the NaCl crystal test."""
        super().__init__(config_file, **kwargs)
        self.test_name = "NaCl Crystal Madelung"

    def run_test(self) -> Dict[str, Any]:
        """Run the NaCl crystal test."""
        lattice_sizes = self.test_params.get("lattice_sizes", [2, 3, 4, 5, 6, 7, 8])
        lattice_constant = self.test_params.get("lattice_constant", 0.564)
        madelung_constant = self.test_params.get("madelung_constant", 1.74756)
        tolerance = float(self.test_params.get("rel_tolerance", 1e-4))

        computed_energies = []
        theoretical_energies = []
        n_ion_pairs = []

        for size in lattice_sizes:
            comp_energy, theo_energy, n_pairs = self._setup_nacl_crystal(
                size, lattice_constant, madelung_constant
            )
            computed_energies.append(comp_energy)
            theoretical_energies.append(theo_energy)
            n_ion_pairs.append(n_pairs)

            if self.verbose:
                print(
                    f"  Size: {size}x{size}x{size}, Computed: {comp_energy:.6f}, "
                    f"Theoretical: {theo_energy:.6f}"
                )

        # Calculate errors
        errors = self._calculate_errors(computed_energies, theoretical_energies)
        max_rel_error = float(np.max(errors["relative_error"]))

        # Create plot
        self._create_crystal_plot(
            lattice_sizes,
            computed_energies,
            theoretical_energies,
            "NaCl Crystal: Ewald vs Madelung Constant",
            "test_6_nacl_crystal.png",
        )

        return {
            "test_name": self.test_name,
            "lattice_sizes": lattice_sizes,
            "computed_energies": computed_energies,
            "theoretical_energies": theoretical_energies,
            "n_ion_pairs": n_ion_pairs,
            "lattice_constant": lattice_constant,
            "madelung_constant": madelung_constant,
            "ewald_energy": computed_energies[-1],
            "max_rel_error": max_rel_error,
            "passed": max_rel_error < tolerance,
            **errors,
            "ewald_params": self._extract_ewald_params(),
        }

    def _setup_nacl_crystal(
        self, size: int, lattice_constant: float, madelung_constant: float
    ) -> tuple[float, float, int]:
        """Build a size^3 NaCl cell and compute its Ewald energy per ion pair."""
        # Start from an empty system in the box of THIS crystal.
        self._clear_system()
        L = size * lattice_constant
        self.system.box = np.array([L, L, L], dtype=float)
        self.system.inv_box = np.where(self.system.pbc, 1.0 / self.system.box, 0.0)

        # Ewald parameters for this box, in the code's conventions: the stored
        # alpha is a^2, and n_c counts k-shells along the box side -- the same
        # formulas as the production configs (configs_prod/*.yaml).
        eps = float(self.cfg.ewald.get("eps", 1e-6))
        real_cut = 0.5 * L  # minimum-image real-space cutoff
        a = np.sqrt(-np.log(eps)) / real_cut
        n_c = int(np.ceil(2.0 * a * np.sqrt(-np.log(eps)) * L / (2.0 * np.pi)))
        eh = self.system.ewald_handler
        eh.alpha = a * a
        eh.real_cut = real_cut
        eh.n_c = n_c
        eh.initialize_k_vectors(self.system.box)
        # The structure-factor caches were allocated for the initial k-grid
        # (from the config box); rebuild them for the new one.
        eh.Sc = None
        eh.Ss = None
        eh.Sc_tot = None
        eh.Ss_tot = None
        eh.ensure_capacity(self.system.capacity)

        # Rock-salt (NaCl) lattice, conventional cubic cell of 4 Na + 4 Cl:
        # two interpenetrating fcc sublattices offset by (a/2, 0, 0), so the
        # Na-Cl nearest-neighbour distance is a/2.
        na_frac = np.array(
            [[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]]
        )
        cl_frac = na_frac + np.array([0.5, 0.0, 0.0])

        type_ids = self._get_type_ids()
        na_type_id = type_ids.get("Na", 0)
        cl_type_id = type_ids.get("Cl", 1)

        for i in range(size):
            for j in range(size):
                for k in range(size):
                    corner = np.array([i, j, k], dtype=float) * lattice_constant
                    for frac in na_frac:
                        self.system.add_molecule(
                            Particle(
                                position=corner + frac * lattice_constant,
                                type_id=na_type_id,
                                name="Na",
                                charge=1.0,
                                mass=39.0983,
                            )
                        )
                    for frac in cl_frac:
                        self.system.add_molecule(
                            Particle(
                                position=corner + frac * lattice_constant,
                                type_id=cl_type_id,
                                name="Cl",
                                charge=-1.0,
                                mass=35.453,
                            )
                        )

        # Update Ewald structure factors
        self._update_ewald_structure_factors()

        # Total Ewald energy: real space + k space + dipole correction from
        # the topology, plus the self term. The production energy path does
        # not carry the self term: it is a constant, which cancels in every
        # MC energy difference, but the absolute Madelung energy needs it.
        computed_energy, _ = self.topology.compute_energy_forces(self.system)
        charges = self.system.charges[: self.system.N_atoms]
        self_energy = -np.sqrt(eh.alpha / np.pi) * float(np.sum(charges**2)) * eh.lB_star
        computed_energy += self_energy

        # Energy per ion pair (NaCl has 2 ions per unit cell)
        n_ion_pairs = self.system.N_atoms // 2
        ewald_energy_per_pair = computed_energy / n_ion_pairs

        # Madelung energy per ion pair: -M * lB / r_nn. The tabulated Madelung
        # constant of NaCl (1.74756) is quoted with respect to the
        # nearest-neighbour distance r_nn = a / 2.
        theoretical_energy = -eh.lB_star * madelung_constant / (lattice_constant / 2.0)

        return ewald_energy_per_pair, theoretical_energy, n_ion_pairs


def main():
    """Run the NaCl crystal test."""
    import argparse

    parser = argparse.ArgumentParser(description="Test 6: NaCl Crystal Madelung")
    parser.add_argument(
        "--config",
        default="configs/test_6_nacl_crystal.yaml",
        help="Configuration file path",
    )
    parser.add_argument("--results-dir", default="results", help="Results directory")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")

    args = parser.parse_args()

    print("=" * 60)
    print("TEST 6: NACL CRYSTAL - MADELUNG CONSTANT")
    print("=" * 60)

    try:
        test = TestNaClCrystal(
            config_file=args.config, results_dir=args.results_dir, verbose=args.verbose
        )

        result = test.run_test()

        print("\nEwald parameters (per last crystal size):")
        for key, value in result["ewald_params"].items():
            print(f"{key}: {value}")

        print(f"\nTest completed successfully!")
        print(f"L2 error: {result['l2_error']:.6e}")
        print(f"Max error: {result['max_error']:.6e}")
        print(f"Mean error: {result['mean_error']:.6e}")
        print(f"Ewald energy per pair: {result['ewald_energy']:.6f}")
        print(f"Max relative error vs Madelung: {result['max_rel_error']:.3e}")
        print(f"Result: {'PASS' if result['passed'] else 'FAIL'}")
        print(f"Plot saved to: {test.results_dir / 'test_6_nacl_crystal.png'}")

    except Exception as e:
        print(f"Test failed: {e}")
        if args.verbose:
            import traceback

            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
