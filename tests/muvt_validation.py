#!/usr/bin/env python3
"""Grand canonical (muVT) validation: Supplementary Material, Sec. S2.4.

Two checks of the grand canonical moves and of the chemical-potential
convention mu = kT ln(rho Lambda^3) + kT mu_ex:

1. Ideal gas. One insertable species of zero-radius hard spheres: the pair
   energy machinery runs, but no pair can overlap, so the particles are an
   ideal gas. The mean number of particles is then exactly <N> = rho V,
   where rho is the reservoir number density set by {conc, mu_ex}. The
   simulated <N> must agree with this value within the statistical error.

2. Hard-sphere mixture. The three hard-sphere species of the paper (Na, Cl
   and the zwitterion sphere G, all uncharged) at the reservoir
   concentrations C_Na = C_Cl = 0.2 M and C_G = 0.5 M. The excess chemical
   potentials are taken from the Boublik-Mansoori-Carnahan-Starling-Leland
   (BMCSL) equation of state (muvt_prod/bmcsl.py -- the same implementation
   that sets mu_ex for the production runs). At this low packing fraction
   (eta ~ 0.08) BMCSL is accurate to well under a percent, so the simulation
   must return the target concentrations.

Run from the repository root (or from tests/):

    python tests/muvt_validation.py
    python tests/muvt_validation.py --steps-ideal 200000 --steps-hs 400000
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

# Make src/ and the repository root importable from anywhere.
HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from src.utils import (  # noqa: E402
    create_sampler,
    create_system,
    create_topology,
    create_units,
    setup_initial_configuration,
)
from muvt_prod.bmcsl import mu_ex as bmcs_mu_ex  # noqa: E402

NA = 0.602214076  # (mol/l) -> 1/nm^3
TEMPERATURE = 298.0  # K
N_CHUNKS = 200  # count samples per run (blocks are averaged over chunks)
N_BLOCKS = 10  # statistical error by block averaging


def build_config(simulation, types, pairs=None, box=(10.0, 10.0, 10.0),
                 init="uniform", min_distance=None):
    """Assemble a minimal muVT configuration for the framework."""
    cfg = {
        "experiment": {"name": "muvt_validation", "results_dir": "results"},
        "debug": False,
        "units": {"system": "standard"},
        "simulation": dict(simulation, temperature=TEMPERATURE),
        "system": {
            "initial_capacity": 1024,
            "non_static_init": {"mode": init},
            "static_init": {"mode": "uniform"},
            "box": list(box),
            "pbc": [True, True, True],
        },
        "types": types,
        "sampler": {
            "actions": [
                {"action": "translate", "probability": 0.6},
                {"action": "insert", "probability": 0.2},
                {"action": "delete", "probability": 0.2},
            ],
            "max_displacement": 0.3,
        },
    }
    if min_distance is not None:
        cfg["system"]["non_static_init"]["min_distance"] = min_distance
    if pairs is not None:
        cfg["pairs"] = pairs
    return OmegaConf.create(cfg)


def run_muvt(cfg, n_steps, discard_frac=0.3, n_blocks=N_BLOCKS):
    """Run a muVT simulation in memory.

    Returns (names, mean_counts, stderr_counts): the per-type molecule
    counts averaged over the production part of the run, with the one-sigma
    statistical error from `n_blocks` blocks.
    """
    units = create_units(cfg)
    system = create_system(cfg, units)
    topology = create_topology(cfg, units)
    setup_initial_configuration(system, cfg.get("types", []), topology, cfg=cfg)
    sampler = create_sampler(system, topology, cfg, None, units)

    names = list(cfg["simulation"]["mu"].keys())

    # Equilibration.
    n_eq = int(discard_frac * n_steps)
    sampler.move(n_eq)

    # Production: sample the counts at many small chunk boundaries.
    n_prod = n_steps - n_eq
    chunk = max(1, n_prod // N_CHUNKS)
    samples = np.empty((N_CHUNKS, len(names)))
    done = 0
    for i in range(N_CHUNKS):
        take = chunk if i < N_CHUNKS - 1 else n_prod - done
        sampler.move(max(1, take))
        done += take
        samples[i] = [system.get_molecule_count_by_type(n) for n in names]

    # Block averaging (Flyvbjerg-Petersen style: mean of block means).
    per_block = N_CHUNKS // n_blocks
    blocks = samples[: per_block * n_blocks].reshape(n_blocks, per_block, len(names))
    block_means = blocks.mean(axis=1)
    mean = block_means.mean(axis=0)
    stderr = block_means.std(axis=0, ddof=1) / np.sqrt(n_blocks)
    return names, mean, stderr


def check_ideal_gas(n_steps):
    """<N> of the muVT ideal gas against the exact rho V."""
    conc = 0.031581  # mol/l; exact <N> = 19.02 in a 10 nm cube
    box_volume = 1000.0  # nm^3
    expected = conc * NA * box_volume

    cfg = build_config(
        simulation={
            "ensemble": "muVT",
            "mu": {"Ar": {"conc": conc, "mu_ex": 0.0}},
            "n_steps": n_steps,
        },
        types=[{"Particle": {"type": "Ar", "mass": 39.948, "charge": 0.0, "count": 10}}],
        # Zero-radius hard spheres: the energy machinery runs, but no pair can
        # ever overlap, so the particles are an ideal gas.
        pairs=[{
            "types": ["Ar", "Ar"],
            "forces": [{"kind": "hard_sphere", "r1": 0.0, "r2": 0.0}],
        }],
    )
    names, mean, stderr = run_muvt(cfg, n_steps)
    n_mean, n_err = mean[0], stderr[0]

    ok = abs(n_mean - expected) < 3.0 * max(n_err, 1e-9)
    print(f"Ideal gas: <N> = {n_mean:.2f} +/- {n_err:.2f}, "
          f"exact rho V = {expected:.2f}  ->  "
          f"{'PASS' if ok else 'FAIL'}")
    return ok


def check_hard_sphere_mixture(n_steps):
    """Reservoir concentrations of the HS mixture against BMCSL targets."""
    r = {"Na": 0.331, "Cl": 0.383, "G": 27.6 / 48.032047 / 2}  # nm
    sig = np.array([2 * r["Na"], 2 * r["Cl"], 2 * r["G"]])
    conc = {"Na": 0.2, "Cl": 0.2, "G": 0.5}  # mol/l
    rho = np.array([conc["Na"], conc["Cl"], conc["G"]]) * NA
    mu_ex = bmcs_mu_ex(rho, sig)  # kT, one per species

    box_volume = 1000.0  # nm^3
    target_n = rho * box_volume

    species = ("Na", "Cl", "G")
    pairs = [
        {
            "types": [species[i], species[j]],
            "forces": [{"kind": "hard_sphere", "r1": r[species[i]], "r2": r[species[j]]}],
        }
        for i in range(len(species))
        for j in range(i, len(species))
    ]
    cfg = build_config(
        simulation={
            "ensemble": "muVT",
            "mu": {
                "Na": {"conc": conc["Na"], "mu_ex": float(mu_ex[0])},
                "Cl": {"conc": conc["Cl"], "mu_ex": float(mu_ex[1])},
                "G": {"conc": conc["G"], "mu_ex": float(mu_ex[2])},
            },
            "n_steps": n_steps,
        },
        types=[
            {"Particle": {"type": "Na", "mass": 39.0983, "charge": 0.0, "count": 72}},
            {"Particle": {"type": "Cl", "mass": 35.453, "charge": 0.0, "count": 72}},
            {"Particle": {"type": "G", "mass": 18.01528, "charge": 0.0, "count": 180}},
        ],
        pairs=pairs,
        init="uniform",
    )
    names, mean, stderr = run_muvt(cfg, n_steps)

    print("Hard-sphere mixture vs BMCSL "
          f"(eta = {np.pi / 6 * np.sum(rho * sig**3):.3f}):")
    ok = True
    for i, name in enumerate(names):
        rel = abs(mean[i] - target_n[i]) / target_n[i]
        tol = max(0.02, 3.0 * stderr[i] / target_n[i])
        line_ok = rel < tol
        ok = ok and line_ok
        print(f"  {name:>2s}: <N> = {mean[i]:7.2f} +/- {stderr[i]:.2f}  "
              f"target {target_n[i]:7.2f}  rel. dev. {100 * rel:5.2f}%  "
              f"tol {100 * tol:4.2f}%  ->  {'PASS' if line_ok else 'FAIL'}")
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps-ideal", type=int, default=400_000,
                        help="MC steps for the ideal-gas check")
    parser.add_argument("--steps-hs", type=int, default=600_000,
                        help="MC steps for the hard-sphere mixture check")
    args = parser.parse_args()

    print("=" * 70)
    print("GRAND CANONICAL (muVT) VALIDATION")
    print("=" * 70)

    ok_ideal = check_ideal_gas(args.steps_ideal)
    ok_hs = check_hard_sphere_mixture(args.steps_hs)

    print("=" * 70)
    if ok_ideal and ok_hs:
        print("ALL CHECKS PASSED")
        return 0
    print("VALIDATION FAILED")
    return 1


if __name__ == "__main__":
    sys.exit(main())
