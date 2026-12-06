# Electrostatic Adsorption and Excluded Volume in Osmolyte-Modulated Disjoining Pressure of Nanoconfined Electrolytes

<p align="left">
  <a href="https://www.python.org/"><img alt="Python" src="https://img.shields.io/badge/python-%E2%89%A53.10-blue"></a>
  <a href="https://github.com/FlufffyMelon/osmolytes-gcmc/blob/main/LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-green"></a>
</p>

This repository is the official implementation of the paper:

> Semenchuk, A., Vasileva, V., Kalikin, N., Brandyshev, P. E., Budkov, Y., & Kopanichuk, I. (2026). <br>
> **Electrostatic Adsorption and Excluded Volume in Osmolyte-Modulated Disjoining Pressure of Nanoconfined Electrolytes.** <br>
> Submitted to The Journal of Chemical Physics.

The code performs grand canonical Monte Carlo (GCMC) simulations of the primitive model of an
aqueous electrolyte confined in a slit pore between two walls carrying explicit point charges.
Water is a continuous dielectric (ε = 78); the ions are charged hard spheres with the effective
hydrated radii of Na⁺ (0.331 nm) and Cl⁻ (0.383 nm). Zwitterionic osmolytes are rigid hard spheres
with ±1e point charges at their poles, with the parameters of glycine (p_z = 17 D) and
glycylglycine (p_z = 27.6 D). The pore is simulated in equilibrium with a reservoir at the same
chemical potentials, and the disjoining pressure Π = P_zz − P_b is computed by the method of
planes, resolved into ideal, electrostatic and hard-sphere contributions. The Coulomb
interaction is evaluated with the Ewald3D method with a vacuum slab and the dipole correction.
The simulations are GPU-accelerated through CuPy and fall back to NumPy on a CPU.

Disjoining pressure of the base electrolyte with and without osmolytes
(H = 3 nm, σ = −20 µC/cm², C = 0.01 M, C_z = 1 M, T = 298 K):

| Osmolyte model | p_z (D) | d_z (nm) | Π (MPa) | ΔΠ vs. osmolyte-free |
| --- | --- | --- | --- | --- |
| none | — | — | 1.6 | — |
| glycine (Gly) | 17 | 0.354 | 2.1 | ≈ +26% |
| glycylglycine (GlyGly) | 27.6 | 0.575 | 2.5 | ≈ +54% |
| Gly, uncharged analogue (q = 0) | 0 | 0.354 | — | ≈ −5% |
| GlyGly, uncharged analogue (q = 0) | 0 | 0.575 | — | ≈ −18% |

Π values are rounded to two significant figures; the percentages correspond to the unrounded
simulation values. Setting the pole charges to zero while keeping the hard sphere (the q = 0
control runs) reverses the effect: the increase of the disjoining pressure requires the charges
of the zwitterions.

## Repository structure

| Directory | Contents |
| --- | --- |
| `src/` | The MC engine: system, topology, sampler (NVT/NPT/muVT moves), Ewald handler, forces, resume-from-trajectory logic |
| `mc_main.py`, `run.sh` | Entry point: OmegaConf YAML config with command-line overrides |
| `configs/` | Small example configurations (argon NVT/NPT/muVT, Lennard-Jones reduced units) |
| `configs_prod/` | The paper's production configurations: charged slit pore and bulk reservoir, plus the q = 0 controls |
| `muvt_prod/` | Slurm drivers, run lists and the reservoir theory (BMCSL + Debye–Hückel) used to set the chemical potentials |
| `tests/` | Ewald validation suite and the grand canonical validation described below |

## Installation

The code is pure Python with optional GPU acceleration. Without a GPU it runs on the CPU
through NumPy, which is sufficient for the example systems.

```bash
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt

# optional, for GPU acceleration (requires a CUDA 12.x runtime):
uv pip install cupy-cuda12x
```

`requirements-cluster.txt` pins the exact versions (Python 3.13) used for the paper's production
runs on a GPU cluster.

## Running a simulation

### Quick start

A short NVT run of liquid argon (a few seconds on a CPU):

```bash
./run.sh configs/argon_nvt.yaml
```

Any parameter can be overridden on the command line as a dotlist:

```bash
./run.sh configs/argon_nvt.yaml --simulation.n_steps 5000 --simulation.temperature 100
./run.sh configs/argon_muvt.yaml          # grand canonical example
./run.sh configs/lj_nvt.yaml              # Lennard-Jones reduced units
```

Each run writes a timestamped directory under `results/` with a log (CSV), the trajectory in
XYZ format and a backup of the resolved configuration.

### Configuration

The YAML configuration supports `${eval: ...}` interpolations; the sweep variables of the
paper's systems (`H`, `sigma`, `C`, `Cz`, `pz`) are top-level keys that the production scripts
override on the command line. Species are declared in `types` (particles or rigid dipoles),
interactions in `pairs` (hard spheres, Lennard–Jones, Ewald). A chemical potential is given as
`{conc, mu_ex}`: the reservoir concentration of the species (mol/l) and its excess chemical
potential in kT, `mu = kT ln(ρ Λ³) + kT mu_ex`.

### The paper's systems

The slit pore (`configs_prod/slit_muvt.yaml`) and the reservoir (`configs_prod/bulk_muvt.yaml`)
are simulated at the same chemical potentials; the disjoining pressure is the difference
Π = P_zz − P_b. The excess chemical potentials come from the reservoir theory
(`muvt_prod/theory.py`):

```bash
cd muvt_prod && python -c "from theory import Theory; print(*Theory(27.6).mu_ex(0.01, 0.5))"
# -> (mu_ex of the NaCl pair, mu_ex of the zwitterion) in kT
```

and enter the run command as overrides:

```bash
cd ..
python mc_main.py configs_prod/slit_muvt.yaml pz=27.6 C=0.01 Cz=0.5 sigma=-20 H=3 \
    mu_ex_salt=<mu_ex pair> mu_ex_Z=<mu_ex zwitterion>
python mc_main.py configs_prod/bulk_muvt.yaml pz=27.6 C=0.01 Cz=0.5 \
    mu_ex_salt=<mu_ex pair> mu_ex_Z=<mu_ex zwitterion>
```

The uncharged analogues of the osmolytes are simulated with the `*_dq.yaml` configs, which take
the zwitterion diameter and pole charge as the top-level keys `d_z` and `q_z`. A run interrupted
by a cluster time limit is continued by the same command: `simulation.target_steps` is a total,
and `experiment.resume: auto` finds the run directory and continues from the last complete
trajectory frame.

### Production runs on a cluster

`muvt_prod/` drives the production runs on Slurm: a run list (TSV: kind, tag, pz, H, sigma, Cz,
total steps) is executed with one process per line, all sharing one GPU:

```bash
sbatch muvt_prod/run_prod.sh muvt_prod/runs_a.tsv   # slit + bulk at equal mu
sbatch muvt_prod/run_dq.sh ...                      # q = 0 control series
```

The `#SBATCH` header pins the partition and nodes of the cluster used for the paper; adjust it
to your own cluster. The full lists of simulated state points are the `runs_*.tsv` files.

## Validation

The validation systems are described in Sec. S2.4 of the Supplementary Material.

**Ewald sums.** `tests/run_all_tests.py` runs the Ewald validation suite:

```bash
cd tests
python run_all_tests.py            # all tests
python run_all_tests.py --test test_6   # a single test
```

| Test | System | Reference |
| --- | --- | --- |
| test_1 | two ions at varying distances | analytic Coulomb pair energy |
| test_2–test_5 | parallel / antiparallel / coaxial dipoles | analytic dipole–dipole energies |
| test_6 | NaCl crystal | Madelung energy per ion pair |
| test_7, test_8 | ions and dipoles, 3D / 2D periodic | direct Coulomb summation over periodic images, convergence to the Ewald result |
| test_9 | two ions | direct Coulomb |

The quantitative anchor is test_6: the Ewald energy per ion pair of the NaCl crystal,
−860.99 kJ/mol, agrees with the Madelung energy to a relative error of ~3 × 10⁻⁶. Tests 1–5 and
9 compare the periodic Ewald energy of a single pair in a 20 nm box with the bare pair energy;
the difference of a few kJ/mol is the contribution of the periodic images and the neutralizing
background, not an error of the sums. Tests 7 and 8 verify the 3D and 2D-periodic machinery by
converging the direct summation toward the Ewald energy. Each test writes comparison plots into
`tests/results/`.

**Grand canonical moves.** `tests/muvt_validation.py` validates the muVT insertion/deletion
moves and the chemical-potential convention (a 1–2 minute CPU run):

```bash
python tests/muvt_validation.py
```

1. *Ideal gas*: ⟨N⟩ of a muVT ideal gas agrees with the exact ρV within the statistical error.
2. *Hard-sphere mixture*: the three hard-sphere species of the paper at chemical potentials set
   by the BMCSL equation of state return the target reservoir concentrations to within ~1% at
   packing fraction η ≈ 0.08.

## Citation

To cite this work, please use:

```bibtex
@article{semenchuk2026electrostatic,
  title   = {Electrostatic Adsorption and Excluded Volume in Osmolyte-Modulated
             Disjoining Pressure of Nanoconfined Electrolytes},
  author  = {Semenchuk, Alexey and Vasileva, Victoria and Kalikin, Nikolai and
             Brandyshev, Petr E. and Budkov, Yury and Kopanichuk, Ilia},
  journal = {The Journal of Chemical Physics},
  year    = {2026}
}
```

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE).
