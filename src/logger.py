"""
Logger class for Monte Carlo simulation output and trajectory writing.
Features organized output directories with timestamps and numerical data analysis.
"""

import time
import pandas as pd
from datetime import datetime
from typing import Optional, TextIO, Dict, List, Any
from pathlib import Path
from .system import System
from .topology import Topology, BULK_PRESSURE_COLUMNS
from .units import Units
import numpy as np
import atexit


class Logger:
    """
    Logger class for handling simulation output, logging, and data analysis.
    Creates organized output directories with timestamps and exports data for analysis.
    """

    def __init__(
        self,
        experiment_name: str = "simulation",
        results_dir: str = "results",
        log_interval: int = 100,
        xyz_interval: int = 1000,
        overwrite: bool = True,
        units: Units = None,
        insertable_type_names: Optional[List[str]] = None,
        resume: Any = None,
        recompute_interval: int = 100_000,
    ):
        """
        Initialize the logger.

        Args:
            experiment_name: Name of the experiment for folder creation
            results_dir: Base results directory
            log_interval: Steps between log entries
            xyz_interval: Steps between XYZ frames
            overwrite: Whether to overwrite existing files
            units: Units system for labeling outputs
            insertable_type_names: Ordered list of insertable type names for
                per-type count columns (muVT).
            resume: A `src.resume.ResumeState` to continue. The run keeps its
                original directory and its three output files are appended to
                rather than recreated, so a run extended in several segments
                stays one trajectory and one CSV for the analysis to read.
            recompute_interval: Steps between full recomputes of the cached
                energy and forces (-1 or 0: never). The caches are otherwise
                only updated incrementally; each recompute resets them and
                writes the drift it removed into the log.
        """
        self.experiment_name = experiment_name
        self.base_results_dir = results_dir
        self.log_interval = log_interval
        self.xyz_interval = xyz_interval
        self.recompute_interval = recompute_interval
        self.units = units or Units()
        self.insertable_type_names: List[str] = list(insertable_type_names or [])
        self.resume = resume

        if resume is None:
            # Create timestamped output directory
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.output_dir = Path(results_dir) / f"{experiment_name}_{timestamp}"
            self.output_dir.mkdir(parents=True, exist_ok=True)
        else:
            self.output_dir = Path(resume.run_dir)

        # Define output file paths
        self.log_file = self.output_dir / "simulation.log"
        self.xyz_file = self.output_dir / "trajectory.xyz"
        self.data_file = self.output_dir / "simulation_data.csv"
        self.config_backup_file = self.output_dir / "config_backup.yaml"

        # Initialize files
        if resume is None:
            self._init_log_file()
        self._init_xyz_file()
        self._init_data_file()

        # Persistent file handles for streaming writes. On a resume every one
        # of them is opened for append: "w" here would erase the trajectory
        # this run is being restarted *from*.
        self._log_handle: Optional[TextIO] = open(self.log_file, "a")
        self._xyz_handle: Optional[TextIO] = open(self.xyz_file, "a")
        self._data_handle: Optional[TextIO] = open(
            self.data_file, "a" if resume is not None else "w"
        )

        # CSV header management
        self._data_header_written: bool = False
        self._data_columns: List[str] = []
        self._action_keys: List[str] = []

        # Track simulation start time
        self.start_time = time.time()

        if resume is not None:
            self._adopt_resumed_state(resume)

        # Ensure safe close on interpreter exit
        atexit.register(self.finalize)

    def _init_log_file(self) -> None:
        """Initialize the log file."""
        with open(self.log_file, "w") as f:
            f.write("# Monte Carlo Simulation Log\n")
            f.write(f"# Experiment: {self.experiment_name}\n")
            f.write(f"# Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"# Output directory: {self.output_dir}\n")
            f.write(
                f"# Units: energy={self.units.energy_label}, length={self.units.length_label}, "
            )
            f.write(
                f"temperature={self.units.temperature_label}, pressure={self.units.pressure_label}\n"
            )
            f.write(
                "Columns: Step, Time(s), N_atoms, E_pot, E_tail, E_total, Temperature, Volume, Density, P_id, P_vir, P_tail, P_total, Mu_id, Total_charge, Acceptance_ratio, Action_ratios\n"
            )

    def _init_xyz_file(self) -> None:
        """Initialize the XYZ trajectory file."""
        self.xyz_file.touch()

    def _init_data_file(self) -> None:
        """Initialize the CSV data file (header written on first log_step)."""
        # Header will be written lazily on first use
        pass

    def _adopt_resumed_state(self, resume) -> None:
        """Continue an existing run's log, CSV and clock.

        The CSV header is taken from the file rather than rebuilt, because
        `log_step` composes the column list from whatever it sees on its first
        call: a segment that happened to log before any move was attempted
        would otherwise emit a different set of `acceptance_*` columns and the
        appended rows would silently stop lining up with the header.

        `start_time` is pushed back by the elapsed time already in the file so
        that `time_s` keeps counting from the start of the whole run. Without
        that, every segment would restart the column at zero and it would no
        longer be usable as a time axis.
        """
        self._data_columns = list(resume.columns)
        self._data_header_written = bool(self._data_columns)
        self._action_keys = [
            c[len("acceptance_") :]
            for c in self._data_columns
            if c.startswith("acceptance_") and c != "acceptance_total"
        ]
        self.start_time = time.time() - float(resume.time_s)

        banner = [
            "# ---------------------------------------------------------------",
            f"# RESUMED at step {resume.step} on "
            f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "#   the state is the last complete frame of trajectory.xyz; the "
            "RNG is reseeded,",
            "#   and the acceptance ratios below count this segment only.",
        ]
        if resume.xyz_dropped_bytes or resume.csv_dropped_rows:
            banner.append(
                f"#   trimmed a partial tail: {resume.xyz_dropped_bytes} bytes of "
                f"trajectory.xyz, {resume.csv_dropped_rows} CSV row(s)"
            )
        banner.append(
            "# ---------------------------------------------------------------"
        )
        self._log_handle.write("\n".join(banner) + "\n")
        self._log_handle.flush()

    def backup_config(self, config_dict: Dict[str, Any]) -> None:
        """
        Backup the configuration used for this simulation.

        Args:
            config_dict: Configuration dictionary to backup
        """
        import yaml

        path = self.config_backup_file
        if self.resume is not None:
            # config_backup.yaml is what a resume and the analysis rebuild the
            # run from, so a segment records its own configuration beside it
            # instead of overwriting the one the run was started with.
            path = self.output_dir / f"config_backup_resume_{self.resume.step}.yaml"
        with open(path, "w") as f:
            yaml.dump(config_dict, f, default_flow_style=False, indent=2)

    def log_step(
        self, step: int, system: System, topology: Topology, sampler=None
    ) -> None:
        """
        Log a simulation step with data collection.

        Args:
            step: Current step number
            system: System object
            topology: Topology object
            sampler: Sampler object (optional)
        """
        current_time = time.time() - self.start_time

        # an accepted insertion or deletion drops the forces, which the
        # pressure and the wall force need: rebuild them, checking the energy
        periodic = self.recompute_interval > 0 and step % self.recompute_interval == 0
        if system.potential_energy is not None and (periodic or system.forces is None):
            self._recompute_and_report(step, system, topology, quiet=not periodic)

        # Compute energy and pressure with LJ tail corrections (sparse, at logging only)
        e_dict = topology.compute_energy_with_tail(system)
        p_dict = topology.compute_pressure_with_tail(system)
        # Optional wedging pressure (only if external wall potential is present)
        solvation_force = topology.compute_solvation_force(system)
        wall = topology.compute_wall_pressure(system)
        planes = topology.compute_plane_pressure(system)
        if planes is not None:
            wall = {**(wall or {}), **planes}
        energy = e_dict["energy"]
        energy_tail = e_dict["energy_tail"]
        energy_total = e_dict["energy_total"]
        pressure_ideal = p_dict["pressure_ideal"]
        pressure_virial = p_dict["pressure_virial"]
        pressure_tail = p_dict["pressure_tail"]
        pressure_total = p_dict["pressure_total"]

        volume = system.get_volume()
        density = system.get_density()
        mu_id = (
            system.mu_id if getattr(system, "mu_id", None) is not None else float("nan")
        )

        # Calculate total charge
        _, _, _, _, _, charges, _, _ = system.get_active_atoms()
        total_charge = float(np.sum(charges))

        # Acceptance ratios if sampler provided
        acceptance_total = 0.0
        action_ratios = ""
        action_data = {}

        if sampler:
            ratios = sampler.get_acceptance_ratios()
            acceptance_total = ratios.get("total", 0.0)
            action_ratios = ",".join(
                [f"{k}:{v:.3f}" for k, v in ratios.items() if k != "total"]
            )
            action_data = {f"acceptance_{k}": v for k, v in ratios.items()}
            # Auto-detect action keys on first call
            if not self._action_keys:
                self._action_keys = [k for k in ratios.keys() if k != "total"]

        # Write to log file (keep header format unchanged)
        line = (
            f"{step:>10d} {current_time:>10.2f} {system.N_atoms:>8d} "
            f"{energy:>15.6e} {energy_tail:>15.6e} {energy_total:>15.6e} {system.temp:>10.2f} {volume:>12.4f} "
            f"{density:>12.6f} {pressure_ideal:>12.6f} {pressure_virial:>12.6f} {pressure_tail:>12.6f} {pressure_total:>12.6f} {mu_id:>15.6e} {total_charge:>15.6e} {acceptance_total:>12.4f} {action_ratios}"
        )
        if solvation_force is not None:
            line += f" wp={solvation_force:.6e}"
        line += "\n"
        if self._log_handle:
            self._log_handle.write(line)
            self._log_handle.flush()

        # Per-type molecule counts (muVT)
        type_counts: Dict[str, int] = {}
        for tname in self.insertable_type_names:
            type_counts[tname] = system.get_molecule_count_by_type(tname)

        # Streaming CSV: write header lazily, then a single row per call
        if not self._data_header_written:
            base_cols = [
                "step",
                "time_s",
                "n_atoms",
                "n_molecules",
                "energy_pot",
                "energy_tail",
                "energy_total",
                "temperature",
                "volume",
                "density",
                "pressure_ideal",
                "pressure_virial",
                "pressure_tail",
                "pressure_total",
                "mu_id",
                "total_charge",
                "acceptance_total",
            ]
            # Per-type count columns
            for tname in self.insertable_type_names:
                base_cols.append(f"n_{tname}")
            # Include action-specific acceptance columns (if any)
            for k in self._action_keys:
                base_cols.append(f"acceptance_{k}")
            # Include solvation_force column if present in this run
            if solvation_force is not None:
                base_cols.append("solvation_force")
            # Molecular virial split of a fully periodic (bulk) system
            base_cols.extend(k for k in BULK_PRESSURE_COLUMNS if k in p_dict)
            # Contact-theorem pressure on the slit walls, per frame
            if wall is not None:
                base_cols.extend(wall)
            self._data_columns = base_cols
            if self._data_handle:
                self._data_handle.write(",".join(self._data_columns) + "\n")
                self._data_handle.flush()
            self._data_header_written = True

        # Assemble the row mapping
        row_map: Dict[str, Any] = {
            "step": step,
            "time_s": current_time,
            "n_atoms": system.N_atoms,
            "n_molecules": system.N_molecules,
            "energy_pot": energy,
            "energy_tail": energy_tail,
            "energy_total": energy_total,
            "temperature": system.temp,
            "volume": volume,
            "density": density,
            "pressure_ideal": pressure_ideal,
            "pressure_virial": pressure_virial,
            "pressure_tail": pressure_tail,
            "pressure_total": pressure_total,
            "mu_id": mu_id,
            "total_charge": total_charge,
            "acceptance_total": acceptance_total,
        }
        for tname in self.insertable_type_names:
            row_map[f"n_{tname}"] = type_counts.get(tname, 0)
        for k in self._action_keys:
            row_map[f"acceptance_{k}"] = action_data.get(f"acceptance_{k}", 0.0)
        if "solvation_force" in self._data_columns:
            row_map["solvation_force"] = (
                float(solvation_force) if solvation_force is not None else np.nan
            )

        for k in BULK_PRESSURE_COLUMNS:
            if k in self._data_columns:
                row_map[k] = float(p_dict.get(k, np.nan))
        if wall is not None:
            row_map.update(wall)

        # Serialize and write
        if self._data_handle:
            out = []
            for col in self._data_columns:
                v = row_map.get(col)
                if isinstance(v, float):
                    out.append(f"{v:.6e}")
                else:
                    out.append(str(v))
            self._data_handle.write(",".join(out) + "\n")
            self._data_handle.flush()

    def _recompute_and_report(
        self, step: int, system: System, topology: Topology, quiet: bool = False
    ) -> None:
        """Reset the incremental caches from a full pass and log the drift.

        compute_solvation_force reads system.forces, so the wall force is
        compared as well as the energy. On a C_z=0.7 frame both agreed with a
        full pass to round-off (|dE| ~ 1e-11 kJ/mol, f_s to 2e-16 relative)
        after 35,000 steps without a reset.
        """
        e_inc = float(system.potential_energy)
        fs_inc = topology.compute_solvation_force(system) if system.forces is not None else None
        topology.recompute_caches(system)
        e_full = float(system.potential_energy)
        fs_full = topology.compute_solvation_force(system)
        msg = f"full recompute at step {step}: dE = {e_inc - e_full:+.3e}"
        rel = abs(e_inc - e_full) / max(abs(e_full), 1.0)
        if fs_inc is not None and fs_full is not None:
            dfs = fs_inc - fs_full
            msg += f", d(f_s) = {dfs:+.3e}"
            rel = max(rel, abs(dfs) / max(abs(fs_full), 1e-12))
        if rel > 1e-6:
            self.log_warning(msg + f" (relative {rel:.1e} > 1e-6)")
        elif not quiet:
            self.log_info(msg)

    def _save_data_to_csv(self) -> None:
        """Save collected simulation data to CSV file."""
        if not self.simulation_data:
            return

        df = pd.DataFrame(self.simulation_data)
        df.to_csv(self.data_file, index=False)

    def write_xyz(self, system: System, step: int, topology: Topology = None) -> None:
        """
        Write current system configuration to extended XYZ file.

        Args:
            system: System object
            step: Current step number
            topology: Topology object for energy calculation (optional)
        """
        if system.N_atoms == 0:
            return

        positions, _, _, types, names, charges, masses, _ = system.get_active_atoms()

        # Build extxyz header key=value pairs
        # Lattice as 9-vector row-major
        a, b, c = system.box
        lattice = [float(a), 0.0, 0.0, 0.0, float(b), 0.0, 0.0, 0.0, float(c)]
        lattice_str = " ".join(f"{v:.2f}" for v in lattice)

        # pbc as 3-vector of bools
        pbc_vals = ["T" if bool(x) else "F" for x in system.pbc]
        pbc_str = " ".join(pbc_vals)

        # Properties string describing per-atom columns
        properties_str = 'Properties="species:S:1:pos:R:3:charge:R:1:mass:R:1:type:I:1"'

        # Optional energy
        energy_str = (
            f"energy={topology.get_energy(system):.6f}" if topology else "energy=nan"
        )

        # Time and temperature, pressure
        elapsed = time.time() - self.start_time
        temp_str = f"temperature={system.temp:.6f}"
        press_str = (
            f"pressure={system.pressure:.6f}"
            if system.pressure is not None
            else "pressure=nan"
        )
        step_str = f"step={step}"
        time_str = f"time={elapsed:.6f}"
        units_str = (
            f'units_energy="{self.units.energy_label}" units_length="{self.units.length_label}" '
            f'units_temperature="{self.units.temperature_label}" units_pressure="{self.units.pressure_label}"'
        )
        ensemble_str = f'ensemble="{system.ensemble}"'

        # Create a view of positions in [0, L) for PBC axes, leave non-PBC axes unchanged
        pos_out = positions.copy()
        for dim in range(3):
            if system.pbc[dim]:
                L = system.box[dim]
                # numpy.mod maps negatives into [0, L)
                pos_out[:, dim] = np.mod(pos_out[:, dim], L)

        if self._xyz_handle:
            self._xyz_handle.write(f"{system.N_atoms}\n")
            self._xyz_handle.write(
                f'Lattice="{lattice_str}" pbc="{pbc_str}" {properties_str} {energy_str} {temp_str} {press_str} {step_str} {time_str} {units_str} {ensemble_str}\n'
            )

            # Per-atom lines in the order specified by Properties
            for i in range(system.N_atoms):
                species = names[i] if names[i] else "X"
                x, y, z = pos_out[i]
                q = charges[i]
                m = masses[i]
                t = int(types[i])
                self._xyz_handle.write(
                    f"{species} {x:>12.6f} {y:>12.6f} {z:>12.6f} {q:>12.6f} {m:>12.6f} {t}\n"
                )
            self._xyz_handle.flush()

    def log_info(self, message: str) -> None:
        """Log an informational message."""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        if self._log_handle:
            self._log_handle.write(f"# INFO [{timestamp}]: {message}\n")
            self._log_handle.flush()

    def log_warning(self, message: str) -> None:
        """Log a warning message."""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        if self._log_handle:
            self._log_handle.write(f"# WARNING [{timestamp}]: {message}\n")
            self._log_handle.flush()

    def log_error(self, message: str) -> None:
        """Log an error message."""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        if self._log_handle:
            self._log_handle.write(f"# ERROR [{timestamp}]: {message}\n")
            self._log_handle.flush()

    def log_simulation_start(self, system: System, config: dict) -> None:
        """Log simulation startup information."""
        self.log_info("Simulation started")
        self.log_info(f"Ensemble: {system.ensemble}")
        self.log_info(f"Temperature: {system.temp} {self.units.temperature_label}")
        if system.pressure is not None:
            self.log_info(f"Pressure: {system.pressure} {self.units.pressure_label}")
        if system.mu is not None:
            self.log_info(f"Chemical potential: {system.mu} {self.units.energy_label}")
        self.log_info(f"Initial atoms: {system.N_atoms}")
        self.log_info(f"Box dimensions: {system.box} {self.units.length_label}")
        self.log_info(f"PBC: {system.pbc}")
        self.log_info(f"Output directory: {self.output_dir}")

        # Backup configuration
        self.backup_config(config)

    def log_simulation_end(self, system: System, sampler=None) -> None:
        """Log simulation completion information."""
        total_time = time.time() - self.start_time
        self.log_info("Simulation completed")
        self.log_info(f"Final atoms: {system.N_atoms}")
        self.log_info(f"Total time: {total_time:.2f} seconds")

        if sampler:
            self.log_info(f"Total moves: {sampler.n_moves}")
            ratios = sampler.get_acceptance_ratios()
            for action, ratio in ratios.items():
                self.log_info(f"{action} acceptance ratio: {ratio:.4f}")

        # Ensure flush of streaming files
        if self._log_handle:
            try:
                self._log_handle.flush()
            except Exception:
                pass
        if self._xyz_handle:
            try:
                self._xyz_handle.flush()
            except Exception:
                pass
        if getattr(self, "_data_handle", None):
            try:
                self._data_handle.flush()
            except Exception:
                pass

    def get_output_directory(self) -> Path:
        """Get the output directory path."""
        return self.output_dir

    def finalize(self) -> None:
        """Finalize logging and close file handles."""
        try:
            if self._log_handle:
                self._log_handle.close()
        finally:
            self._log_handle = None

        try:
            if self._xyz_handle:
                self._xyz_handle.close()
        finally:
            self._xyz_handle = None

        try:
            if getattr(self, "_data_handle", None):
                self._data_handle.close()
        finally:
            self._data_handle = None

    def __del__(self):
        """Cleanup when logger is destroyed."""
        self.finalize()


# Backward compatibility alias
AdvancedLogger = Logger
