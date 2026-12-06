#!/usr/bin/env python3
"""
Monte Carlo simulation runner with OmegaConf configuration management.
"""

import argparse
import sys
import traceback
from pathlib import Path
import time
import numpy as np
import cProfile, pstats

def _get_gpu_memory_usage_mb():
    """Get current GPU memory usage in MB. Returns (used, total_allocated)."""
    try:
        import cupy as cp
        mempool = cp.get_default_memory_pool()
        used_bytes = mempool.used_bytes()
        total_bytes = mempool.total_bytes()
        used_mb = used_bytes / (1024 * 1024)  # Convert to MB
        total_mb = total_bytes / (1024 * 1024)  # Convert to MB
        return used_mb, total_mb
    except:
        return None, None


def _print_memory(label: str):
    """Print GPU memory usage with a label."""
    used_mb, total_mb = _get_gpu_memory_usage_mb()
    if used_mb is not None and total_mb is not None:
        print(f"[GPU_MEMORY] {label}: used={used_mb:.2f} MB, total_allocated={total_mb:.2f} MB")
    else:
        # Fallback to CPU memory info if GPU not available
        try:
            import psutil
            import os
            process = psutil.Process(os.getpid())
            mem_info = process.memory_info()
            mem_mb = mem_info.rss / (1024 * 1024)
            print(f"[CPU_MEMORY] {label}: {mem_mb:.2f} MB")
        except:
            pass


# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from omegaconf import OmegaConf
from src.units import Units
from src.logger import Logger
from src import resume as resume_mod
from src.utils import (
    load_config,
    create_units,
    create_system,
    create_topology,
    create_logger,
    create_sampler,
    setup_initial_configuration,
    _build_z_limits,
)

from tqdm import tqdm


def resolve_resume_dir(cfg):
    """The run directory `experiment.resume` names, or None.

    `auto` finds the single `<results_dir>/<name>_<timestamp>` directory, so
    the same command line that started a run also continues it.
    """
    spec = cfg.get("experiment", {}).get("resume", None)
    if spec is None or spec is False or str(spec).lower() in ("", "none", "null", "false"):
        return None
    if str(spec).lower() in ("auto", "true"):
        return resume_mod.find_run_dir(
            cfg.experiment.get("results_dir", "results"),
            cfg.experiment.get("name", "simulation"),
        )
    return str(spec)


def plan_steps(cfg, state):
    """How many steps this invocation should run.

    `simulation.target_steps` is a *total* run length, so re-running the same
    command on a run that already reached it does nothing. That is what makes
    a resumed job safe to requeue: a job that is preempted and restarted picks
    up where it stopped, and one that already finished exits instead of
    running the whole length a second time.
    """
    target = cfg.simulation.get("target_steps", None)
    done = state.step if state is not None else 0
    if target is None:
        return int(cfg.simulation.get("n_steps", 1000))
    return max(0, int(target) - done)


def run_simulation(cfg):
    """Run Monte Carlo simulation from configuration file."""
    _print_memory("run_simulation START")

    # Claim the run and trim any half-written tail *before* building anything,
    # so two jobs pointed at the same directory fail immediately rather than
    # after twenty minutes of setup.
    run_dir = resolve_resume_dir(cfg)
    state = None
    if run_dir is not None:
        state = resume_mod.prepare(
            run_dir,
            force=bool(cfg.experiment.get("resume_force", False)),
            wait_seconds=float(cfg.experiment.get(
                "resume_wait", resume_mod.WAIT_SECONDS)),
        )
        print(f"Resuming {state.run_dir}")
        print(f"  last complete frame: step {state.step} "
              f"(frame {state.frames_before}), {state.time_s / 3600:.1f} h logged")
        if state.xyz_dropped_bytes or state.csv_dropped_rows:
            print(f"  trimmed a partial tail: {state.xyz_dropped_bytes} bytes of "
                  f"trajectory.xyz, {state.csv_dropped_rows} CSV row(s)")

    # Create components
    units = create_units(cfg)
    _print_memory("After create_units")
    system = create_system(cfg, units)
    _print_memory("After create_system")
    topology = create_topology(cfg, units)
    _print_memory("After create_topology")
    setup_initial_configuration(
        system,
        cfg.get("types", []),
        topology,
        cfg=cfg,
    )
    _print_memory("After setup_initial_configuration")

    if state is not None:
        # Overwrite the freshly placed configuration with the one the run
        # actually stopped at. install_frame refuses unless the rebuilt system
        # has the same atoms in the same order as the frame.
        z_limits = _build_z_limits(cfg, topology.type_name_to_id, float(system.box[2]))
        if system.ensemble == "muVT":
            resume_mod.rebuild_molecules(
                system, state.frame, OmegaConf.to_container(cfg.get("types", []), resolve=True),
                topology.type_name_to_id)
        resume_mod.install_frame(system, state.frame, z_limits)
        _print_memory("After install_frame")

    logger = create_logger(cfg, resume=state)
    sampler = create_sampler(system, topology, cfg, logger, units)
    if state is not None:
        # continue the step numbering, so the log, CSV and trajectory keep one
        # monotonic step axis across segments
        sampler.n_moves = int(state.step)
    _print_memory("After create_sampler")

    # Log simulation start
    config_dict = OmegaConf.to_container(cfg, resolve=True)
    logger.log_simulation_start(system, config_dict)

    # Run simulation
    n_steps = plan_steps(cfg, state)
    if n_steps <= 0:
        print(f"Nothing to do: step {state.step} already reaches "
              f"target_steps={cfg.simulation.get('target_steps')}")
        logger.finalize()
        resume_mod.release_lock(state.run_dir)
        return

    print(f"Running {n_steps} Monte Carlo steps...")
    _print_memory("Before initial energy calculation")

    initial_energy = topology.get_energy(system)
    print(f"Initial energy: {initial_energy:.6f} {units.energy_label}")
    _print_memory("After initial energy calculation")

    if np.isinf(initial_energy):
        raise ValueError("Initial energy is infinite")

    if state is not None:
        # The energy recomputed from the reloaded frame must reproduce the one
        # the run logged for it. This is the end-to-end check that the resumed
        # state really is the state the run stopped in -- it would catch a
        # wrong frame, a reordered system, or an Ewald setup that differs from
        # the one the run used (a segment switched from GPU to CPU, say).
        logged = state.row.get("energy_pot")
        if logged not in (None, ""):
            logged = float(logged)
            scale = max(abs(logged), 1.0)
            rel = abs(initial_energy - logged) / scale
            print(f"  energy of the resumed frame: {logged:.6f} logged, "
                  f"{initial_energy:.6f} recomputed (rel. diff {rel:.2e})")
            if rel > 1e-4:
                raise ValueError(
                    f"the resumed frame recomputes to {initial_energy:.6f} but "
                    f"the run logged {logged:.6f} for step {state.step} "
                    f"(relative difference {rel:.2e}). The rebuilt system is "
                    f"not the one that wrote this trajectory.")
        resume_mod.retarget_config(state.run_dir, state.step + n_steps)
        resume_mod.note_segment(
            state.run_dir, from_step=state.step, n_steps=n_steps,
            to_step=state.step + n_steps, use_gpu=bool(cfg.ewald.get("use_gpu", False)),
            energy_logged=logged, energy_recomputed=float(initial_energy))

    t0 = time.perf_counter()
    try:
        # Progress bar updated 10 times
        steps_remaining = n_steps
        chunks = 10
        chunk_size = max(1, n_steps // chunks)
        bar = None
        if tqdm is not None:
            bar = tqdm(total=n_steps, desc="MC", miniters=1, leave=False)
        for i in range(chunks):
            if steps_remaining <= 0:
                break
            take = chunk_size if i < chunks - 1 else steps_remaining
            _print_memory(f"Before MC chunk {i+1}/{chunks} ({take} steps)")
            sampler.move(take)
            steps_remaining -= take
            _print_memory(f"After MC chunk {i+1}/{chunks} (N_atoms={system.N_atoms}, N_molecules={system.N_molecules})")
            if bar is not None:
                bar.update(take)
        if bar is not None:
            bar.close()

        total_runtime = time.perf_counter() - t0

        # final_energy = topology.get_energy(system)
        final_energy = system.potential_energy
        final_forces = system.forces
        if final_energy is not None:
            print(f"Final energy: {final_energy:.6f} {units.energy_label}")
        else:
            print("Final energy: N/A (cache invalidated)")
        if final_forces is not None and final_forces.ndim == 2:
            print(
                f"Final mean force norm: {np.mean(np.linalg.norm(final_forces, axis=1)):.6f} {units.force_label}"
            )
        print(f"Final number of atoms: {system.N_atoms}")
        print(f"Final number of molecules: {system.N_molecules}")

        # Recompute full energy from scratch for verification
        topology.recompute_caches(system)
        recomputed_energy = system.potential_energy
        recomputed_forces = system.forces

        print(
            f"Final energy (recomputed): {recomputed_energy:.6f} {units.energy_label}"
        )
        if recomputed_forces is not None:
            print(
                f"Final mean force norm (recomputed): {np.mean(np.linalg.norm(recomputed_forces, axis=1)):.6f} {units.force_label}"
            )
        if final_energy is not None:
            print(
                f"Energy delta (cached -> recomputed): {(recomputed_energy - final_energy):.6f} {units.energy_label}"
            )
        if (
            final_forces is not None
            and recomputed_forces is not None
            and final_forces.shape == recomputed_forces.shape
        ):
            print(
                f"Mean force norm delta (cached -> recomputed): {np.mean(np.linalg.norm(recomputed_forces - final_forces, axis=1)):.6f} {units.force_label}"
            )
        logger.log_info(
            f"Final energy (recomputed): {recomputed_energy:.6f} {units.energy_label}; "
            f"delta vs cached: {(recomputed_energy - (final_energy or 0.0)):.6f} {units.energy_label}"
        )

        ratios = sampler.get_acceptance_ratios()
        print("Acceptance ratios:")
        for action, ratio in ratios.items():
            print(f"  {action}: {ratio:.4f}")

        logger.log_simulation_end(system, sampler)
        print(f"Results saved to: {logger.get_output_directory()}")

    except KeyboardInterrupt:
        print("\nSimulation interrupted by user")
        logger.log_warning("Simulation interrupted by user")
        logger.log_simulation_end(system, sampler)

    except Exception as e:
        print(f"\nSimulation failed with error: {e}")
        print("Full traceback:")
        traceback.print_exc()
        logger.log_error(f"Simulation failed: {e}")
        raise

    finally:
        logger.finalize()
        if state is not None:
            resume_mod.release_lock(state.run_dir)

    print("Simulation completed successfully!")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Monte Carlo simulation runner", add_help=True
    )
    parser.add_argument("config", help="Configuration file path")
    # Capture any extra args as dotlist overrides, e.g. --system.size 20 or system.size=20
    parser.add_argument(
        "overrides",
        nargs=argparse.REMAINDER,
        help="Optional overrides as dotlist, e.g. system.size=20 or --system.size 20",
    )

    args = parser.parse_args()

    # Normalize overrides into dotlist format
    overrides = []
    if args.overrides:
        # Accept both --key value and key=value styles
        pending_key = None
        for token in args.overrides:
            if token.startswith("--"):
                pending_key = token[2:]
            elif "=" in token and pending_key is None:
                overrides.append(token)
            elif pending_key is not None:
                overrides.append(f"{pending_key}={token}")
                pending_key = None
        # If odd number and a dangling key remains, ignore

    try:
        print(f"Loading configuration from {args.config}")
        cfg = load_config(args.config, overrides=overrides)

        run_dir = resolve_resume_dir(cfg)
        if run_dir is not None:
            # Rebuild the system from the run's *own* config, not from the
            # config file on the command line. The two should agree, but only
            # the backup is guaranteed to describe the trajectory being
            # continued, and a resume that silently changed the physics would
            # be far worse than one that refuses to start. The command-line
            # overrides are re-applied on top, which is how this segment can
            # still choose target_steps or ewald.use_gpu -- the sweep
            # parameters are interpolated away in the backup, so they cannot
            # be changed here.
            backup = str(Path(run_dir) / "config_backup.yaml")
            print(f"Resume requested: reloading the run's own config {backup}")
            cfg = load_config(backup, overrides=overrides)
            cfg.experiment.resume = str(Path(run_dir).resolve())

        if cfg.get("debug", False):
            cProfile.runctx(
                "run_simulation(cfg)",
                globals(),
                locals(),
                "prof",
            )

            p = pstats.Stats("prof")
            p.sort_stats("tottime").print_stats(20)
        else:
            run_simulation(cfg)

    except Exception as e:
        print(f"Error: {e}")
        print("Full traceback:")
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
