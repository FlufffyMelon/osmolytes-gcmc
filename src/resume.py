"""Continue an existing run in its own directory.

There is no separate checkpoint file: `trajectory.xyz` *is* the checkpoint.
That is deliberate.  A checkpoint format introduced now would only help runs
started after it, and every run that needs more frames has already been
computed -- some of them for a week.  The trajectory holds every position the
run ever had, so the last frame in it is a complete state of the system.

A resume rebuilds System and Topology from the run's own `config_backup.yaml`,
installs that last frame, and appends to the same log, trajectory and CSV, in
the same directory.  Two things have to hold for that to be sound, and both are
checked rather than assumed:

  * the rebuilt system must carry the same atoms in the same order as the frame
    -- `install_frame` compares names and charges and refuses otherwise, so a
    configuration change that reorders atoms cannot silently scramble a run;
  * the trajectory and the CSV must agree on the last step.  A job killed
    mid-write leaves a half-written frame or one extra CSV row, so `prepare`
    trims both back to the last step they agree on and reports what it dropped.

The one piece of state that is *not* restored is the RNG. `Sampler` seeds from
OS entropy, so a resumed segment continues the Markov chain with fresh
randomness from a valid configuration, which is all detailed balance asks for.
"""
from __future__ import annotations

import json
import os
import os.path as osp
import socket
import time
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

# trajectory.xyz is written with six decimals, so a coordinate the run held
# legally inside its slab can be read back sitting exactly on the boundary.
# HardWall's test is strict, and such a frame would have an infinite energy.
XYZ_PRECISION = 5e-7  # nm

LOCK_NAME = ".running.json"
HISTORY_NAME = "resume_history.jsonl"
ORIGINAL_CONFIG = "config_backup_original.yaml"

# A trajectory written more recently than this is taken to belong to a live
# process. Frames are written every few seconds here, so the margin is large.
STALE_SECONDS = 300.0

# How long to wait for that process to stop before calling it a conflict.
WAIT_SECONDS = 1800.0


# ---------------------------------------------------------------------------
#  trajectory
# ---------------------------------------------------------------------------
def _line_offsets(data: bytes, base: int):
    lines = data.split(b"\n")
    offs = []
    o = base
    for ln in lines:
        offs.append(o)
        o += len(ln) + 1
    return lines, offs


def _step_from_comment(comment: bytes) -> Optional[int]:
    text = comment.decode(errors="replace")
    for token in ("step=", "Step="):
        if token in text:
            try:
                return int(float(text.split(token)[1].split()[0].strip('"')))
            except (ValueError, IndexError):
                return None
    return None


def last_complete_frame(path: str):
    """Byte range and step of the last fully written frame.

    Scanned backwards from the end of the file on purpose: these trajectories
    are gigabytes, and a forward scan would read half a billion lines to answer
    a question about the last few hundred kilobytes.
    """
    size = osp.getsize(path)
    if size == 0:
        raise RuntimeError(f"{path} is empty: nothing to resume from")
    want = 4 << 20
    while True:
        base = max(0, size - want)
        with open(path, "rb") as f:
            f.seek(base)
            data = f.read(size - base)
        lines, offs = _line_offsets(data, base)
        first = 1 if base > 0 else 0  # a partial line at the window edge
        starts = [
            i
            for i in range(first, len(lines) - 1)
            if lines[i].strip().isdigit() and b"Lattice=" in lines[i + 1]
        ]
        for i in reversed(starts):
            n = int(lines[i].strip())
            end = i + 2 + n  # index of the first line past the frame
            if end >= len(lines):
                continue  # the frame runs past the window, or is half written
            if any(len(lines[j].split()) < 4 for j in range(i + 2, end)):
                continue  # a torn atom line
            return dict(offset=offs[i], end=offs[end], n_atoms=n,
                        step=_step_from_comment(lines[i + 1]), size=size)
        if base == 0:
            raise RuntimeError(f"{path}: no complete frame found")
        want *= 4


def read_frame(path: str, offset: int) -> dict:
    """Read one frame into arrays, in the file's own atom order."""
    with open(path, "rb") as f:
        f.seek(offset)
        n = int(f.readline().split()[0])
        comment = f.readline()
        names = []
        pos = np.empty((n, 3))
        chg = np.empty(n)
        for i in range(n):
            parts = f.readline().split()
            names.append(parts[0].decode())
            pos[i] = (float(parts[1]), float(parts[2]), float(parts[3]))
            chg[i] = float(parts[4])
    return dict(n=n, names=np.array(names), pos=pos, charges=chg,
                step=_step_from_comment(comment))


# ---------------------------------------------------------------------------
#  CSV
# ---------------------------------------------------------------------------
def _trim_csv(path: str, max_step: int, apply: bool = True):
    """Drop CSV rows past `max_step`; return header, last kept row, count."""
    with open(path, "rb") as f:
        header = f.readline()
        header_end = f.tell()
    columns = header.decode().strip().split(",")
    size = osp.getsize(path)
    want = 1 << 20
    while True:
        base = max(header_end, size - want)
        with open(path, "rb") as f:
            f.seek(base)
            data = f.read(size - base)
        lines, offs = _line_offsets(data, base)
        first = 1 if base > header_end else 0
        keep_end, last_row, dropped = header_end, None, 0
        for i in range(first, len(lines)):
            ln = lines[i]
            if not ln.strip():
                continue
            complete = offs[i] + len(ln) + 1 <= size
            step = None
            if complete:
                try:
                    step = int(float(ln.split(b",")[0]))
                except (ValueError, IndexError):
                    step = None
            if step is not None and step <= max_step:
                last_row, keep_end = ln, offs[i] + len(ln) + 1
            else:
                dropped += 1
        if last_row is not None or base == header_end:
            break
        want *= 4

    if dropped and apply:
        with open(path, "r+b") as f:
            f.truncate(keep_end)

    row = {}
    if last_row is not None:
        vals = last_row.decode().strip().split(",")
        row = dict(zip(columns, vals))
    return columns, row, dropped


# ---------------------------------------------------------------------------
#  liveness
# ---------------------------------------------------------------------------
def _pid_alive(pid: int) -> bool:
    try:
        os.kill(int(pid), 0)
    except (OSError, ValueError):
        return False
    return True


def _wait_until_idle(run_dir: str, stale_seconds: float,
                     wait_seconds: float = WAIT_SECONDS) -> None:
    """Wait for the run to have no other writer, then return.

    Two processes appending to one trajectory interleave frames and destroy
    both runs, so ownership is checked two ways: the lock a resumed run leaves
    behind, and -- because that lock is local to one host and the original runs
    predate it -- the age of `trajectory.xyz`.

    It waits rather than refusing because the normal case is a hand-off, not a
    conflict. `--dependency=afterany:<job>` releases the next job the instant
    the previous batch script exits, which is a second or two after its last
    worker wrote a frame, so a check that refused outright would lose the whole
    run to a race it was meant to protect against -- as it did once, costing
    14 h on the C_z=0.7 p_z=17 run. Waiting is free: the job already holds its
    allocation, and a few minutes against a run of days is nothing.

    A writer that is still going after `wait_seconds` is a real conflict and
    does raise.
    """
    traj = osp.join(run_dir, "trajectory.xyz")
    lock = osp.join(run_dir, LOCK_NAME)
    deadline = time.time() + max(0.0, wait_seconds)
    announced = False

    while True:
        holder = None
        if osp.exists(lock):
            try:
                info = json.load(open(lock))
            except (ValueError, OSError):
                info = {}
            if (info.get("host") == socket.gethostname()
                    and _pid_alive(info.get("pid", -1))):
                holder = (f"pid {info['pid']} on this host holds the run "
                          f"(started {info.get('started')})")

        age = time.time() - osp.getmtime(traj)
        if holder is None and age >= stale_seconds:
            if announced:
                print(f"  the previous writer is gone (trajectory.xyz idle "
                      f"{age:.0f} s); continuing", flush=True)
            return

        left = deadline - time.time()
        if left <= 0:
            detail = holder or (f"trajectory.xyz was written {age:.0f} s ago, "
                                f"less than the {stale_seconds:.0f} s that "
                                f"means idle")
            raise RuntimeError(
                f"{run_dir}: {detail}, after waiting {wait_seconds:.0f} s for it "
                f"to stop. Something else is still running this run. Wait for it, "
                f"or pass experiment.resume_force=true if you know it is dead.")

        if not announced:
            print(f"  another writer is still active ({holder or f'trajectory.xyz touched {age:.0f} s ago'}); "
                  f"waiting up to {left / 60:.0f} min for it to stop", flush=True)
            announced = True
        time.sleep(min(15.0, left))


def _write_lock(run_dir: str) -> str:
    path = osp.join(run_dir, LOCK_NAME)
    with open(path, "w") as f:
        json.dump(dict(pid=os.getpid(), host=socket.gethostname(),
                       slurm_job=os.environ.get("SLURM_JOB_ID"),
                       started=time.strftime("%Y-%m-%dT%H:%M:%S")), f)
    return path


def release_lock(run_dir: str) -> None:
    try:
        os.remove(osp.join(run_dir, LOCK_NAME))
    except OSError:
        pass


# ---------------------------------------------------------------------------
#  the public pieces
# ---------------------------------------------------------------------------
@dataclass
class ResumeState:
    run_dir: str
    step: int
    time_s: float
    columns: List[str]
    frames_before: int
    xyz_dropped_bytes: int
    csv_dropped_rows: int
    row: dict = field(repr=False, default_factory=dict)
    frame: dict = field(repr=False, default_factory=dict)


def find_run_dir(results_dir: str, experiment_name: str) -> str:
    """The single run directory `results_dir/<name>_<timestamp>`.

    The runner appends its own timestamp, so a run is found rather than named.
    Ambiguity is an error: picking the newest of several would quietly continue
    the wrong trajectory.
    """
    import glob

    hits = sorted(glob.glob(osp.join(results_dir, f"{experiment_name}_*")))
    hits = [h for h in hits if osp.isdir(h)]
    if not hits:
        raise FileNotFoundError(
            f"no run directory matching {experiment_name}_* under {results_dir}")
    if len(hits) > 1:
        raise RuntimeError(
            f"{len(hits)} run directories match {experiment_name}_* under "
            f"{results_dir}:\n  " + "\n  ".join(hits) +
            "\nName the one to continue explicitly with experiment.resume=<dir>.")
    return hits[0]


def prepare(run_dir: str, force: bool = False,
            stale_seconds: float = STALE_SECONDS,
            wait_seconds: float = WAIT_SECONDS) -> ResumeState:
    """Make `run_dir` ready to be appended to, and read the state to restart from."""
    run_dir = osp.abspath(run_dir)
    traj = osp.join(run_dir, "trajectory.xyz")
    csv = osp.join(run_dir, "simulation_data.csv")
    for p in (traj, csv, osp.join(run_dir, "config_backup.yaml")):
        if not osp.exists(p):
            raise FileNotFoundError(f"{p} is missing: {run_dir} is not a run directory")

    if not force:
        _wait_until_idle(run_dir, stale_seconds, wait_seconds)

    info = last_complete_frame(traj)
    if info["step"] is None:
        raise RuntimeError(f"{traj}: last frame carries no step= in its comment")

    xyz_dropped = info["size"] - info["end"]
    if xyz_dropped > 0:
        with open(traj, "r+b") as f:
            f.truncate(info["end"])

    columns, row, csv_dropped = _trim_csv(csv, info["step"])
    time_s = float(row.get("time_s", 0.0) or 0.0)

    frame = read_frame(traj, info["offset"])
    if frame["n"] != info["n_atoms"]:
        raise RuntimeError("frame re-read disagrees with the scan")

    _write_lock(run_dir)
    import atexit

    atexit.register(release_lock, run_dir)

    # frame index of the restart point, for the message and the history line
    xyz_interval = None
    try:
        import yaml
        cfg = yaml.safe_load(open(osp.join(run_dir, "config_backup.yaml")))
        xyz_interval = int(cfg.get("logger", {}).get("xyz_interval", 0)) or None
    except Exception:
        pass
    frames_before = info["step"] // xyz_interval if xyz_interval else -1

    return ResumeState(run_dir=run_dir, step=int(info["step"]), time_s=time_s,
                       columns=columns, frames_before=frames_before,
                       xyz_dropped_bytes=int(xyz_dropped),
                       csv_dropped_rows=int(csv_dropped), row=row, frame=frame)


def rebuild_molecules(system, frame: dict, types_cfg: list, type_name_to_id: dict) -> None:
    """muVT: give the system the molecules of `frame` before install_frame.

    Insertions and deletions change the atom list, so the configuration the
    config builds cannot match the frame. The static atoms (the walls) come
    first in both and are kept; every mobile molecule is dropped and the
    frame's are added in its order: a Particle per atom of a Particle type, a
    Dipole per type_plus atom followed by its type_minus and ghost atoms.
    install_frame then checks names and charges and sets the exact positions.
    """
    from .molecule import Dipole, Particle

    particles, dipoles = {}, {}
    for entry in types_cfg:
        if entry.get("Particle") and not entry["Particle"].get("static", False):
            particles[entry["Particle"]["type"]] = entry["Particle"]
        elif entry.get("Dipole"):
            dipoles[entry["Dipole"]["type_plus"]] = entry["Dipole"]

    n_static = int(np.count_nonzero(system.statics[: system.N_atoms]))
    names = np.asarray(frame["names"]).astype(str)
    if not np.all(system.statics[:n_static]) or not np.array_equal(
        np.asarray(system.names[:n_static]).astype(str), names[:n_static]
    ):
        raise RuntimeError("the static atoms of the frame and the rebuilt system differ")
    for mol_id in list(system.molecule_type_names):
        atoms = system.get_molecule_atoms(mol_id)
        if not system.statics[atoms[0]]:
            system.remove_molecule(mol_id)

    pos, box, pbc = frame["pos"], system.box, system.pbc
    i, n = n_static, int(frame["n"])
    while i < n:
        name = names[i]
        if name in particles:
            sp = particles[name]
            mol = Particle(position=pos[i], type_id=type_name_to_id[name], name=name,
                           charge=float(sp.get("charge", 0.0)), mass=float(sp.get("mass", 1.0)),
                           static=False)
            i += 1
        elif name in dipoles:
            sp = dipoles[name]
            d = pos[i] - pos[i + 1]
            d = np.where(pbc, d - box * np.round(d / box), d)
            tg = sp.get("type_ghost", "")
            mol = Dipole(position=pos[i + 1] + 0.5 * d, orientation=d / np.linalg.norm(d),
                         length=float(sp["length"]),
                         type_plus=type_name_to_id[name], type_plus_name=name,
                         type_minus=type_name_to_id[sp["type_minus"]], type_minus_name=sp["type_minus"],
                         type_ghost=type_name_to_id.get(tg), type_ghost_name=tg or None,
                         charge=float(sp.get("charge", 1.0)), mass=float(sp.get("mass", 1.0)),
                         ghost_count=int(sp.get("ghost_count", 0)), static=False)
            i += 2 + int(sp.get("ghost_count", 0))
        else:
            raise RuntimeError(f"atom {i} of the frame ({name}) starts no known molecule")
        system.add_molecule(mol, type_name=name)


def install_frame(system, frame: dict, z_limits=None) -> None:
    """Overwrite the system's positions with a trajectory frame.

    Atoms within the trajectory's write precision of a hard wall are pulled
    back inside it. A genuine excursion is orders of magnitude larger and is
    refused instead, so this cannot absorb a real error.
    """
    n = system.N_atoms
    if frame["n"] != n:
        raise RuntimeError(f"atom count mismatch: xyz={frame['n']} system={n}")
    names = np.asarray(system.names[:n], dtype=object).astype(str)
    if not np.array_equal(names, frame["names"]):
        bad = np.flatnonzero(names != frame["names"])[:5]
        raise RuntimeError(
            f"atom-name order mismatch at {bad}: {names[bad]} vs "
            f"{frame['names'][bad]}. The config does not rebuild the system the "
            f"trajectory was written from.")
    if not np.allclose(system.charges[:n], frame["charges"], atol=1e-9):
        raise RuntimeError("charge mismatch between the frame and the rebuilt system")

    system.positions[:n] = frame["pos"]
    if z_limits is not None:
        z_lo, z_hi = z_limits
        types = np.asarray(system.types[:n])
        z = system.positions[:n, 2]
        clipped = np.clip(z, z_lo[types], z_hi[types])
        moved = np.flatnonzero(clipped != z)
        if moved.size:
            shift = float(np.max(np.abs(clipped[moved] - z[moved])))
            if shift > XYZ_PRECISION:
                raise RuntimeError(
                    f"the frame has {moved.size} atoms outside their slab by up "
                    f"to {shift:.3e} nm, far more than the {XYZ_PRECISION:.0e} nm "
                    f"the xyz write precision can explain")
            print(f"  pulled {moved.size} atom(s) back inside their slab, largest "
                  f"correction {shift:.2e} nm (xyz write precision)", flush=True)
            system.positions[:n, 2] = clipped

    if getattr(system, "ewald_handler", None) is not None:
        system.ewald_handler.update_structure_factors(
            system.positions[:n], system.charges[:n])
    system.potential_energy = None
    system.forces = None


def note_segment(run_dir: str, **fields) -> None:
    """Append one line of provenance per resumed segment."""
    rec = dict(time=time.strftime("%Y-%m-%dT%H:%M:%S"),
               host=socket.gethostname(),
               slurm_job=os.environ.get("SLURM_JOB_ID"), **fields)
    with open(osp.join(run_dir, HISTORY_NAME), "a") as f:
        f.write(json.dumps(rec) + "\n")


def retarget_config(run_dir: str, target_steps: int) -> None:
    """Record the new run length in config_backup.yaml, keeping the original.

    The analysis reads `simulation.n_steps` from that file to decide whether a
    run reached its target, so leaving it at the old value would mark every
    extended run as finished before it is. The file as first written is kept
    beside it.
    """
    import yaml

    src = osp.join(run_dir, "config_backup.yaml")
    keep = osp.join(run_dir, ORIGINAL_CONFIG)
    cfg = yaml.safe_load(open(src))
    if int(cfg.get("simulation", {}).get("n_steps", 0)) >= int(target_steps):
        return
    if not osp.exists(keep):
        with open(keep, "w") as f:
            yaml.dump(cfg, f, default_flow_style=False, indent=2)
    cfg["simulation"]["n_steps"] = int(target_steps)
    with open(src, "w") as f:
        yaml.dump(cfg, f, default_flow_style=False, indent=2)
