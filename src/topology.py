"""
Topology class for managing force field interactions and calculating energies.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from scipy.special import erfc

from .forces import *
from .system import System
from .units import Units

# Relative compression of the molecular centres for the hard-sphere pressure,
# see Topology.compute_bulk_pressure. 0.005 of a ~0.7 nm centre distance is a
# gap of ~3.5e-3 nm.
BULK_HS_DELTA = 0.005
# Extra CSV columns written by the logger for a fully periodic system
BULK_PRESSURE_COLUMNS = ("pressure_hs", "pressure_hs_d1", "pressure_hs_d2", "pressure_el")
# Virtual displacements of the slit walls for the contact pressure, nm; see
# Topology.compute_wall_pressure. The CSV keeps the raw counts at every delta so
# the extrapolation to delta -> 0 can be redone offline.
WALL_DELTAS = (0.005, 0.01, 0.02, 0.04)
# Distance of the averaging band of the method of planes from each wall, nm:
# beyond the reach of every hard wall and wall-charge core, see
# Topology.compute_plane_pressure.
PLANE_MARGIN = 0.6


class Topology:
    """
    Topology class that defines all interactions between atom types
    and provides methods for energy calculations.
    """

    def __init__(self, units: Units = None):
        """
        Initialize topology.

        Args:
            units: Units system to use
        """
        self.units = units or Units()
        # Dictionary mapping (type_i, type_j) -> list of Force objects
        self.interactions: Dict[Tuple[int, int], List[Force]] = {}
        # One-body forces by type
        self.one_body_forces: Dict[int, List[OneBodyForce]] = {}
        # Mapping from type name to integer id (optional, for configuration convenience)
        self.type_name_to_id: Dict[str, int] = {}
        self.type_id_to_name: Dict[int, str] = {}
        # Per-type properties (e.g., mass, charge)
        self.type_properties: Dict[int, Dict[str, float]] = {}
        # Lookup tables of the vectorised path, see _fast_tables
        self._fast = None

    def register_type(self, type_id: int, name: str) -> None:
        """Register a mapping between a human-readable type name and id."""
        self.type_name_to_id[name] = type_id
        self.type_id_to_name[type_id] = name

    def set_type_properties(self, type_id: int, props: Dict[str, float]) -> None:
        """Set per-type properties such as mass and charge."""
        if type_id not in self.type_id_to_name:
            raise ValueError(f"Unknown type id {type_id} when setting properties")
        self.type_properties[type_id] = dict(props)

    def get_type_property(
        self, type_id: int, key: str, default: Optional[float] = None
    ) -> Optional[float]:
        return self.type_properties.get(type_id, {}).get(key, default)

    def add_interaction(self, type1: int, type2: int, force: Force) -> None:
        """
        Add an interaction between two atom types.
        """
        key = (min(type1, type2), max(type1, type2))
        if key not in self.interactions:
            self.interactions[key] = []
        self.interactions[key].append(force)
        self._fast = None

    def remove_interaction(self, type1: int, type2: int) -> None:
        key = (min(type1, type2), max(type1, type2))
        if key in self.interactions:
            del self.interactions[key]

    def add_one_body_force(self, atom_type: int, force: OneBodyForce) -> None:
        self.one_body_forces.setdefault(atom_type, []).append(force)
        self._fast = None

    def _fast_tables(self):
        """Type-pair tables for _fast_molecule_energy_forces, or False.

        The vectorised path covers the production force field only: pairs of
        HardSphere and EwaldReal, one-body HardWall. Anything else falls back
        to the per-type loop of _molecule_energy_forces.
        """
        if self._fast is not None:
            return self._fast
        n = 1 + max([0] + [max(k) for k in self.interactions] + list(self.one_body_forces)
                    + list(self.type_id_to_name))
        t = dict(
            hs_inter=np.zeros((n, n)), hs_intra=np.zeros((n, n)),
            ew_inter=np.zeros((n, n), bool), ew_intra=np.zeros((n, n), bool),
            wall_lo=np.zeros(n), wall_hi=np.zeros(n),
        )
        for (a, b), flist in self.interactions.items():
            for f in flist:
                if isinstance(f, HardSphere):
                    d = f.r1 + f.r2
                    for key, on in (("hs_inter", True), ("hs_intra", not f.exclude_intermol)):
                        if on:
                            t[key][a, b] = t[key][b, a] = max(t[key][a, b], d)
                elif isinstance(f, EwaldReal):
                    t["ew_inter"][a, b] = t["ew_inter"][b, a] = True
                    if not f.exclude_intermol:
                        t["ew_intra"][a, b] = t["ew_intra"][b, a] = True
                else:
                    self._fast = False
                    return False
        for a, flist in self.one_body_forces.items():
            for f in flist:
                if not isinstance(f, HardWall):
                    self._fast = False
                    return False
                key = "wall_lo" if f.style == "bottom" else "wall_hi"
                t[key][a] = max(t[key][a], f.r_wall)
        self._fast = t
        return t

    def _fast_molecule_energy_forces(self, indices, system, new_positions=None, exclude_indices=None):
        """_molecule_energy_forces for HardSphere + EwaldReal + HardWall, vectorised.

        Same terms, same conventions: pairs of the molecule with every atom
        outside `indices` and `exclude_indices` (all forces), pairs inside the
        molecule (forces without exclude_intermol), one-body walls. Returns the
        energy and the short-range forces, (capacity, 3).
        """
        t = self._fast
        n = system.N_atoms
        idx = np.asarray(indices, dtype=int)
        pos_all = system.positions[:n]
        q_all = system.charges[:n]
        ty_all = system.types[:n]
        P = pos_all[idx] if new_positions is None else np.asarray(new_positions, dtype=np.float64).reshape(-1, 3)
        ti, qi = ty_all[idx], q_all[idx]
        forces = np.zeros((system.capacity, 3))
        inf = (np.inf, np.zeros((system.capacity, 3)))

        z = P[:, 2]
        if np.any(np.maximum(z, 1e-12) < t["wall_lo"][ti]) or np.any(
            np.maximum(system.box[2] - z, 1e-12) < t["wall_hi"][ti]
        ):
            return inf

        eh = system.ewald_handler
        if eh is not None:
            sa, lB, rc2 = np.sqrt(eh.alpha), eh.lB_star, eh.real_cut ** 2

        def pairs(dr, r2, hs, ew, qq):
            """Energy and force on the first atom of each pair, r = r_2 - r_1."""
            if np.any(r2 < hs * hs):
                return np.inf, None
            sel = ew & (r2 > 1e-24) & (r2 <= rc2) & (qq != 0.0) if eh is not None else None
            fij = np.zeros(dr.shape)
            if sel is None or not np.any(sel):
                return 0.0, fij
            r2s = r2[sel]
            r = np.sqrt(r2s)
            e = erfc(sa * r)
            qs = qq[sel]
            bracket = e / r + (2.0 * sa / np.sqrt(np.pi)) * np.exp(-eh.alpha * r2s)
            fij[sel] = -(lB * qs * bracket / r2s)[:, None] * dr[sel]
            return lB * float(np.sum(qs * e / r)), fij

        # Pairs with every atom; the molecule's own atoms (and exclude_indices)
        # are switched off through hs = 0, ew = False instead of being gathered
        # out, which would copy the whole system on every call.
        dr = pos_all[np.newaxis, :, :] - P[:, np.newaxis, :]
        pbc = system.pbc
        if pbc.all():
            dr -= system.box * np.round(dr * system.inv_box)
        else:
            dr[..., pbc] -= system.box[pbc] * np.round(dr[..., pbc] * system.inv_box[pbc])
        r2 = np.einsum("mjk,mjk->mj", dr, dr)
        hs = t["hs_inter"][ti][:, ty_all]
        ew = t["ew_inter"][ti][:, ty_all]
        off = idx if exclude_indices is None else np.union1d(idx, exclude_indices).astype(int)
        hs[:, off] = 0.0
        ew[:, off] = False
        energy, fij = pairs(dr, r2, hs, ew, qi[:, None] * q_all[None, :])
        if np.isinf(energy):
            return inf
        forces[idx] += fij.sum(axis=1)
        forces[:n] -= fij.sum(axis=0)

        m = len(idx)
        if m > 1:
            a, b = np.triu_indices(m, 1)
            d = P[b] - P[a]
            d[:, pbc] -= system.box[pbc] * np.round(d[:, pbc] * system.inv_box[pbc])
            e2, f2 = pairs(d, np.einsum("ij,ij->i", d, d), t["hs_intra"][ti[a], ti[b]],
                           t["ew_intra"][ti[a], ti[b]], qi[a] * qi[b])
            if np.isinf(e2):
                return inf
            energy += e2
            np.add.at(forces, idx[a], f2)
            np.add.at(forces, idx[b], -f2)
        return energy, forces

    def get_interactions(self, type1: int, type2: int) -> List[Force]:
        key = (min(type1, type2), max(type1, type2))
        return self.interactions.get(key, [])

    def _single_pair_energy_forces(
        self,
        idx: int,
        position: np.ndarray,
        atom_type: int,
        charge: float,
        system: System,
        indices: Optional[np.ndarray] = None,
        intermol: bool = False,
    ) -> Tuple[float, np.ndarray]:
        """
        Calculate only PAIR energy, net force on the particle, and virial contributions
        for one particle interacting with other particles (excluding indices as requested).

        Returns:
            Tuple of (energy_scalar, force_on_i, virial_scalar) where:
            - energy_scalar: float of the sum of pair energies to neighbors considered
            - force_on_i: (3,) net force on the particle from considered neighbors
            - virial_scalar: float of the sum of the pair virial contributions sum_j r_ij · F_ij
        """
        positions, forces, _, types, _, charges, _, _ = system.get_active_atoms()
        if system.N_atoms == 0:
            return 0.0, np.zeros(3)

        N_atoms = system.N_atoms
        mask_valid: np.ndarray

        if indices is not None:
            indices_arr = np.atleast_1d(indices).astype(int, copy=False).ravel()
            if np.any(indices_arr < 0) or np.any(indices_arr >= N_atoms):
                raise IndexError("indices contain out-of-range atom ids")
            if intermol:
                mask_valid = np.zeros(N_atoms, dtype=bool)
                mask_valid[indices_arr] = True
            else:
                mask_valid = np.ones(N_atoms, dtype=bool)
                mask_valid[indices_arr] = False
        else:
            if intermol:
                raise ValueError(
                    "exclude_indices must be provided, when intermol is True"
                )
            mask_valid = np.ones(N_atoms, dtype=bool)

        # Valid atoms
        pos_j = positions[mask_valid]
        types_j = types[mask_valid].astype(int, copy=False)
        charges_j = charges[mask_valid]
        n_valid = len(pos_j)

        if n_valid == 0:
            return 0.0, np.zeros((system.capacity, 3), dtype=positions.dtype)

        # MIC distance vectors to all others for valid atoms
        dr_ij = pos_j - position[np.newaxis, :]
        dr_ij = np.where(
            system.pbc[np.newaxis, :],
            dr_ij
            - system.box[np.newaxis, :]
            * np.round(dr_ij * system.inv_box[np.newaxis, :]),
            dr_ij,
        )

        # Initialize outputs
        energy_scalar = 0.0
        # Only allocate forces_i for capacity (needed for indexing), but we'll only modify specific indices
        forces_i = np.zeros((system.capacity, 3), dtype=positions.dtype)

        # Process pairwise interactions
        # Use np.unique with return_inverse=False for better performance
        unique_types = np.unique(types_j)
        # Indices of valid atoms in the full system arrays (compute once)
        idx_valid = np.where(mask_valid)[0]
        t1 = int(atom_type)
        for t2 in unique_types:
            forces = self.get_interactions(t1, int(t2))
            if not forces:
                continue

            # Mask for this neighbor type (within valid atoms)
            mask_t = types_j == t2
            if not np.any(mask_t):
                continue
            dr_ij_t = dr_ij[mask_t]
            charges_t = charges_j[mask_t]
            # Map mask_t (over valid atoms) back to global indices
            global_indices_t = idx_valid[mask_t]

            for f in forces:
                if intermol and getattr(f, "exclude_intermol", None) is None:
                    raise ValueError(
                        f"Force {f} does not have exclude_intermol attribute and flag intermol is True"
                    )

                if intermol and f.exclude_intermol:
                    continue

                energy, forces_matrix = f(
                    position[np.newaxis, :],
                    dr_ij_t,
                    float(charge),
                    float(charges_t[0]),
                    system,
                )
                if np.isinf(energy):
                    return np.inf, np.zeros((system.capacity, 3), dtype=positions.dtype)

                energy_scalar += energy
                # virial_scalar += np.sum(forces_matrix[: dr_ij_t.shape[0], :] * dr_ij_t)
                # Force on i atom
                forces_i[idx] += np.sum(forces_matrix, axis=0)
                # Force on all j atoms following third Newton's law
                # Use pre-computed global indices
                forces_i[global_indices_t, :] += -forces_matrix

        return energy_scalar, forces_i

    def _single_one_body_energy_forces(
        self,
        idx: int,
        position: np.ndarray,
        atom_type: int,
        charge: float,
        system: System,
    ) -> Tuple[float, np.ndarray]:
        """
        Calculate ONE-BODY energy, net force for a single particle.
        Returns (energy_scalar, force_vector).
        """
        positions, _, _, _, _, _, _, _ = system.get_active_atoms()
        energy_scalar = 0.0
        # force_vec = np.zeros(3)
        # Size from capacity to match other force arrays
        force_matrix = np.zeros((system.capacity, 3), dtype=positions.dtype)

        t_i = int(atom_type)
        for ob in self.one_body_forces.get(t_i, []):
            energy, forces = ob(position, t_i, float(charge), system=system)
            if np.isinf(energy):
                return np.inf, np.zeros((system.capacity, 3), dtype=positions.dtype)

            energy_scalar += energy
            force_matrix[idx, :] += np.sum(forces, axis=0)

        return energy_scalar, force_matrix

    def _molecule_energy_forces(
        self,
        indices: Optional[np.ndarray],
        types: np.ndarray,
        charges: np.ndarray,
        system: System,
        new_positions: np.ndarray = None,
        exclude_indices: Optional[np.ndarray] = None,
    ) -> Tuple[float, np.ndarray]:
        """
        Wrapper that combines pair and one-body contributions for a single particle.

        Returns:
            (energy_scalar, force_on_i, virial_scalar)
        """
        if self._fast_tables():
            return self._fast_molecule_energy_forces(
                indices, system, new_positions=new_positions, exclude_indices=exclude_indices
            )
        positions_all, _, molecule_ids, types, _, charges, _, _ = system.get_active_atoms()

        energy_scalar = 0.0
        # Initialize with capacity size to match force arrays from helper methods
        forces_on_mol = np.zeros((system.capacity, 3), dtype=positions_all.dtype)
        # virial_scalar = 0.0

        pair_scalar = 0.0
        intermol_scalar = 0.0
        one_scalar = 0.0

        # Temporary set new positions
        old_positions = system.positions[indices, :].copy()

        if new_positions is None:
            positions = system.positions[indices, :]
        else:
            system.positions[indices, :] = new_positions
            positions = new_positions.copy()

        if exclude_indices is not None:
            exclude_indices = np.union1d(exclude_indices, indices)
        else:
            exclude_indices = indices

        for i, idx in enumerate(indices):
            # Calculate intramol energy and forces for each atom in the molecule
            # pair_e, pair_force, pair_w = self._single_pair_energy_forces(
            pair_e, pair_forces = self._single_pair_energy_forces(
                idx,
                positions[i],
                types[idx],
                charges[idx],
                system,
                indices=exclude_indices,
                intermol=False,
            )

            # Calculate intermol energy and forces
            # intermol_e, intermol_force, intermol_w = (
            intermol_e, intermol_forces = self._single_pair_energy_forces(
                idx,
                positions[i],
                types[idx],
                charges[idx],
                system,
                indices=indices[i + 1 :],
                intermol=True,
            )

            one_e, one_forces = self._single_one_body_energy_forces(
                idx, positions[i], types[idx], charges[idx], system
            )

            # pair_scalar += pair_e
            # intermol_scalar += intermol_e
            # one_scalar += one_e

            energy_scalar += pair_e + intermol_e + one_e
            forces_on_mol += pair_forces + intermol_forces + one_forces
            # virial_scalar += pair_w + intermol_w

            if np.isinf(energy_scalar):
                if new_positions is not None:
                    system.positions[indices, :] = old_positions

                return np.inf, np.zeros((system.capacity, 3), dtype=positions_all.dtype)

        if new_positions is not None:
            system.positions[indices, :] = old_positions

        return energy_scalar, forces_on_mol

    def recompute_caches(self, system: System) -> None:
        """Cache the total potential energy and the SHORT-RANGE forces.

        system.forces holds the real-space pair and one-body forces only, which
        a move changes for O(N) atoms at O(N) cost. The k-space and slab-dipole
        forces change on every atom with every move, so they are not carried
        along but computed when needed: use get_forces() for the total.
        """
        energy, forces = self._total_molecule_energy_forces(system)
        if not np.isinf(energy):
            energy += self._long_range_energy_forces(system)[0]
        system.potential_energy = energy
        system.forces = forces

    def _long_range_energy_forces(self, system: System):
        """k-space + slab dipole correction: energy and (capacity, 3) forces."""
        forces = np.zeros((system.capacity, 3))
        eh = system.ewald_handler
        if not eh:
            return 0.0, forces
        positions, _, _, _, _, charges, _, _ = system.get_active_atoms()
        n = system.N_atoms
        e_k, f_k = eh.compute_total_kspace_energy_forces(n)
        e_d, f_d = eh.compute_dipole_correction_energy_forces(positions, charges, system.get_volume())
        forces[:n] += np.asarray(f_k)[:n] + f_d[:n]
        return e_k + e_d, forces

    def get_forces(self, system: System) -> np.ndarray:
        """Total forces (capacity, 3): cached short-range + long-range now."""
        if system.potential_energy is None or system.forces is None:
            self.recompute_caches(system)
        return system.forces + self._long_range_energy_forces(system)[1]

    def _total_molecule_energy_forces(
        self, system: System, molecule_indices: Optional[np.ndarray] = None
    ) -> Tuple[float, np.ndarray]:
        """
        Total energy and virial using j > i optimization.
        Returns (energy_total, forces_total).
        """
        if system.N_atoms <= 1:
            return 0.0, np.zeros((system.N_atoms, 3))

        _, forces, molecule_ids, types, _, charges, _, _ = system.get_active_atoms()
        energy_total = 0.0
        # Initialize forces_total with capacity size to match _molecule_energy_forces output
        forces_total = np.zeros((system.capacity, 3), dtype=forces.dtype if forces is not None else np.float64)

        if molecule_indices is None:
            molecule_indices = np.unique(molecule_ids)

        for mol_idx in molecule_indices:
            indices = np.argwhere(molecule_ids == mol_idx).flatten()
            exclude_indices = np.argwhere(molecule_ids < mol_idx).flatten()
            # energy, _, virial = self._molecule_energy_forces(
            energy, forces = self._molecule_energy_forces(
                indices,
                types[indices],
                charges[indices],
                system,
                exclude_indices=exclude_indices,
            )

            if np.isinf(energy):
                return np.inf, np.zeros((system.capacity, 3), dtype=forces.dtype)

            energy_total += energy
            forces_total += forces
            # virial_total += virial

        return energy_total, forces_total

    def compute_energy_forces(self, system: System) -> Tuple[float, np.ndarray]:
        """Compute total potential energy and virial using split pair/one-body paths."""
        energy, forces = self._total_molecule_energy_forces(system)

        if np.isinf(energy):
            return np.inf, np.zeros((system.capacity, 3), dtype=forces.dtype)

        # Add Ewald k-space, self-energy, and dipole correction contributions if enabled
        positions, _, _, _, _, charges, _, _ = system.get_active_atoms()
        ewald_energy = 0.0
        ewald_forces = np.zeros_like(forces)
        if system.ewald_handler:
            # K-space contribution
            kspace_energy, kspace_forces = (
                system.ewald_handler.compute_total_kspace_energy_forces(system.N_atoms)
            )

            # Self-energy correction
            # self_energy = system.ewald_handler.compute_total_self_energy(charges)
            # self_energy = 0.0

            # Dipole correction for slab geometry
            dipole_energy, dipole_forces = (
                system.ewald_handler.compute_dipole_correction_energy_forces(
                    positions, charges, system.get_volume()
                )
            )

            # Pad Ewald forces to capacity size before adding
            # kspace_forces and dipole_forces have shape (N_atoms, 3)
            # ewald_forces has shape (capacity, 3)
            if kspace_forces.shape[0] < system.capacity:
                padded_kspace = np.zeros((system.capacity, 3), dtype=kspace_forces.dtype)
                padded_kspace[:kspace_forces.shape[0]] = kspace_forces
                kspace_forces = padded_kspace
            if dipole_forces.shape[0] < system.capacity:
                padded_dipole = np.zeros((system.capacity, 3), dtype=dipole_forces.dtype)
                padded_dipole[:dipole_forces.shape[0]] = dipole_forces
                dipole_forces = padded_dipole

            ewald_energy += kspace_energy + dipole_energy
            ewald_forces += kspace_forces + dipole_forces

        return energy + ewald_energy, forces + ewald_forces

    def get_energy(self, system: System) -> float:
        if system.potential_energy is None:
            self.recompute_caches(system)
        return float(system.potential_energy or 0.0)

    def get_energy_difference_translation(
        self, atom_indices: np.ndarray, new_positions: np.ndarray, system: System
    ) -> float:
        if len(atom_indices) == 0:
            return 0.0, 0.0, 0.0, 0.0
        positions, forces, molecule_ids, types, names, charges, masses, statics = (
            system.get_active_atoms()
        )
        old_positions = positions[atom_indices, :].copy()

        # Energy with new position first: most rejected moves are overlaps
        energy_after, forces_after = self._molecule_energy_forces(
            atom_indices,
            types[atom_indices],
            charges[atom_indices],
            system,
            new_positions=new_positions,
        )
        if np.isinf(energy_after):
            return np.inf, None, None, None

        # Energy with old position
        energy_before, forces_before = self._molecule_energy_forces(
            atom_indices,
            types[atom_indices],
            charges[atom_indices],
            system,
            new_positions=old_positions,
        )

        if np.isinf(energy_before):
            return np.inf, None, None, None

        delta_energy = energy_after - energy_before
        # delta_virial = virial_after - virial_before
        delta_forces = forces_after - forces_before

        delta_S_c, delta_S_s = 0.0, 0.0

        # Long range: energy only. delta_forces stays short-range, matching
        # what recompute_caches stores in system.forces.
        eh = system.ewald_handler
        if eh:
            dU_k, delta_S_c, delta_S_s = eh.delta_kspace_energy(
                old_positions, new_positions, charges[atom_indices]
            )
            delta_energy += dU_k + eh.delta_dipole_correction_energy(
                positions, charges, atom_indices, new_positions, system.get_volume()
            )

        return delta_energy, delta_forces, delta_S_c, delta_S_s

    def get_energy_insertion(
        self,
        atom_indices: np.ndarray,
        system: System,
    ):
        """
        Compute energy change for inserting a molecule whose atoms have already
        been temporarily appended to the system arrays at ``atom_indices``.

        The Ewald structure factors have **not** been updated yet – they still
        describe the old system, which is exactly what the delta formula needs.

        Returns:
            (delta_energy, new_Sc, new_Ss)
            * delta_energy – total energy change (real + kspace + dipole)
            * new_Sc, new_Ss – (K, M) structure factor columns to append after
              acceptance (None when Ewald is disabled).
            * sr_forces – short-range forces the molecule exerts and feels,
              (capacity, 3), to add to system.forces after acceptance.
        """
        positions, _, _, types, _, charges, _, _ = system.get_active_atoms()
        mol_charges = charges[atom_indices]
        mol_positions = positions[atom_indices]

        # 1) Real-space pair + intramolecular + one-body
        delta_energy, sr_forces = self._molecule_energy_forces(
            atom_indices,
            types[atom_indices],
            mol_charges,
            system,
        )

        if np.isinf(delta_energy):
            return np.inf, None, None, None

        new_Sc, new_Ss = None, None

        if system.ewald_handler:
            # 2) K-space delta (using OLD structure factor sums)
            # n_atoms before insertion (molecule is already temporarily added)
            n_atoms_before = system.N_atoms - len(atom_indices)
            dU_k, new_Sc, new_Ss = (
                system.ewald_handler.delta_kspace_energy_insertion(
                    mol_positions, mol_charges, n_atoms_before
                )
            )
            delta_energy += dU_k

            # 3) Dipole correction delta
            if system.ewald_handler.dipole_correction:
                # "After": all current atoms (includes new ones)
                e_after, _ = (
                    system.ewald_handler.compute_dipole_correction_energy_forces(
                        positions, charges, system.get_volume()
                    )
                )
                # "Before": without the new atoms
                old_mask = np.ones(system.N_atoms, dtype=bool)
                old_mask[atom_indices] = False
                e_before, _ = (
                    system.ewald_handler.compute_dipole_correction_energy_forces(
                        positions[old_mask], charges[old_mask], system.get_volume()
                    )
                )
                delta_energy += e_after - e_before

        return delta_energy, new_Sc, new_Ss, sr_forces

    def insertion_energy_offset(self, atom_indices: np.ndarray, system: System) -> float:
        """What an insertion dU carries besides the interaction with the rest.

        The cached energy has no Ewald self term, so every inserted charge
        brings lB* sqrt(alpha/pi) q^2 with it, and a molecule brings its own
        intramolecular Coulomb energy, a constant for a rigid one. Both would
        shift mu by a constant; subtracting them makes mu the chemical potential
        of a reservoir of isolated molecules, mu = kT ln(rho Lambda^3) + mu_ex.
        """
        eh = system.ewald_handler
        if eh is None:
            return 0.0
        idx = np.asarray(atom_indices, dtype=int)
        q = system.charges[idx]
        offset = eh.lB_star * np.sqrt(eh.alpha / np.pi) * float(np.sum(q * q))
        mol = system.molecule_ids[idx]
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                if mol[a] != mol[b] or q[a] == 0.0 or q[b] == 0.0:
                    continue
                d = system.positions[idx[b]] - system.positions[idx[a]]
                d = np.where(system.pbc, d - system.box * np.round(d * system.inv_box), d)
                offset += eh.lB_star * q[a] * q[b] / float(np.linalg.norm(d))
        return offset

    def get_energy_deletion(
        self,
        atom_indices: np.ndarray,
        system: System,
    ) -> float:
        """
        Compute energy change for removing a molecule at ``atom_indices``.

        The molecule is **still present** in the system arrays when this method
        is called.

        Returns:
            (delta_energy, sr_forces) – the (negative) energy change upon
            removal, and the short-range forces of the molecule's pairs, to
            subtract from system.forces after acceptance.
        """
        positions, _, _, types, _, charges, _, _ = system.get_active_atoms()
        mol_charges = charges[atom_indices]

        # 1) Real-space pair + intramolecular + one-body interaction with rest
        e_mol, sr_forces = self._molecule_energy_forces(
            atom_indices,
            types[atom_indices],
            mol_charges,
            system,
        )

        if np.isinf(e_mol):
            # Should not normally happen for deletion
            return -np.inf, None

        # Removing the molecule removes its interaction energy
        delta_energy = -e_mol

        if system.ewald_handler:
            # 2) K-space delta (removing columns from structure factors)
            # n_atoms before deletion (molecule is still present)
            delta_energy += system.ewald_handler.delta_kspace_energy_deletion(
                atom_indices, system.N_atoms
            )

            # 3) Dipole correction delta
            if system.ewald_handler.dipole_correction:
                # "Before" (current, with molecule)
                e_before, _ = (
                    system.ewald_handler.compute_dipole_correction_energy_forces(
                        positions, charges, system.get_volume()
                    )
                )
                # "After" (without molecule)
                keep_mask = np.ones(system.N_atoms, dtype=bool)
                keep_mask[atom_indices] = False
                e_after, _ = (
                    system.ewald_handler.compute_dipole_correction_energy_forces(
                        positions[keep_mask],
                        charges[keep_mask],
                        system.get_volume(),
                    )
                )
                delta_energy += e_after - e_before

        return delta_energy, sr_forces

    def compute_energy_with_tail(self, system: System) -> Dict[str, float]:
        if system.potential_energy is None:
            self.recompute_caches(system)
        density = system.get_density()
        rc = self._get_lj_cutoff()
        energy_tail = 0.0
        if rc is not None and density > 0:
            inv_rc3 = (1.0 / rc) ** 3
            inv_rc9 = inv_rc3**3
            energy_tail = (
                (8.0 / 3.0) * np.pi * density * ((1.0 / 3.0) * inv_rc9 - inv_rc3)
            )

        return {
            "energy": float(system.potential_energy or 0.0),
            "energy_tail": energy_tail,
            "energy_total": float(system.potential_energy or 0.0) + energy_tail,
        }

    def compute_pressure_with_tail(self, system: System) -> Dict[str, float]:
        # No path sets system.virial (the virial accumulation is commented out),
        # so this used to call recompute_caches() on every log: a full energy and
        # force pass, ~95 % of the wall clock of an H=3 run, for a pair virial
        # that still came out 0. The pair-virial term is 0 until a virial exists;
        # Logger.log_step does the periodic full recompute, as a drift check.
        volume = system.get_volume()
        density = system.get_density()
        kbT = self._kbT(system)

        # Ideal pressure
        pressure_ideal = density * kbT

        # Fully periodic hard-sphere + Ewald systems (bulk) get the real
        # molecular virial; slit runs keep the old 0 so their logs are unchanged.
        bulk = self.compute_bulk_pressure(system)
        if bulk is not None:
            return {
                "pressure_ideal": pressure_ideal,
                "pressure_virial": bulk["pressure_hs"] + bulk["pressure_el"],
                "pressure_tail": 0.0,
                "pressure_total": bulk["pressure_total"],
                **{k: bulk[k] for k in BULK_PRESSURE_COLUMNS},
            }

        # Pair virial pressure
        pressure_pair_virial = (
            (float(system.virial or 0.0) / (3.0 * volume))
            if system.N_atoms > 1
            else 0.0
        )

        # Ewald virial pressure
        pressure_ewald_virial = 0.0
        # if system.ewald_handler:
        # pressure_ewald_virial = system.ewald_handler.compute_pressure_virial(
        #     system.get_volume()
        # )

        # Total pressure
        pressure = pressure_ideal + pressure_pair_virial + pressure_ewald_virial

        # Tail correction for LJ potential
        rc_lj = None
        for key, flist in self.interactions.items():
            for f in flist:
                if isinstance(f, LennardJones):
                    rc_lj = float(f.cutoff)
                    break
            if rc_lj is not None:
                break

        pressure_lj_tail = 0.0
        if rc_lj is not None and density > 0:
            inv_rc3 = (1.0 / rc_lj) ** 3
            inv_rc9 = inv_rc3**3
            pressure_lj_tail = (
                (16.0 / 3.0) * np.pi * (density**2) * ((2.0 / 3.0) * inv_rc9 - inv_rc3)
            )

        return {
            "pressure_ideal": pressure_ideal,
            "pressure_virial": pressure_pair_virial + pressure_ewald_virial,
            "pressure_tail": pressure_lj_tail,
            "pressure_total": pressure + pressure_lj_tail,
        }

    def _kbT(self, system: System) -> float:
        if self.units.system_name == "lj":
            return 1.0 * system.temp
        return 8.314462618e-3 * system.temp

    def compute_bulk_pressure(self, system: System) -> Optional[Dict[str, float]]:
        """Pressure of a fully periodic fluid of rigid molecules, hard spheres + Ewald.

            P = N_mol kT / V + P_hs + P_el

        Both excess terms are the response to scaling the molecular centres
        R_I with the box while every molecule keeps its shape, which is what a
        volume change does to a rigid molecule (an atomic virial would count
        the intramolecular Ip-Im force as pressure).

        P_el: Coulomb energy under Ewald is homogeneous of degree -1 in
        (positions, box), so

            3 V P_el = U_el - sum_a F_a . (r_a - R_I).

        U_el must be the whole Ewald energy, real + k + self. The cached
        potential energy has no self term (a constant during MC), so it is
        added here. The intramolecular pair drops out: its energy and its
        F . (r_a - R_I) are equal.

        P_hs: the probability that compressing the centres by a relative
        delta creates an overlap. A pair of sites on different molecules
        with gap r - sigma overlaps when gap < delta * s, s = r_hat . R_IJ, so

            P_hs = kT <N_ov(delta)> / (3 V delta),  delta -> 0.

        The per-frame count is taken at delta and 2 delta and extrapolated
        linearly, P_hs = 2 P(delta) - P(2 delta); both are returned so the
        extrapolation can be checked against the averages.

        Returns None unless every axis is periodic, the Ewald sum is plain
        tin-foil 3D (no slab correction, z_scale_factor 1) and the only
        interactions are HardSphere and EwaldReal: the formulas above hold for
        nothing else. Units are those of pressure_ideal (kJ/mol/nm^3 in
        standard units, 1.66054 MPa).
        """
        if system.N_atoms == 0 or not np.all(system.pbc):
            return None
        eh = system.ewald_handler
        if eh is not None and (eh.dipole_correction or eh.z_scale_factor != 1.0):
            return None
        if any(self.one_body_forces.values()):
            return None
        for flist in self.interactions.values():
            for f in flist:
                if not isinstance(f, (HardSphere, EwaldReal)):
                    return None

        kbT = self._kbT(system)
        volume = system.get_volume()
        n = system.N_atoms
        box = system.box
        pos = system.positions[:n]
        mol = system.molecule_ids[:n]
        types = system.types[:n].astype(int)

        # r_a - R_I on the unwrapped molecule, R_I its centroid (the point the
        # sampler rotates about)
        _, first, inv = np.unique(mol, return_index=True, return_inverse=True)
        d = pos - pos[first][inv]
        d -= box * np.round(d / box)
        centre = np.zeros((first.size, 3))
        np.add.at(centre, inv, d)
        centre /= np.bincount(inv)[:, None]
        d -= centre[inv]

        p_el = 0.0
        if eh is not None:
            if system.potential_energy is None or system.forces is None:
                self.recompute_caches(system)
            q = system.charges[:n]
            u_self = -eh.lB_star * np.sqrt(eh.alpha / np.pi) * float(np.sum(q * q))
            forces = self.get_forces(system)
            u_el = float(system.potential_energy) + u_self
            w_intra = float(np.sum(forces[:n] * d))
            p_el = (u_el - w_intra) / (3.0 * volume)

        p_d = self._hs_compression_pressure(system, pos, mol, types, d, kbT)
        p_hs = 2.0 * p_d[0] - p_d[1]
        p_id = system.N_molecules * kbT / volume
        return {
            "pressure_ideal": p_id,
            "pressure_hs": p_hs,
            "pressure_hs_d1": p_d[0],
            "pressure_hs_d2": p_d[1],
            "pressure_el": p_el,
            "pressure_total": p_id + p_hs + p_el,
        }

    def _hs_compression_pressure(self, system, pos, mol, types, d, kbT):
        """kT N_ov(delta) / (3 V delta) at BULK_HS_DELTA and 2 BULK_HS_DELTA."""
        from scipy.spatial import cKDTree

        n_types = 1 + max(int(types.max()), max(max(k) for k in self.interactions))
        sigma = np.full((n_types, n_types), np.nan)
        for (t1, t2), flist in self.interactions.items():
            for f in flist:
                if isinstance(f, HardSphere):
                    s = f.r1 + f.r2
                    if np.isnan(sigma[t1, t2]) or s > sigma[t1, t2]:
                        sigma[t1, t2] = sigma[t2, t1] = s
        deltas = (BULK_HS_DELTA, 2.0 * BULK_HS_DELTA)
        if np.all(np.isnan(sigma)):
            return (0.0, 0.0)

        box = system.box
        sig_max = float(np.nanmax(sigma))
        d_max = float(np.max(np.linalg.norm(d, axis=1)))
        # s <= |R_IJ| <= r + 2 d_max, and only r < sigma (1 + delta) + ... matters
        r_search = sig_max + deltas[1] * (sig_max + 2.0 * d_max) + 1e-6

        wrapped = np.mod(pos, box)
        wrapped = np.where(wrapped >= box, 0.0, wrapped)
        pairs = cKDTree(wrapped, boxsize=box).query_pairs(r_search, output_type="ndarray")
        if pairs.size == 0:
            return (0.0, 0.0)
        i, j = pairs[:, 0], pairs[:, 1]
        sig = sigma[types[i], types[j]]
        keep = ~np.isnan(sig) & (mol[i] != mol[j])
        i, j, sig = i[keep], j[keep], sig[keep]

        rab = pos[j] - pos[i]
        rab -= box * np.round(rab / box)
        r = np.linalg.norm(rab, axis=1)
        R_ij = rab - d[j] + d[i]
        s = np.einsum("ij,ij->i", rab, R_ij) / r
        gap = r - sig
        volume = system.get_volume()
        return tuple(
            kbT * np.count_nonzero((s > 0.0) & (gap < dl * s)) / (3.0 * volume * dl)
            for dl in deltas
        )

    def compute_wall_pressure(self, system: System) -> Optional[Dict[str, float]]:
        """Normal pressure on the walls of a slit by the contact theorem, per frame.

            P_zz = kT / (2A delta) [sum_i N_i(gap < delta) + N_ov(delta)] - f_s,
            delta -> 0, both walls averaged.

        N_i(gap < delta): atoms of type i within delta of the plane of closest
        approach of their HardWall (the contact density times A delta).
        N_ov(delta): pairs of a mobile atom and a static wall atom that a hard
        core keeps apart (the zwitterion beads and the wall charges) and that
        would overlap if the wall moved delta into the fluid: these collisions
        push on the wall too, and f_s (Coulomb only) does not see them.
        f_s: Coulomb force on the wall charges per area, compute_solvation_force.

        Counting both terms in the same frame lets the large, correlated contact
        and Coulomb terms cancel frame by frame. Returns the counts at every
        WALL_DELTAS entry and pressure_wall, the linear Richardson estimate from
        delta = 0.01 and 0.02 nm, or None when there are no HardWall forces.
        Units kJ/mol/nm^3.
        """
        walls = [(t, f) for t, fl in self.one_body_forces.items() for f in fl if isinstance(f, HardWall)]
        if not walls or system.N_atoms == 0:
            return None
        n = system.N_atoms
        pos = system.positions[:n]
        types = system.types[:n]
        statics = system.statics[:n]
        H = float(system.box[2])
        A = float(system.box[0] * system.box[1])
        d = np.asarray(WALL_DELTAS)
        out = {}
        total = np.zeros(len(d))
        for t in sorted({t for t, _ in walls}):
            z = pos[types == t, 2]
            cnt = np.zeros(len(d))
            for tt, f in walls:
                if tt != t:
                    continue
                gap = (z if f.style == "bottom" else H - z) - f.r_wall
                cnt += (gap[:, None] < d[None, :]).sum(axis=0)
            name = self.type_id_to_name.get(t, str(t))
            for k, c in enumerate(cnt):
                out[f"nc_{name}_d{k}"] = float(c)
            total += cnt

        # hard cores between mobile atoms and static wall atoms
        ov = np.zeros(len(d))
        wall_idx = np.flatnonzero(statics)
        if wall_idx.size:
            for (a, b), fl in self.interactions.items():
                for f in fl:
                    if not isinstance(f, HardSphere):
                        continue
                    sig = f.r1 + f.r2
                    for tm, tw in ((a, b), (b, a)):
                        wi = wall_idx[types[wall_idx] == tw]
                        mi = np.flatnonzero((types == tm) & ~statics)
                        if not wi.size or not mi.size:
                            continue
                        zw = pos[wi, 2]
                        zm = pos[mi, 2]
                        near = np.abs(zm[:, None] - zw[None, :]) < sig + d[-1]
                        im, iw = np.nonzero(near)
                        if not im.size:
                            continue
                        dr = pos[mi[im]] - pos[wi[iw]]
                        dr[:, :2] -= system.box[:2] * np.round(dr[:, :2] * system.inv_box[:2])
                        r = np.linalg.norm(dr, axis=1)
                        # the wall moves into the fluid: +z for the bottom one
                        into = np.where(zw[iw] < 0.5 * H, 1.0, -1.0)
                        s = into * dr[:, 2] / r
                        gap = r - sig
                        ov += ((s[:, None] > 0) & (gap[:, None] < d[None, :] * s[:, None])).sum(axis=0)
        for k, c in enumerate(ov):
            out[f"nov_wall_d{k}"] = float(c)

        kT = self._kbT(system)
        p = kT * (total + ov) / (2.0 * A * d)
        f_s = self.compute_solvation_force(system)
        out["pressure_wall"] = float(2.0 * p[1] - p[2] - (f_s or 0.0))
        return out

    def compute_plane_pressure(self, system: System, forces=None) -> Optional[Dict[str, float]]:
        """P_zz of a slit by the method of planes, averaged over a central band.

        P_zz(z0) A = kT A n(z0) - sum_{I below z0} F_z,I, the force the bodies
        above a plane exert on those below (molecules split by their centre,
        the walls being bodies of their own; the forces among the bodies below
        cancel). It is the same for every z0, so it is averaged over
        z0 in [a, b] = [PLANE_MARGIN, H - PLANE_MARGIN], Delta = b - a:

            P = kT N_band / (A Delta) - (1/A) sum_I w_I F_z,I + kT N_ov / (A delta)

        w_I = fraction of the band's planes above body I (1 for the bottom
        wall and everything below a, 0 for the top wall and above b); N_band =
        molecular centres in the band; F the smooth (Ewald) forces; N_ov the
        hard-core pairs that would overlap if every body moved by delta w_I
        along z (their impulsive repulsion). Nothing that touches a hard wall
        or a wall charge lies in the band, so neither enters: bodies on either
        side of it move together with their wall. Statistically far better than
        the contact density, which counts a thin layer at the wall. Returns
        pressure_planes (Richardson from delta = 0.01, 0.02), its smooth parts
        and the overlap counts at every WALL_DELTAS entry,
        kJ/mol/nm^3; None unless the system is a slit with HardWall forces.
        """
        if system.pbc[2] or not any(isinstance(f, HardWall) for fl in self.one_body_forces.values() for f in fl):
            return None
        t = self._fast_tables()
        if not t:
            return None
        from scipy.spatial import cKDTree

        n = system.N_atoms
        pos = system.positions[:n]
        types = system.types[:n].astype(int)
        mol = system.molecule_ids[:n]
        statics = system.statics[:n]
        H = float(system.box[2])
        A = float(system.box[0] * system.box[1])
        a, b = PLANE_MARGIN, H - PLANE_MARGIN
        if b <= a:
            return None
        delta_band = b - a

        # body centre: the ghost G of a dipole, else the centroid; the walls
        # are one body each, at z = 0 and H
        _, first, inv = np.unique(mol, return_index=True, return_inverse=True)
        cnt = np.bincount(inv)
        zc = np.bincount(inv, weights=pos[:, 2]) / cnt  # molecules are rigid, z not periodic
        is_wall = np.bincount(inv, weights=statics.astype(float)) > 0
        zb = np.where(is_wall, np.where(zc < 0.5 * H, 0.0, H), zc)
        w_body = np.clip((b - zb) / delta_band, 0.0, 1.0)
        w = w_body[inv]
        n_band = int(np.count_nonzero(~is_wall & (zb > a) & (zb < b)))

        if forces is None:
            forces = self.get_forces(system)
        p_smooth = -float(np.sum(w * forces[:n, 2])) / A

        # hard cores between bodies whose weights differ
        deltas = WALL_DELTAS
        hs = t["hs_inter"]
        n_ov = [0] * len(deltas)
        sig_max = float(hs.max())
        if sig_max > 0:
            box = np.array([system.box[0], system.box[1], 4.0 * H + 4.0])
            wrapped = np.column_stack([np.mod(pos[:, :2], system.box[:2]), pos[:, 2] + H + 1.0])
            wrapped[:, :2] = np.where(wrapped[:, :2] >= system.box[:2], 0.0, wrapped[:, :2])
            pairs = cKDTree(wrapped, boxsize=box).query_pairs(sig_max + 2 * deltas[-1], output_type="ndarray")
            if pairs.size:
                i, j = pairs[:, 0], pairs[:, 1]
                sig = hs[types[i], types[j]]
                dw = w[i] - w[j]
                keep = (sig > 0) & (mol[i] != mol[j]) & (dw != 0)
                i, j, sig, dw = i[keep], j[keep], sig[keep], dw[keep]
                r = pos[j] - pos[i]
                r[:, :2] -= system.box[:2] * np.round(r[:, :2] * system.inv_box[:2])
                rn = np.linalg.norm(r, axis=1)
                # moving i by delta w_i z and j by delta w_j z changes the
                # separation by -delta dw z: closer when dw r_z > 0
                approach = dw * r[:, 2] / rn
                gap = rn - sig
                n_ov = [int(np.count_nonzero((approach > 0) & (gap < dl * approach))) for dl in deltas]

        kT = self._kbT(system)
        p_id = kT * n_band / (A * delta_band)
        p_hs = [kT * c / (A * dl) for c, dl in zip(n_ov, deltas)]
        return {
            "pressure_planes": p_id + p_smooth + 2.0 * p_hs[1] - p_hs[2],
            "planes_ideal": p_id,
            "planes_el": p_smooth,
            **{f"nov_planes_d{k}": float(c) for k, c in enumerate(n_ov)},
        }

    def compute_solvation_force(self, system: System) -> Optional[float]:
        """Compute solvation force f_s = mean(dU_w/dz) / A when Wall_10_4_3 is present.

        Returns None if no Wall_10_4_3 is configured for any type.
        """
        # Identify if any types have an Wall_10_4_3 one-body force
        types_with_wall = False
        for t_id, flist in self.one_body_forces.items():
            walls_10_4_3 = [f for f in flist if isinstance(f, Wall_10_4_3)]
            walls_electric = [f for f in flist if isinstance(f, HardWall)]

            if walls_10_4_3 or walls_electric:
                types_with_wall = True
                break

        if not types_with_wall:
            return None

        positions, forces, molecule_ids, types, names, charges, masses, statics = (
            system.get_active_atoms()
        )
        if system.N_atoms == 0:
            return None

        A = float(system.box[0] * system.box[1])

        if walls_10_4_3:
            Fz_total = []
            unique_types = np.unique(types)
            for t in unique_types:
                t_int = int(t)
                if t_int not in self.one_body_forces:
                    continue
                mask_t = types == t
                pos_t = positions[mask_t]
                # Accumulate over all one-body forces for this type
                for ob in self.one_body_forces[t_int]:
                    if isinstance(ob, Wall_10_4_3):
                        _, force_vec = ob(pos_t, t_int, 0.0, system=system)

                        if ob.style == "bottom":
                            Fz_total.append(force_vec[:, 2])
                        elif ob.style == "top":
                            Fz_total.append(-force_vec[:, 2])

            if not Fz_total:
                return None

            Fz_total = np.concatenate(Fz_total)
            f_s = np.mean(Fz_total)

            return f_s
        elif walls_electric:
            forces = self.get_forces(system)[: system.N_atoms]
            bottom_mask = names == "Wb"
            top_mask = names == "Wt"

            bottom_forces = forces[bottom_mask, 2]
            top_forces = forces[top_mask, 2]
            f_s = (np.sum(bottom_forces) - np.sum(top_forces)) / 2

            return f_s / A

    def _get_lj_cutoff(self) -> Optional[float]:
        for key, flist in self.interactions.items():
            for f in flist:
                if isinstance(f, LennardJones):
                    return float(f.cutoff)
        return None

    def __str__(self) -> str:
        n_interactions = len(self.interactions)
        n_types = len(self.type_id_to_name)
        n_one_body = sum(len(v) for v in self.one_body_forces.values())
        return (
            f"Topology: {n_interactions} pair interaction types, "
            f"{n_one_body} one-body forces, {n_types} types registered"
        )
