"""
Sampler class for performing Monte Carlo moves in different ensembles.
"""

import numpy as np
from typing import List, Dict, Any, Optional
from .system import System
from .topology import Topology
from .units import Units
from .logger import Logger
from .molecule import Particle, Dipole


class Sampler:
    """
    Monte Carlo sampler that performs various MC moves based on ensemble and configuration.
    """

    def __init__(
        self,
        system: System,
        topology: Topology,
        actions: List[Dict[str, Any]],
        max_displacement: float = 0.1,
        max_rotation: float = 10,
        logger: Logger = None,
        units: Units = None,
        insert_type_probabilities: Optional[Dict[int, float]] = None,
        insertable_types: Optional[Dict[str, dict]] = None,
        insertable_pair: Optional[dict] = None,
        max_volume_scale: float = 0.1,
        debug: bool = False,
        force_recompute: bool = False,
    ):
        """
        Initialize the Monte Carlo sampler.

        Args:
                system: System object
                topology: Topology object with force field
                actions: List of dictionaries with 'action' and 'probability' keys
                max_displacement: Maximum displacement for translation moves
                logger: Logger for output
                units: Units system
                insert_type_probabilities: Optional mapping of type_id to probability for insertions (muVT)
                insertable_types: Dict mapping type_name to info dict for muVT.
                    Each value has keys: mu, molecule_type, spec, mass.
                insertable_pair: muVT pair of oppositely charged particles inserted
                    and deleted together: {"mu": mu_a + mu_b, "types": {name: info}}
                    with info as in insertable_types.
                max_volume_scale: Maximum relative scale for volume move (delta_max in description)
                debug: Enable profiling if True
        """
        self.system = system
        self.topology = topology
        self.max_displacement = max_displacement
        self.max_rotation = max_rotation
        self.logger = logger
        self.units = units or Units()
        self.insert_type_probabilities = insert_type_probabilities
        self.insertable_types: Dict[str, dict] = insertable_types or {}
        self.insertable_pair: Optional[dict] = insertable_pair
        self.max_volume_scale = max_volume_scale
        self.debug = debug
        self.force_recompute = bool(force_recompute)
        self._audit_E_before_real: Optional[float] = None

        # Validate and normalize action probabilities
        self.actions = self._validate_actions(actions)

        # Monte Carlo statistics
        self.n_moves = 0
        self.n_accepted = {"total": 0}
        self.n_attempted = {"total": 0}

        # Initialize action-specific counters
        for action_info in self.actions:
            action = action_info["action"]
            self.n_accepted[action] = 0
            self.n_attempted[action] = 0

        # Boltzmann constant (in appropriate units)
        self.kb = self._get_boltzmann_constant()

        # Physical constants for de Broglie wavelength (standard units)
        self.h = self._get_planck_constant()
        self.pi = np.pi

        # Random number generator
        self.rng = np.random.default_rng()

        # Initialize ideal gas chemical potential cache
        self.system.mu_id = self._compute_mu_id()

        for name, info in self.insertable_types.items():
            info["mu"] = self._resolve_mu(info["mu"], [info["mass"]])
        if self.insertable_pair:
            masses = [i["mass"] for i in self.insertable_pair["types"].values()]
            self.insertable_pair["mu"] = self._resolve_mu(self.insertable_pair["mu"], masses)

    def _resolve_mu(self, mu, masses) -> float:
        """mu in energy units, or {conc: mol/l, mu_ex: kT} for a reservoir at
        concentration conc (of each species) and excess chemical potential mu_ex
        (the sum over the species for a pair)."""
        if not isinstance(mu, dict):
            return float(mu)
        kT = self.kb * self.system.temp
        rho = float(mu["conc"]) * 0.602214076  # 1/nm^3
        return kT * (
            sum(np.log(rho * self._thermal_de_broglie_wavelength(m) ** 3) for m in masses)
            + float(mu.get("mu_ex", 0.0))
        )

    def _validate_actions(self, actions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Validate and normalize action probabilities."""
        if not actions:
            raise ValueError("At least one action must be specified")

        # Check probabilities sum to 1
        total_prob = sum(action["probability"] for action in actions)
        if abs(total_prob - 1.0) > 1e-6:
            raise ValueError(f"Action probabilities must sum to 1.0, got {total_prob}")

        # Validate ensemble-specific actions
        valid_actions = self._get_valid_actions()

        for action_info in actions:
            action = action_info["action"]
            if action not in valid_actions:
                raise ValueError(
                    f"Action '{action}' not valid for {self.system.ensemble} ensemble"
                )

        return actions

    def _get_valid_actions(self) -> List[str]:
        """Get valid actions for the current ensemble."""
        base_actions = ["translate"]

        if self.system.ensemble == "muVT":
            base_actions.extend(["insert", "delete", "insert_pair", "delete_pair"])
        elif self.system.ensemble == "NPT":
            base_actions.extend(["volume"])

        return base_actions

    def _get_boltzmann_constant(self) -> float:
        """Get Boltzmann constant in appropriate units."""
        if self.units.system_name == "lj":
            return 1.0  # kB = 1 in LJ units
        else:
            return 8.314462618e-3  # kJ/(mol⋅K)

    def _get_planck_constant(self) -> float:
        """Get Planck constant in units consistent with standard MC energies.
        We use h in kJ*ps/mol to remain consistent with nm, kJ/mol, and ps.
        h (J*s) = 6.62607015e-34; convert: J -> kJ (1e-3), s -> ps (1e12), per mole (NA),
        but since energies here are per mole, we use h per mole: h * NA. Using kJ,ps per mol:
        h_kJ_ps_per_mol = 6.62607015e-34 * 1e-3 * 6.02214076e23 * 1e12
        """
        if self.units.system_name == "lj":
            # In reduced LJ units, set h = 1 consistently with epsilon, sigma, mass scales
            return 1.0
        else:
            return 6.62607015e-34 * 1e-3 * 6.02214076e23 * 1e12

    def _compute_mu_id(self) -> float:
        """Compute ideal-gas chemical potential: mu_id = kT * ln(Lambda^3 * rho).
        Lambda is computed using average particle mass when in standard units, and 1.0 in LJ units.
        Returns NaN if density is zero.
        """
        rho = self.system.get_density()
        if self.system.N_atoms <= 0 or rho <= 0.0:
            return float("nan")
        if self.units.system_name == "lj":
            Lambda = 1.0
        else:
            avg_mass = (
                float(np.mean(self.system.masses[: self.system.N_atoms]))
                if self.system.N_atoms > 0
                else 1.0
            )
            Lambda = self._thermal_de_broglie_wavelength(avg_mass)
        kbT = self.kb * self.system.temp
        return kbT * float(np.log((Lambda**3) * rho))

    def _select_action(self) -> str:
        """Select an action based on probabilities."""
        rand = self.rng.random()
        cumulative_prob = 0.0

        for action_info in self.actions:
            cumulative_prob += action_info["probability"]
            if rand <= cumulative_prob:
                return action_info["action"]

        # Fallback to last action
        return self.actions[-1]["action"]

    def move(self, n_steps: int) -> None:
        """
        Perform n Monte Carlo steps.

        Args:
                n_steps: Number of MC steps to perform
        """
        for _ in range(n_steps):
            # Select action
            action = self._select_action()

            # Perform action
            if action == "translate":
                self._attempt_translation()
            elif action == "insert":
                self._attempt_insertion()
            elif action == "delete":
                self._attempt_deletion()
            elif action == "insert_pair":
                self._attempt_pair_insertion()
            elif action == "delete_pair":
                self._attempt_pair_deletion()
            elif action == "volume":
                self._attempt_volume_change()

            self.n_moves += 1

            # Log if needed
            if (
                self.logger
                and self.n_moves % self.logger.log_interval == 0
                and self.logger.log_interval != -1
            ):
                self.logger.log_step(self.n_moves, self.system, self.topology, self)

            if (
                self.logger
                and self.n_moves % self.logger.xyz_interval == 0
                and self.logger.xyz_interval != -1
            ):
                self.logger.write_xyz(self.system, self.n_moves, self.topology)

    def _rotate_vector_randomly(self, vectors: np.ndarray) -> np.ndarray:
        """
        Rotate a 3D vector by a random angle about a random axis perpendicular to it.

        Args:
            vector: The 3D vector to be rotated.

        Returns:
            Rotated 3D vector (np.ndarray).
        """
        # Make a copy to avoid modifying the input
        vectors_init = vectors.copy()
        assert vectors_init.shape[0] >= 2, (
            f"vectors_init must have at least 2 rows, got {vectors_init.shape[0]}"
        )
        dipole_vector = vectors_init[1, :] - vectors_init[-1, :]

        # Normalize the input vector
        vector_unit = dipole_vector / np.linalg.norm(dipole_vector)

        # Fast way to find a non-zero perpendicular
        if abs(vector_unit[2]) < 0.9:
            perp = np.array([-vector_unit[1], vector_unit[0], 0.0])
        else:
            perp = np.array([0.0, -vector_unit[2], vector_unit[1]])
        perp /= np.linalg.norm(perp)

        # Choose a random axis in the plane perpendicular to vector_unit
        phi = 2 * np.pi * self.rng.random()
        axis = np.cos(phi) * perp + np.sin(phi) * np.cross(vector_unit, perp)
        axis = axis / np.linalg.norm(axis)

        # Sample a random rotation angle up to max_rotation (in radians)
        max_angle = self.max_rotation * np.pi / 180.0
        angle = self.rng.random() * max_angle

        # Rodrigues' rotation formula to build the rotation matrix
        x, y, z = axis
        K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        identity = np.eye(3)
        axis_outer = np.outer(axis, axis)
        R = (
            identity * np.cos(angle)
            + (1 - np.cos(angle)) * axis_outer
            + np.sin(angle) * K
        )

        # Apply the rotation to the input vector
        vector_rotated = vectors_init @ R

        return vector_rotated

    def _attempt_translation(self) -> None:
        """Attempt to translate and rotate a random molecule (NVT/NPT/muVT)."""
        if self.system.N_atoms == 0 or self.system.N_molecules == 0:
            return

        if self.force_recompute:
            self.topology.recompute_caches(self.system)
            self._audit_E_before_real = float(self.topology.get_energy(self.system))

        # Select a random molecule from active molecule IDs
        active_mol_ids = list(self.system.molecule_type_names.keys())
        molecule_id = active_mol_ids[self.rng.integers(0, len(active_mol_ids))]

        # Get atoms in this molecule
        atom_indices = self.system.get_molecule_atoms(molecule_id)

        while any(self.system.statics[atom_indices]):
            molecule_id = active_mol_ids[self.rng.integers(0, len(active_mol_ids))]
            atom_indices = self.system.get_molecule_atoms(molecule_id)

        # Generate random displacement
        displacement = (self.rng.random(3) - 0.5) * 2 * self.max_displacement
        old_positions = self.system.positions[atom_indices, :].copy()

        if len(atom_indices) > 1:
            # For molecules: translate and rotate
            unwrapped = self.system.unwrap_molecule(old_positions)
            centroid = np.mean(unwrapped, axis=0)

            # rotation_matrix = self._generate_random_rotation()

            centered = unwrapped - centroid

            # rotated = centered @ rotation_matrix
            rotated = self._rotate_vector_randomly(centered)
            translated = rotated + centroid + displacement
            new_positions = self.system.apply_pbc(translated)
        else:
            # For single particles, just apply PBC after translation
            new_positions = self.system.apply_pbc(old_positions + displacement)

        # Calculate the new energy
        energy_diff, delta_forces, delta_S_c, delta_S_s = (
            self.topology.get_energy_difference_translation(
                atom_indices, new_positions, self.system
            )
        )

        self.n_attempted["translate"] += 1
        self.n_attempted["total"] += 1

        # Accept or reject (NVT rule also applies to NPT/muVT translations)
        beta = 1.0 / (self.kb * self.system.temp)

        if np.isinf(energy_diff):
            accepted = False
        else:
            accepted = energy_diff <= 0.0 or self.rng.random() < np.exp(
                -beta * energy_diff
            )

        if accepted:
            # Update position
            self.system.positions[atom_indices] = new_positions
            # Update caches: potential energy and forces. Insertions and
            # deletions drop the forces; the logger rebuilds them when needed.
            if self.system.potential_energy is None:
                self.topology.recompute_caches(self.system)
            else:
                self.system.potential_energy += energy_diff
                if self.system.forces is not None:
                    self.system.forces += delta_forces

            # Update Ewald structure factors if enabled
            if self.system.ewald_handler:
                self.system.ewald_handler.update_structure_factors_from_delta(
                    atom_indices, delta_S_c, delta_S_s
                )
            self.n_accepted["translate"] += 1
            self.n_accepted["total"] += 1

        if self.force_recompute and not np.isinf(energy_diff):
            self._force_recompute_audit_after(
                "translate", float(energy_diff) if accepted else 0.0
            )

    def _select_insertion_type(self) -> int:
        """Select a type for insertion based on provided probabilities or default to 0."""
        if not self.insert_type_probabilities:
            return 0
        items = list(self.insert_type_probabilities.items())
        types, probs = zip(*items)
        probs = np.array(probs, dtype=float)
        probs = probs / probs.sum()
        idx = self.rng.choice(len(types), p=probs)
        return int(types[idx])

    def _thermal_de_broglie_wavelength(self, mass: float) -> float:
        """Compute thermal de Broglie wavelength Lambda.
        Lambda = sqrt(h^2 / (2*pi*m*kT))
        Units:
          - Standard: mass in amu, convert to kg/mol consistent with h units; but since h is per mol,
                we treat m as molar mass (kg/mol) scaled appropriately. We approximate by using m in kg/mol via amu*1e-3.
          - LJ: return 1.0 by convention if using reduced units.
        """
        T = self.system.temp
        if self.units.system_name == "lj":
            return 1.0
        # amu = g/mol, and g/mol (nm/ps)^2 = kJ/mol, so Lambda comes out in nm
        return np.sqrt((self.h * self.h) / (2.0 * self.pi * mass * self.kb * T))

    def _force_recompute_audit_after(self, action: str, predicted_delta: float) -> None:
        """Print diagnostics for force_recompute comparing delta-based vs real energies."""
        if not self.force_recompute or self._audit_E_before_real is None:
            return
        dE_delta = float(predicted_delta)
        E_cached_after = float(self.system.potential_energy or 0.0)
        # Real energy after the move (non-mutating)
        E_real_after, _ = self.topology.compute_energy_forces(self.system)
        dE_real = E_real_after - float(self._audit_E_before_real)
        print(
            f"[force_recompute] {action}: dE(delta)={dE_delta:.2e}, dE(real)={dE_real:.2e}, "
            f"E_cached={E_cached_after:.2e}, E_real={E_real_after:.2e}"
        )
        self._audit_E_before_real = None

    def _create_random_molecule(self, type_name: str, info: Optional[dict] = None):
        """Create a molecule of the given insertable type at a random position.

        Returns:
            A Molecule instance ready to be added to the system.
        """
        info = info or self.insertable_types[type_name]
        spec = info["spec"]
        mol_type = info["molecule_type"]
        type_name_to_id = self.topology.type_name_to_id

        # Random position within the box
        position = self.rng.random(3) * self.system.box

        if mol_type == "Particle":
            tid = type_name_to_id[spec["type"]]
            return Particle(
                position=position,
                type_id=tid,
                name=spec.get("name", spec["type"]) or spec["type"],
                charge=float(spec.get("charge", 0.0)),
                mass=float(spec.get("mass", 1.0)),
                static=False,
            )
        elif mol_type == "Dipole":
            # Random orientation (uniform on sphere)
            phi = self.rng.random() * 2 * np.pi
            theta = np.arccos(2 * self.rng.random() - 1)
            orientation = np.array([
                np.sin(theta) * np.cos(phi),
                np.sin(theta) * np.sin(phi),
                np.cos(theta),
            ])
            tp_name = spec["type_plus"]
            tm_name = spec["type_minus"]
            tg_name = spec.get("type_ghost", "")
            return Dipole(
                position=position,
                orientation=orientation,
                length=float(spec.get("length", 0.1)),
                type_plus=type_name_to_id[tp_name],
                type_plus_name=tp_name,
                type_minus=type_name_to_id[tm_name],
                type_minus_name=tm_name,
                type_ghost=type_name_to_id.get(tg_name),
                type_ghost_name=tg_name if tg_name else None,
                charge=float(spec.get("charge", 1.0)),
                mass=float(spec.get("mass", 1.0)),
                ghost_count=int(spec.get("ghost_count", 0)),
                static=False,
            )
        else:
            raise ValueError(f"Unknown molecule type: {mol_type}")

    def _attempt_insertion(self) -> None:
        """Attempt to insert a molecule (muVT only)."""
        if self.system.ensemble != "muVT" or not self.insertable_types:
            return

        self.n_attempted["insert"] += 1
        self.n_attempted["total"] += 1

        # Select a random insertable type uniformly
        type_names = list(self.insertable_types.keys())
        chosen_type = type_names[self.rng.integers(0, len(type_names))]
        info = self.insertable_types[chosen_type]
        mu_s = info["mu"]
        mass_s = info["mass"]

        # Create and add molecule temporarily
        molecule = self._create_random_molecule(chosen_type)
        mol_id = self.system.add_molecule(molecule, type_name=chosen_type)

        # Find the atom indices that were just added
        atom_indices = self.system.get_molecule_atoms(mol_id)

        # Compute insertion energy delta
        dU_ins, new_Sc, new_Ss, sr_forces = self.topology.get_energy_insertion(
            atom_indices, self.system
        )

        # Acceptance criterion
        beta = 1.0 / (self.kb * self.system.temp)
        volume = self.system.get_volume()
        N_s = self.system.get_molecule_count_by_type(chosen_type)  # already includes new one
        Lambda = self._thermal_de_broglie_wavelength(mass_s)

        if np.isinf(dU_ins):
            accepted = False
        else:
            dU = dU_ins - self.topology.insertion_energy_offset(atom_indices, self.system)
            log_acc = (
                np.log(volume)
                - 3.0 * np.log(Lambda)
                - np.log(N_s)  # N_s already includes the inserted molecule
                + beta * (mu_s - dU)
            )
            accepted = log_acc > 0 or self.rng.random() < np.exp(log_acc)

        if accepted:
            # Update Ewald structure factors by appending new columns
            if self.system.ewald_handler:
                # start_idx is N_atoms before insertion (molecule was temporarily added)
                start_idx = self.system.N_atoms - len(atom_indices)
                self.system.ewald_handler.append_structure_factors(
                    new_Sc, new_Ss, start_idx
                )

            if self.system.potential_energy is not None:
                self.system.potential_energy += dU_ins
            self._add_forces(sr_forces, atom_indices)

            self.system.mu_id = self._compute_mu_id()
            self.n_accepted["insert"] += 1
            self.n_accepted["total"] += 1
        else:
            # Reject: remove the molecule we just added
            self.system.remove_molecule(mol_id)

    def _attempt_deletion(self) -> None:
        """Attempt to delete a molecule (muVT only)."""
        if self.system.ensemble != "muVT" or not self.insertable_types:
            return

        self.n_attempted["delete"] += 1
        self.n_attempted["total"] += 1

        # Select the type uniformly, then a molecule of that type. This
        # mirrors the insertion move, which also selects the type uniformly:
        # with type-symmetric proposals the standard per-type acceptance
        # criterion below is exact (Frenkel & Smit, ch. 5). Picking the
        # molecule uniformly across all types instead would bias every
        # species by K N_s / N_total (and its inverse on deletion).
        insertable_names = list(self.insertable_types.keys())
        chosen_type = insertable_names[self.rng.integers(0, len(insertable_names))]
        candidate_mol_ids = self.system.get_molecule_ids_by_type(chosen_type)

        if not candidate_mol_ids:
            return

        # Select a random molecule of this type
        mol_id = candidate_mol_ids[self.rng.integers(0, len(candidate_mol_ids))]
        info = self.insertable_types[chosen_type]
        mu_s = info["mu"]
        mass_s = info["mass"]

        # Find atom indices for this molecule
        atom_indices = self.system.get_molecule_atoms(mol_id)

        # Compute deletion energy delta
        dU_del, sr_forces = self.topology.get_energy_deletion(atom_indices, self.system)

        # Acceptance criterion
        beta = 1.0 / (self.kb * self.system.temp)
        volume = self.system.get_volume()
        N_s = self.system.get_molecule_count_by_type(chosen_type)
        Lambda = self._thermal_de_broglie_wavelength(mass_s)

        if np.isinf(dU_del):
            accepted = False
        else:
            # Standard GCMC deletion (Frenkel & Smit):
            #   acc = N_s * Lambda^3 / V * exp(-beta*mu) * exp(-beta*dU_del)
            # where dU_del = U(N-1) - U(N) (energy change upon removal).
            dU = dU_del + self.topology.insertion_energy_offset(atom_indices, self.system)
            log_acc = (
                np.log(N_s)
                + 3.0 * np.log(Lambda)
                - np.log(volume)
                - beta * (mu_s + dU)
            )
            accepted = log_acc > 0 or self.rng.random() < np.exp(log_acc)

        if accepted:
            # Remove Ewald structure factor columns BEFORE removing atoms
            if self.system.ewald_handler:
                # n_atoms before deletion (molecule is still present)
                self.system.ewald_handler.remove_structure_factors(
                    atom_indices, self.system.N_atoms
                )

            if self.system.potential_energy is not None:
                self.system.potential_energy += dU_del
            self._add_forces(sr_forces, None, sign=-1.0)

            # Remove molecule from system arrays
            self.system.remove_molecule(mol_id)

            self.system.mu_id = self._compute_mu_id()
            self.n_accepted["delete"] += 1
            self.n_accepted["total"] += 1

    def _add_forces(self, sr_forces, new_atoms, sign: float = 1.0) -> None:
        """Carry the cached short-range forces through an insertion (the new
        atoms' rows start from zero) or, with sign -1, a deletion (the rows
        are dropped by remove_molecule afterwards)."""
        if self.system.forces is None or sr_forces is None:
            self.system.forces = None
            return
        if new_atoms is not None:
            self.system.forces[new_atoms] = 0.0
        self.system.forces += sign * sr_forces

    def _pair_log_weight(self, n_after) -> float:
        """ln[V^2 / (Lambda_a^3 Lambda_b^3 (N_a+1)(N_b+1))], n_after = (N_a+1, N_b+1)."""
        log_w = 2.0 * np.log(self.system.get_volume())
        for (name, info), n in zip(self.insertable_pair["types"].items(), n_after):
            log_w -= 3.0 * np.log(self._thermal_de_broglie_wavelength(info["mass"])) + np.log(n)
        return log_w

    def _attempt_pair_insertion(self) -> None:
        """Insert a cation and an anion at two independent random points (muVT).

        acc = V^2 / (Lambda_a^3 Lambda_b^3 (N_a+1)(N_b+1)) exp[beta (mu_a + mu_b - dU)]

        Both go in or neither does, so the charge and N_a - N_b are conserved.
        """
        if self.system.ensemble != "muVT" or not self.insertable_pair:
            return
        self.n_attempted["insert_pair"] += 1
        self.n_attempted["total"] += 1

        types = self.insertable_pair["types"]
        n_before = self.system.N_atoms
        mol_ids = [
            self.system.add_molecule(self._create_random_molecule(name, info), type_name=name)
            for name, info in types.items()
        ]
        atom_indices = np.arange(n_before, self.system.N_atoms)
        dU_ins, new_Sc, new_Ss, sr_forces = self.topology.get_energy_insertion(atom_indices, self.system)

        accepted = False
        if not np.isinf(dU_ins):
            dU = dU_ins - self.topology.insertion_energy_offset(atom_indices, self.system)
            n_after = [self.system.get_molecule_count_by_type(name) for name in types]
            beta = 1.0 / (self.kb * self.system.temp)
            log_acc = self._pair_log_weight(n_after) + beta * (self.insertable_pair["mu"] - dU)
            accepted = log_acc > 0 or self.rng.random() < np.exp(log_acc)

        if accepted:
            if self.system.ewald_handler:
                self.system.ewald_handler.append_structure_factors(new_Sc, new_Ss, n_before)
            if self.system.potential_energy is not None:
                self.system.potential_energy += dU_ins
            self._add_forces(sr_forces, atom_indices)
            self.system.mu_id = self._compute_mu_id()
            self.n_accepted["insert_pair"] += 1
            self.n_accepted["total"] += 1
        else:
            for mol_id in reversed(mol_ids):
                self.system.remove_molecule(mol_id)

    def _attempt_pair_deletion(self) -> None:
        """Delete a random cation and a random anion together (muVT).

        acc = N_a N_b Lambda_a^3 Lambda_b^3 / V^2 exp[-beta (mu_a + mu_b + dU)]
        """
        if self.system.ensemble != "muVT" or not self.insertable_pair:
            return
        self.n_attempted["delete_pair"] += 1
        self.n_attempted["total"] += 1

        types = self.insertable_pair["types"]
        candidates = [self.system.get_molecule_ids_by_type(name) for name in types]
        if not all(candidates):
            return
        mol_ids = [c[self.rng.integers(0, len(c))] for c in candidates]
        atom_indices = np.concatenate(
            [self.system.get_molecule_atoms(m) for m in mol_ids]
        ).astype(int)

        dU_del, sr_forces = self.topology.get_energy_deletion(atom_indices, self.system)
        if np.isinf(dU_del):
            return
        dU = dU_del + self.topology.insertion_energy_offset(atom_indices, self.system)
        beta = 1.0 / (self.kb * self.system.temp)
        log_acc = -self._pair_log_weight([len(c) for c in candidates]) - beta * (
            self.insertable_pair["mu"] + dU
        )
        if not (log_acc > 0 or self.rng.random() < np.exp(log_acc)):
            return

        if self.system.ewald_handler:
            self.system.ewald_handler.remove_structure_factors(atom_indices, self.system.N_atoms)
        if self.system.potential_energy is not None:
            self.system.potential_energy += dU_del
        self._add_forces(sr_forces, None, sign=-1.0)
        for mol_id in mol_ids:
            self.system.remove_molecule(mol_id)
        self.system.mu_id = self._compute_mu_id()
        self.n_accepted["delete_pair"] += 1
        self.n_accepted["total"] += 1

    def _attempt_volume_change(self) -> None:
        """Attempt to change system volume (NPT only) with relative scaling."""
        if self.system.ensemble != "NPT":
            return

        if self.force_recompute:
            self.topology.recompute_caches(self.system)
            self._audit_E_before_real = float(self.topology.get_energy(self.system))

        # Ensure caches are valid
        if self.system.potential_energy is None or self.system.virial is None:
            self.topology.recompute_caches(self.system)

        # Relative volume change via side length scale
        delta = (self.rng.random() * 2.0 - 1.0) * self.max_volume_scale
        scale_factor = 1.0 + delta
        if scale_factor <= 0.0:
            return

        old_box = self.system.box.copy()
        old_positions = self.system.positions[: self.system.N_atoms].copy()
        old_volume = self.system.get_volume()
        old_energy = float(self.system.potential_energy)
        # Bookkeeping only (nothing downstream reads it); may be None.
        old_virial = self.system.virial

        # Apply changes temporarily: update_box takes the SCALE FACTOR
        # (box *= factor), not the new box vector.
        self.system.update_box(scale_factor)
        self.system.positions[: self.system.N_atoms] *= scale_factor

        # Compute new energy/virial by recomputing caches once
        self.topology.recompute_caches(self.system)
        new_energy = float(self.system.potential_energy)

        new_volume = self.system.get_volume()

        # Acceptance probability
        beta = 1.0 / (self.kb * self.system.temp)
        energy_diff = new_energy - old_energy
        pv_term = self.system.pressure * (new_volume - old_volume)
        # The provided formula uses (N+1); we honor that
        log_volume_term = (self.system.N_atoms + 1) * np.log(new_volume / old_volume)

        log_acc = -beta * (energy_diff + pv_term) + log_volume_term

        self.n_attempted["volume"] += 1
        self.n_attempted["total"] += 1

        accepted = log_acc > 0 or self.rng.random() < np.exp(log_acc)
        if accepted:
            # Accept: caches already reflect new state
            # Update ideal gas chemical potential (density changed)
            self.system.mu_id = self._compute_mu_id()
            self.n_accepted["volume"] += 1
            self.n_accepted["total"] += 1
        else:
            # Reject: restore old state and old caches
            self.system.update_box(1.0 / scale_factor)
            self.system.positions[: self.system.N_atoms] = old_positions
            self.system.potential_energy = old_energy
            self.system.virial = old_virial

        if self.force_recompute:
            self._force_recompute_audit_after(
                "volume", energy_diff if accepted else 0.0
            )

    def get_acceptance_ratios(self) -> Dict[str, float]:
        """Get acceptance ratios for all move types."""
        ratios = {}
        for action in self.n_attempted:
            if self.n_attempted[action] > 0:
                ratios[action] = self.n_accepted[action] / self.n_attempted[action]
            else:
                ratios[action] = 0.0
        return ratios

    def reset_statistics(self) -> None:
        """Reset Monte Carlo statistics."""
        self.n_moves = 0
        for action in self.n_accepted:
            self.n_accepted[action] = 0
            self.n_attempted[action] = 0

    def __str__(self) -> str:
        """String representation of sampler."""
        ratios = self.get_acceptance_ratios()
        return (
            f"Sampler: {self.n_moves} moves, "
            f"total acceptance = {ratios.get('total', 0.0):.3f}"
        )
