"""Bulk theory for the sphere-with-poles zwitterion + primitive-model salt.

    PYTHONPATH=$PWD .venv/bin/python muvt_prod/theory.py b2     # B2 table, mu_ex
    PYTHONPATH=$PWD .venv/bin/python muvt_prod/theory.py b2dq   # q = 0 controls, check q = 1
    from theory import Theory; Theory(pz).mu_ex(c_salt, c_z), .pressure(...)
    Theory(d=d_z, q=q_z): diameter d (nm) and pole charges +-q (e) set apart;
    Theory(pz) is Theory(d=pz/48.032047, q=1).

Hard spheres: BMCSL mixture (Na, Cl, G).
Salt-salt electrostatics: extended Debye-Hueckel, contact a = r_Na + r_Cl.
Everything with a zwitterion: second virial coefficient of the electrostatic
(+ bead core) part, B_el = B2(full) - B2(HS), computed by Monte Carlo over
orientations (bare Coulomb, eps 78, beads r_q = 0.1 with contact 0.2 nm).
The bead cores stay at any q, so at q = 0 B_el(Z-ion) = 0 and B_el(Z-Z) is the
bead cores alone.
    beta mu_i  += 2 sum_j rho_j B_el_ij,   beta P += sum_ij rho_i rho_j B_el_ij
Units: nm, mol/l in the public API, kT.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from bmcsl import betaP as hs_betaP, mu_ex as hs_mu_ex  # noqa: E402

NA = 0.602214076  # (mol/l) -> 1/nm^3
T, EPS = 298.0, 78.0
LB = 138.935456 / EPS / (8.314462618e-3 * T)  # Bjerrum length, nm
R_NA, R_CL, R_Q = 0.331, 0.383, 0.1
CACHE = Path(__file__).with_name("b2_cache.json")


def rand_unit(n, rng):
    v = rng.normal(size=(n, 3))
    return v / np.linalg.norm(v, axis=1)[:, None]


def b2_el(pz, partner, n=400_000, rmax=8.0, nr=160, seed=1, d=None, q=1.0):
    """B_el(Z, partner) in nm^3; partner 'Z', 'Na' (+1) or 'Cl' (-1). The
    zwitterion is pz (D) or, if d is given, diameter d (nm) and poles +-q (e)."""
    rng = np.random.default_rng(seed)
    rg = pz / 48.032047 / 2 if d is None else d / 2
    if partner == "Z":
        r0 = 2 * rg
    else:
        r0 = rg + (R_NA if partner == "Na" else R_CL)
        qi = 1.0 if partner == "Na" else -1.0
    # radial grid denser near contact, where the Mayer function is largest
    x = np.linspace(0, 1, nr + 1)
    edges = r0 + (rmax - r0) * x**2
    rs = 0.5 * (edges[1:] + edges[:-1])
    m = n // nr
    fbar = np.empty(nr)
    for k, r in enumerate(rs):
        R = np.array([0, 0, r])
        u1 = rand_unit(m, rng) * rg
        a = [(u1, q), (-u1, -q)]
        if partner == "Z":
            u2 = rand_unit(m, rng) * rg
            b = [(R + u2, q), (R - u2, -q)]
        else:
            b = [(np.broadcast_to(R, (m, 3)), qi)]
        U = np.zeros(m)
        core = np.zeros(m, bool)
        for pa, qa in a:
            for pb, qb in b:
                d = np.linalg.norm(pb - pa, axis=1)
                U += LB * qa * qb / d
                if partner == "Z":
                    core |= d < 2 * R_Q
        f = np.where(core, -1.0, np.expm1(-np.clip(U, -50, None)))
        fbar[k] = f.mean()
    dr = np.diff(edges)
    return float(-2 * np.pi * np.sum(fbar * rs**2 * dr))


def b2_key(cache, pz=None, d=None, q=1.0):
    """Cache key: "<pz>" for the paper's zwitterion, "d<d>_q<q>" otherwise. At
    q = 1 a d within 1e-4 of a cached pz/48.032047 reuses that entry."""
    if d is None:
        return f"{pz:g}"
    if q == 1.0:
        for k in cache:
            try:
                if abs(float(k) / 48.032047 - d) < 1e-4 * d:
                    return k
            except ValueError:
                pass
    return f"d{d:g}_q{q:g}"


def b2_table(pz=None, d=None, q=1.0):
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    key = b2_key(cache, pz, d, q)
    if key not in cache:
        cache[key] = {p: b2_el(pz, p, d=d, q=q) for p in ("Z", "Na", "Cl")}
        CACHE.write_text(json.dumps(cache, indent=1))
    return cache[key]


class Theory:
    def __init__(self, pz=None, d=None, q=1.0):
        if d is None:
            self.pz, self.rg = pz, pz / 48.032047 / 2
        else:
            self.pz, self.rg = q * d * 48.032047, d / 2
        self.d, self.q = 2 * self.rg, q
        self.sig = np.array([2 * R_NA, 2 * R_CL, 2 * self.rg])
        b = b2_table(pz, d, q)
        # B_el matrix over (Na, Cl, Z); salt-salt is in Debye-Hueckel
        self.B = np.zeros((3, 3))
        self.B[2, 2] = b["Z"]
        self.B[0, 2] = self.B[2, 0] = b["Na"]
        self.B[1, 2] = self.B[2, 1] = b["Cl"]

    def _rho(self, c, cz):
        return np.array([c, c, cz]) * NA

    def mu_ex(self, c, cz):
        """(beta mu_ex Na + Cl, beta mu_ex Z)."""
        rho = self._rho(c, cz)
        mu = hs_mu_ex(rho, self.sig) + 2 * self.B @ rho
        kappa = np.sqrt(8 * np.pi * LB * rho[0])
        dh = -LB * kappa / (1 + kappa * (R_NA + R_CL))  # 2 ln gamma_+-
        return mu[0] + mu[1] + dh, mu[2]

    def mu_ex_hs(self, c, cz):
        mu = hs_mu_ex(self._rho(c, cz), self.sig)
        return mu[0] + mu[1], mu[2]

    def pressure(self, c, cz, parts=False):
        """MPa: (total, ideal + HS, electrostatic)."""
        rho = self._rho(c, cz)
        kT = 8.314462618e-3 * T * 1.66054  # kJ/mol/nm^3 -> MPa
        p_hs = hs_betaP(rho, self.sig)
        kappa = np.sqrt(8 * np.pi * LB * rho[0])
        a = R_NA + R_CL
        x = kappa * a
        # P = sum rho mu - f with beta f_DH = -[ln(1+x) - x + x^2/2] / (4 pi a^3);
        # -> -kappa^3 / 24 pi for x -> 0
        p_dh = -kappa**3 / (8 * np.pi * (1 + x)) + (np.log1p(x) - x + x * x / 2) / (4 * np.pi * a**3)
        p_el = rho @ self.B @ rho + p_dh
        if parts:
            return kT * (p_hs + p_el), kT * p_hs, kT * p_el
        return kT * (p_hs + p_el)


if __name__ == "__main__" and sys.argv[1:] == ["b2"]:
    print(f"lB = {LB:.4f} nm")
    for pz in (17.0, 27.6):
        b = b2_table(pz)
        rg = pz / 48.032047 / 2
        print(f"p_z {pz:5.1f} D  r_G {rg:.4f}  B_HS(ZZ) {2*np.pi/3*(2*rg)**3:.4f}  "
              f"B_el ZZ {b['Z']:+.4f}  Z-Na {b['Na']:+.4f}  Z-Cl {b['Cl']:+.4f} nm^3")
        th = Theory(pz)
        for cz in (0.1, 0.3, 0.5, 0.7):
            ms, mz = th.mu_ex(0.01, cz)
            hs, hz = th.mu_ex_hs(0.01, cz)
            P, Phs, Pel = th.pressure(0.01, cz, parts=True)
            print(f"   C 0.01 Cz {cz}: mu_ex salt {ms:+.3f} (HS {hs:+.3f})  Z {mz:+.3f} (HS {hz:+.3f})"
                  f"  P {P:.3f} MPa (id+HS {Phs:.3f}, el {Pel:+.4f})")


if __name__ == "__main__" and sys.argv[1:] == ["b2dq"]:
    CZ = (0.0, 0.1, 0.3, 0.5, 0.7, 1.0)
    print("q = 1 at d = pz/48.032047 against Theory(pz), C 0.01:")
    for pz in (17.0, 27.6):
        a, b = Theory(pz), Theory(d=pz / 48.032047, q=1.0)
        dev = max(abs(x - y) for cz in CZ for x, y in zip(a.mu_ex(0.01, cz), b.mu_ex(0.01, cz)))
        dev_p = max(abs(a.pressure(0.01, cz) - b.pressure(0.01, cz)) for cz in CZ)
        print(f"   p_z {pz:4.1f} D: max |d mu_ex| {dev:.2e} kT, max |d P| {dev_p:.2e} MPa over C_z {CZ}")
    for d in (0.35393, 0.57462):
        a, b = Theory(d=d, q=1.0), Theory(d=d, q=0.0)
        dev = max(abs(x - y) for cz in CZ for x, y in zip(Theory(round(d * 48.032047, 1)).mu_ex(0.01, cz), a.mu_ex(0.01, cz)))
        print(f"   d {d}, q 1 (run-list d): max |d mu_ex| against Theory(pz) {dev:.2e} kT")
    print("\nq = 0 (bead cores only), C 0.01; HS = BMCSL part:")
    for d in (0.35393, 0.57462):
        th = Theory(d=d, q=0.0)
        bz = b2_table(d=d, q=0.0)
        print(f"d_z {d}  r_G {d / 2:.5f}  B_el ZZ {bz['Z']:+.5f}  Z-Na {bz['Na']:+.5f}  Z-Cl {bz['Cl']:+.5f} nm^3"
              f"  (B_HS ZZ {2 * np.pi / 3 * d ** 3:.4f})")
        for cz in (0.1, 1.0):
            ms, mz = th.mu_ex(0.01, cz)
            hs, hz = th.mu_ex_hs(0.01, cz)
            P, Phs, Pel = th.pressure(0.01, cz, parts=True)
            print(f"   Cz {cz}: mu_ex salt {ms:+.4f} (HS {hs:+.4f})  Z {mz:+.4f} (HS {hz:+.4f}, diff {mz - hz:+.4f})"
                  f"  P {P:.4f} MPa (id+HS {Phs:.4f}, el {Pel:+.5f})")
