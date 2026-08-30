"""
ca_core.py -- Shared infrastructure for collision avoidance experiments.

functions:
    build()            Load CDMs, propagate, return encounter data.
    compute_pc()       Analytic 2D Pc via polar quadrature.
    grad_pc()          Exact gradient of Pc w.r.t. mu_z.
    assemble_C()       Stack C1, C2 into full (2, 6N) mapping matrix.
    unpack_U()         Split decision vector into (dv1, dv2).
    mu_z_of_U()        Evaluate mu_z(U) = mu_z0 + C @ U.
    make_weights()     Lever-arm weighting for fuel cost.
    fuel_cost_and_grad()
    forward_sim()      Nonlinear verification via two-body forward simulation.

Usage:
    from ca_core import build, compute_pc, grad_pc, ...
    cdms, prop_results, encounter_data, t_man_s, N_MAN = build(CDM_DIR)
"""

import numpy as np
from scipy.integrate import solve_ivp, quad
from pathlib import Path
from astropy.time import Time


# ============================================================
# CDM parser
# ============================================================
def parse_cdm(filepath):
    raw, obj_blocks, current_obj = {}, {1: {}, 2: {}}, None
    with open(filepath, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("COMMENT") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            key = key.strip(); val = val.split("[")[0].strip()
            if key == "OBJECT":
                current_obj = 1 if val == "OBJECT1" else 2
            elif current_obj is None:
                raw[key] = val
            else:
                obj_blocks[current_obj][key] = val

    def fv(d, k): return float(d[k])

    def parse_cov(d):
        keys = ["CR_R","CT_R","CT_T","CN_R","CN_T","CN_N",
                "CRDOT_R","CRDOT_T","CRDOT_N","CRDOT_RDOT",
                "CTDOT_R","CTDOT_T","CTDOT_N","CTDOT_RDOT","CTDOT_TDOT",
                "CNDOT_R","CNDOT_T","CNDOT_N","CNDOT_RDOT","CNDOT_TDOT","CNDOT_NDOT"]
        C = np.zeros((6, 6))
        idx = [(0,0),(1,0),(1,1),(2,0),(2,1),(2,2),
               (3,0),(3,1),(3,2),(3,3),
               (4,0),(4,1),(4,2),(4,3),(4,4),
               (5,0),(5,1),(5,2),(5,3),(5,4),(5,5)]
        for (r, c), k in zip(idx, keys):
            C[r, c] = C[c, r] = fv(d, k)
        return C

    def parse_obj(d):
        return {"name":       d.get("OBJECT_NAME"),
                "r_eci_km":   np.array([fv(d,"X"),     fv(d,"Y"),     fv(d,"Z")]),
                "v_eci_km_s": np.array([fv(d,"X_DOT"), fv(d,"Y_DOT"), fv(d,"Z_DOT")]),
                "cov_rtn_m2": parse_cov(d)}

    tca = Time(raw["TCA"],           format="isot", scale="utc")
    cdt = Time(raw["CREATION_DATE"], format="isot", scale="utc")
    return {"header": {"tca":             tca,
                    "creation_date":   cdt,
                    "miss_distance_m": float(raw["MISS_DISTANCE"]),
                    "pc":              float(raw["COLLISION_PROBABILITY"]),
                    "pc_method":       raw["COLLISION_PROBABILITY_METHOD"],
                    "hbr":             float(raw["HARD_BODY_RADIUS"]) if "HARD_BODY_RADIUS" in raw else None},
        "obj1": parse_obj(obj_blocks[1]),
        "obj2": parse_obj(obj_blocks[2])}


# ============================================================
# Covariance rotation  RTN -> ECI
# ============================================================
def rtn_to_eci_rotation(r_km, v_km_s):
    R_hat = r_km / np.linalg.norm(r_km)
    N_hat = np.cross(r_km, v_km_s); N_hat /= np.linalg.norm(N_hat)
    T_hat = np.cross(N_hat, R_hat)
    return np.column_stack([R_hat, T_hat, N_hat])

def rotate_cov_rtn_to_eci(cov, r_km, v_km_s):
    R = rtn_to_eci_rotation(r_km, v_km_s)
    M = np.block([[R, np.zeros((3,3))], [np.zeros((3,3)), R]])
    return M @ cov @ M.T


# ============================================================
# Two-body dynamics + STM propagation
# ============================================================
MU = 398600.4418   # km^3/s^2

def twobody_A(r):
    rm = np.linalg.norm(r)
    dg = (-MU/rm**3)*np.eye(3) + (3*MU/rm**5)*np.outer(r, r)
    A  = np.zeros((6,6)); A[:3,3:] = np.eye(3); A[3:,:3] = dg
    return A

def eom_stm(t, X):
    r, v, Phi = X[:3], X[3:6], X[6:].reshape(6,6)
    a = -MU * r / np.linalg.norm(r)**3
    return np.concatenate([v, a, (twobody_A(r) @ Phi).ravel()])

def propagate(r0, v0, t0, tf, t_eval=None):
    """Propagate two-body state + STM. Returns (t, x (N,6), Phi (N,6,6))."""
    X0  = np.concatenate([r0, v0, np.eye(6).ravel()])
    sol = solve_ivp(eom_stm, (t0, tf), X0, method="DOP853",
                    t_eval=t_eval, rtol=1e-12, atol=1e-12)
    return sol.t, sol.y[:6].T, sol.y[6:].T.reshape(-1, 6, 6)


# ============================================================
# Encounter plane projector
# ============================================================
def encounter_projector(v_rel):
    e3  = v_rel / np.linalg.norm(v_rel)
    tmp = np.array([0.,1.,0.]) if abs(e3[0]) > 0.9 else np.array([1.,0.,0.])
    e1  = tmp - np.dot(tmp, e3)*e3; e1 /= np.linalg.norm(e1)
    return np.vstack([e1, np.cross(e3, e1)])   # (2,3)


# ============================================================
# Main entry point: build encounter data from CDM directory
# ============================================================
def build(cdm_dir,
          t_plan_s=300*60,
          dt_s=10*60,
          hard_body_m=10.0,
          cov_inflation=1.0,
          near_collision_scale=1.0,
          verbose=True):
    """
    Load CDMs, rotate covariances, propagate, and build encounter data.

    Returns
    -------
    cdms            : list of parsed CDM dicts
    prop_results    : list of propagation result dicts
    encounter_data  : list of encounter geometry dicts
    t_man_s         : (N,) maneuver time grid [s before TCA]
    N_MAN           : int, number of candidate maneuver times
    """
    cdm_files = sorted(Path(cdm_dir).glob("*.cdm"))
    cdms      = [parse_cdm(f) for f in cdm_files]

    for cdm in cdms:
        for ok in ("obj1", "obj2"):
            o = cdm[ok]
            o["cov_eci_m2"] = rotate_cov_rtn_to_eci(
                o["cov_rtn_m2"], o["r_eci_km"], o["v_eci_km_s"])

    # Verify rotation trace preservation
    for cdm in cdms:
        for ok in ("obj1", "obj2"):
            o = cdm[ok]
            assert np.isclose(np.trace(o["cov_rtn_m2"]), np.trace(o["cov_eci_m2"])), \
                f"Trace mismatch: {o['name']}"

    t_man_s = np.arange(-t_plan_s, 0.0, dt_s)
    N_MAN   = len(t_man_s)

    prop_results = []
    for f, cdm in zip(cdm_files, cdms):
        entry = {"name": f.name, "header": cdm["header"], "objects": []}
        for ok in ("obj1", "obj2"):
            o = cdm[ok]
            _, _, Phin = propagate(o["r_eci_km"], o["v_eci_km_s"],
                                    0.0, -t_plan_s, t_eval=t_man_s[::-1])
            Phin   = Phin[::-1]
            Phi_rv = np.array([np.linalg.inv(Phin[k])[:3, 3:] for k in range(N_MAN)])
            entry["objects"].append({
                "name":    o["name"],
                "P_r_tca": o["cov_eci_m2"][:3, :3],
                "Phi_rv":  Phi_rv,
            })
        prop_results.append(entry)

    encounter_data = []
    for entry, cdm in zip(prop_results, cdms):
        o1, o2 = entry["objects"][0], entry["objects"][1]
        v_rel  = cdm["obj2"]["v_eci_km_s"] - cdm["obj1"]["v_eci_km_s"]
        E      = encounter_projector(v_rel)
        # Prefer the CDM-reported combined hard-body radius when present;
        # otherwise fall back to the assumed default (2 * hard_body_m).
        hbr_cdm = cdm["header"].get("hbr")
        R       = hbr_cdm if hbr_cdm is not None else 2 * hard_body_m
        mu_z0  = E @ ((cdm["obj2"]["r_eci_km"] - cdm["obj1"]["r_eci_km"]) * 1e3)
        if near_collision_scale < 1.0:
            mu_z0 = mu_z0 * (near_collision_scale * R / np.linalg.norm(mu_z0))
        S_z    = cov_inflation * E @ (cdm["obj1"]["cov_eci_m2"][:3,:3] +
                                       cdm["obj2"]["cov_eci_m2"][:3,:3]) @ E.T
        C1   = np.stack([-E @ o1["Phi_rv"][k] for k in range(N_MAN)], axis=2)
        C2   = np.stack([ E @ o2["Phi_rv"][k] for k in range(N_MAN)], axis=2)
        lev1 = np.array([np.linalg.norm(o1["Phi_rv"][k]) for k in range(N_MAN)])
        lev2 = np.array([np.linalg.norm(o2["Phi_rv"][k]) for k in range(N_MAN)])
        encounter_data.append({
            "name":   entry["name"],
            "header": entry["header"],
            "E":      E,
            "mu_z0":  mu_z0,
            "S_z":    S_z,
            "R":      R,
            "C1": C1, "C2": C2,
            "lev1": lev1, "lev2": lev2,
        })

    if verbose:
        print(f"Loaded {len(cdms)} CDMs.  N_MAN={N_MAN}  "
              f"T_plan={t_plan_s//60} min  dt={dt_s//60} min")
        print(f"  {'CDM':36s} {'|mu_z0|[m]':>10s} {'S_z PD':>7s} {'E ortho':>8s}")
        print("  " + "-" * 64)
        for ed in encounter_data:
            name = ed["name"].replace("2026-05-14--","").replace(".cdm","")[:34]
            pd   = np.all(np.linalg.eigvalsh(ed["S_z"]) > 0)
            orth = np.allclose(ed["E"] @ ed["E"].T, np.eye(2))
            print(f"  {name:34s} {np.linalg.norm(ed['mu_z0']):10.2f}  "
                  f"{str(pd):>5s}  {str(orth):>6s}")

    return cdms, prop_results, encounter_data, t_man_s, N_MAN


# ============================================================
# Pc and exact gradient
# ============================================================
N_THETA = 500

def compute_pc(mu_z, S_z, R, n_theta=N_THETA):
    """Analytic 2D Pc via polar quadrature."""
    Si  = np.linalg.inv(S_z)
    ln  = -0.5 * np.log(np.linalg.det(2*np.pi*S_z))
    th  = np.linspace(0, 2*np.pi, n_theta, endpoint=False)
    dth = 2*np.pi / n_theta
    def ig(r): # integrand
        z = r * np.column_stack([np.cos(th), np.sin(th)]); d = z - mu_z
        return r * np.sum(np.exp(ln - 0.5*np.einsum('ni,ij,nj->n', d, Si, d))) * dth
    pc, _ = quad(ig, 0.0, R, limit=200, epsabs=1e-10, epsrel=1e-10)
    return pc

def grad_pc(mu_z, S_z, R, n_theta=N_THETA):
    """Exact gradient of Pc w.r.t. mu_z via boundary integral."""
    Si  = np.linalg.inv(S_z)
    ln  = -0.5 * np.log(np.linalg.det(2*np.pi*S_z))
    th  = np.linspace(0, 2*np.pi, n_theta, endpoint=False)
    dth = 2*np.pi / n_theta
    c, s = np.cos(th), np.sin(th)
    z = R * np.column_stack([c, s]); d = z - mu_z
    p = np.exp(ln - 0.5*np.einsum('ni,ij,nj->n', d, Si, d))
    return -R * dth * np.array([np.sum(p*c), np.sum(p*s)])


# ============================================================
# Shared optimization utilities
# ============================================================
PC_MAX = 1e-4
DV_MAX = 0.1
MU_P   = 1e4

def assemble_C(C1, C2, N):
    return np.hstack([C1[:,:,k] for k in range(N)] +
                     [C2[:,:,k] for k in range(N)])

def unpack_U(U, N):
    return U[:3*N].reshape(N, 3), U[3*N:].reshape(N, 3)

def mu_z_of_U(U, mu_z0, C):
    return mu_z0 + C @ U

def make_weights(lev1, lev2, N, gamma=0.0):
    if gamma == 0.0:
        return np.ones(6*N)
    w = np.ones(6*N)
    lev_max = max(lev1.max(), lev2.max())
    for k in range(N):
        wk1 = 1.0 + gamma * lev_max / (lev1[k] + 1e-12)
        wk2 = 1.0 + gamma * lev_max / (lev2[k] + 1e-12)
        w[3*k:3*(k+1)]          = wk1
        w[3*N+3*k:3*N+3*(k+1)] = wk2
    return w

def fuel_cost_and_grad(U, w, N, grad=True):
    dv1, dv2   = unpack_U(U, N)
    dvs        = np.vstack([dv1, dv2])
    norms      = np.linalg.norm(dvs, axis=1)
    w_per_burn = np.concatenate([w[:3*N].reshape(N,3).mean(axis=1),
                                  w[3*N:].reshape(N,3).mean(axis=1)])
    fuel = np.dot(w_per_burn, norms)
    if not grad:
        return fuel
    g = np.zeros_like(U)
    for i in range(2*N):
        if norms[i] > 1e-12:
            g[3*i:3*(i+1)] = w_per_burn[i] * dvs[i] / norms[i]
    return fuel, g


# ============================================================
# Forward simulation for nonlinear verification
# ============================================================
def forward_sim(r_tca, v_tca, dv_list, t_list):
    """
    Back-propagate from TCA to t_list[0], then forward-propagate with
    instantaneous delta-v impulses at each t_list[k].

    Parameters
    ----------
    r_tca, v_tca : (3,) [km], [km/s]
    dv_list      : (N, 3) [m/s]
    t_list       : (N,) maneuver times [s], negative = before TCA

    Returns
    -------
    r : (3,) position at TCA after all burns [km]
    """
    _, x0, _ = propagate(r_tca, v_tca, 0.0, t_list[0],
                          t_eval=np.array([t_list[0]]))
    r, v = x0[-1, :3], x0[-1, 3:]
    for k in range(len(t_list)):
        v = v + dv_list[k] * 1e-3
        t_next = t_list[k+1] if k+1 < len(t_list) else 0.0
        _, xn, _ = propagate(r, v, t_list[k], t_next,
                              t_eval=np.array([t_next]))
        r, v = xn[-1, :3], xn[-1, 3:]
    return r


# ============================================================
# Verification harness (reusable across method notebooks)
# ============================================================
def run_verification(al_results, cdms, encounter_data, t_man_s, N_MAN,
                     pc_max=PC_MAX, dv_max=DV_MAX):
    """
    Print all three verification checks for a list of solver results.

    Each entry in al_results must have keys:
        name, header, ed, U, pc0, pc_final, C
    """
    dv_zero = np.zeros((N_MAN, 3))

    # Check 1 -- linearized Pc
    print(f"\nCheck 1 -- Linearized Pc  (PC_MAX={pc_max:.0e})")
    print(f"  {'CDM':36s} {'Pc_CDM':>9s} {'Pc0':>9s} {'Pc_final':>9s} {'OK':>4s}")
    print("-" * 68)
    for res in al_results:
        ok   = "YES" if res["pc_final"] <= pc_max else "NO"
        name = res["name"].replace("2026-05-14--","").replace(".cdm","")[:34]
        print(f"  {name:34s} {res['header']['pc']:9.2e} "
              f"{res['pc0']:9.2e} {res['pc_final']:9.2e} {ok:>4s}")

    # Check 2 -- forward-sim miss distance + nonlinear Pc
    print(f"\nCheck 2 -- Forward-sim miss distance + nonlinear Pc")
    print(f"  {'CDM':36s} {'CDM[m]':>7s} {'Before[m]':>10s} {'After[m]':>10s} "
          f"{'Incr[m]':>8s} {'Pc_lin':>9s} {'Pc_nl':>9s} {'OK':>4s}")
    print("-" * 100)
    for res, cdm, ed in zip(al_results, cdms, encounter_data):
        dv1, dv2 = unpack_U(res["U"], N_MAN)
        r1, v1   = cdm["obj1"]["r_eci_km"], cdm["obj1"]["v_eci_km_s"]
        r2, v2   = cdm["obj2"]["r_eci_km"], cdm["obj2"]["v_eci_km_s"]
        r1_bef = forward_sim(r1, v1, dv_zero, t_man_s)
        r2_bef = forward_sim(r2, v2, dv_zero, t_man_s)
        miss_bef = np.linalg.norm(r2_bef - r1_bef) * 1e3
        r1_aft = forward_sim(r1, v1, dv1, t_man_s)
        r2_aft = forward_sim(r2, v2, dv2, t_man_s)
        miss_aft = np.linalg.norm(r2_aft - r1_aft) * 1e3
        mu_z_nl  = ed["E"] @ ((r2_aft - r1_aft) * 1e3)
        pc_nl    = compute_pc(mu_z_nl, ed["S_z"], ed["R"])
        ok   = "YES" if miss_aft > miss_bef else "NO"
        name = res["name"].replace("2026-05-14--","").replace(".cdm","")[:34]
        print(f"  {name:34s} {res['header']['miss_distance_m']:7.2f} "
              f"{miss_bef:10.3f} {miss_aft:10.3f} {miss_aft-miss_bef:8.3f} "
              f"{res['pc_final']:9.2e} {pc_nl:9.2e} {ok:>4s}")

    # Check 3 -- delta-v bounds
    print(f"\nCheck 3 -- Delta-v bound  (DV_MAX={dv_max} m/s)")
    print(f"  {'CDM':36s} {'max||dv1||':>12s} {'max||dv2||':>12s} {'OK':>4s}")
    print("-" * 68)
    for res in al_results:
        dv1, dv2 = unpack_U(res["U"], N_MAN)
        m1 = np.linalg.norm(dv1, axis=1).max()
        m2 = np.linalg.norm(dv2, axis=1).max()
        ok = "YES" if m1 <= dv_max and m2 <= dv_max else "NO"
        name = res["name"].replace("2026-05-14--","").replace(".cdm","")[:34]
        print(f"  {name:34s} {m1:12.3e} {m2:12.3e} {ok:>4s}")