"""CDM input, two-body/LTV dynamics, and collision probability. No parent imports."""

from pathlib import Path
from functools import lru_cache

import numpy as np
from scipy.integrate import solve_ivp, quad

MU = 398600.4418  # km^3/s^2; Go dynamics.go uses the equivalent SI value.
N_THETA = 500


def read_cdm(path):
    """Read the two states and RTN position covariances from a KVN CDM."""
    header, objects = {}, []
    block = header
    for line in path.read_text().splitlines():
        if line.startswith("COMMENT") or "=" not in line:
            continue
        key, value = (part.strip() for part in line.split("=", 1))
        value = value.split("[")[0].strip()
        if key == "OBJECT":
            block = {}
            objects.append(block)
        else:
            block[key] = value

    def object_state(data):
        """Decode one CDM object into its state and symmetric RTN covariance."""
        covariance = np.zeros((3, 3))
        for key, i, j in [
            ("CR_R", 0, 0),
            ("CT_R", 1, 0),
            ("CT_T", 1, 1),
            ("CN_R", 2, 0),
            ("CN_T", 2, 1),
            ("CN_N", 2, 2),
        ]:
            covariance[i, j] = covariance[j, i] = float(data[key])
        return {
            "name": data["OBJECT_NAME"],
            "r_eci_km": np.array([float(data[k]) for k in ("X", "Y", "Z")]),
            "v_eci_km_s": np.array(
                [float(data[k]) for k in ("X_DOT", "Y_DOT", "Z_DOT")]
            ),
            "cov_rtn": covariance,
        }

    return {
        "header": header,
        "obj1": object_state(objects[0]),
        "obj2": object_state(objects[1]),
    }


def load_encounters(cdm_dir, times, radius_m):
    """Build mu0, public encounter covariance, and the impulse-to-TCA mapping."""
    cases = []
    for path in sorted(Path(cdm_dir).glob("*.cdm")):
        cdm = read_cdm(path)
        objects = [cdm["obj1"], cdm["obj2"]]
        covariances, transitions = [], []
        for obj in objects:
            r, v = obj["r_eci_km"], obj["v_eci_km_s"]
            radial = r / np.linalg.norm(r)
            normal = np.cross(r, v)
            normal /= np.linalg.norm(normal)
            rotation = np.column_stack([radial, np.cross(normal, radial), normal])
            covariances.append(rotation @ obj["cov_rtn"] @ rotation.T)

            # Invert backward STMs to map each impulse forward to TCA.
            _, _, backward = propagate(r, v, 0, times[0], t_eval=times[::-1])
            transitions.append([np.linalg.inv(phi)[:3, 3:] for phi in backward[::-1]])

        E = encounter_projector(objects[1]["v_eci_km_s"] - objects[0]["v_eci_km_s"])
        C = np.hstack(
            [-E @ phi for phi in transitions[0]] + [E @ phi for phi in transitions[1]]
        )
        projected = [E @ covariance @ E.T for covariance in covariances]
        cases.append(
            {
                "id": path.name.split("--")[1],
                "cdm": cdm,
                "names": tuple(obj["name"] for obj in objects),
                "tca": cdm["header"]["TCA"],
                "radius": float(cdm["header"].get("HARD_BODY_RADIUS", radius_m)),
                "projector": E,
                "mu0": E @ ((objects[1]["r_eci_km"] - objects[0]["r_eci_km"]) * 1e3),
                "C": C,
                "public": sum(projected),
                "public_parts": projected,
            }
        )
    return cases


def twobody_A(r):
    """Linearize two-body gravity: A = [0, I; -mu/r^3 I + 3 mu rr^T/r^5, 0]."""
    rm = np.linalg.norm(r)
    dg = -MU / rm**3 * np.eye(3) + 3 * MU / rm**5 * np.outer(r, r)
    A = np.zeros((6, 6))
    A[:3, 3:] = np.eye(3)
    A[3:, :3] = dg
    return A


def eom_stm(t, X):
    """Propagate the nominal state and its STM: x_dot=f(x), Phi_dot=A(x) Phi."""
    r, v, Phi = (X[:3], X[3:6], X[6:].reshape(6, 6))
    a = -MU * r / np.linalg.norm(r) ** 3
    return np.concatenate([v, a, (twobody_A(r) @ Phi).ravel()])


def propagate(r0, v0, t0, tf, t_eval=None):
    """Integrate state (km, km/s) and STM between two times in seconds."""
    X0 = np.concatenate([r0, v0, np.eye(6).ravel()])
    sol = solve_ivp(
        eom_stm, (t0, tf), X0, method="DOP853", t_eval=t_eval, rtol=1e-12, atol=1e-12
    )
    if not sol.success:
        raise RuntimeError(f"Orbit propagation failed: {sol.message}")
    return (sol.t, sol.y[:6].T, sol.y[6:].T.reshape(-1, 6, 6))


def encounter_projector(v_rel):
    """Return orthonormal rows spanning the plane normal to relative velocity."""
    e3 = v_rel / np.linalg.norm(v_rel)
    tmp = np.array([0.0, 1.0, 0.0]) if abs(e3[0]) > 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = tmp - np.dot(tmp, e3) * e3
    e1 /= np.linalg.norm(e1)
    return np.vstack([e1, np.cross(e3, e1)])


@lru_cache(maxsize=256)
def _risk_geometry(entries, n_theta):
    """Cache covariance-only factors and the unchanged angular quadrature grid."""
    covariance = np.asarray(entries).reshape(2, 2)
    inverse = np.linalg.inv(covariance)
    log_normalizer = -0.5 * np.log(np.linalg.det(2 * np.pi * covariance))
    theta = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
    directions = np.column_stack((np.cos(theta), np.sin(theta)))
    quadratic = np.einsum("ni,ij,nj->n", directions, inverse, directions)
    return inverse, log_normalizer, directions, quadratic, 2 * np.pi / n_theta


def compute_pc(mu_z, S_z, R, n_theta=N_THETA):
    """Exact disk quadrature, reusing geometry and expanding its quadratic form.

    The angular nodes, adaptive radial rule, and tolerances are unchanged.
    """
    inverse, log_norm, directions, quadratic, dtheta = _risk_geometry(
        tuple(np.asarray(S_z).ravel()), n_theta
    )
    linear = directions @ (inverse @ mu_z)
    constant = mu_z @ inverse @ mu_z

    def integrand(radius):
        """Evaluate the radial integrand using cached angular geometry."""
        exponent = radius * radius * quadratic - 2 * radius * linear + constant
        return radius * np.exp(log_norm - 0.5 * exponent).sum() * dtheta

    return quad(integrand, 0.0, R, limit=200, epsabs=1e-10, epsrel=1e-10)[0]


def grad_pc(mu_z, S_z, R, n_theta=N_THETA):
    """Analytical disk-boundary gradient on the same cached angular nodes."""
    inverse, log_norm, directions, quadratic, dtheta = _risk_geometry(
        tuple(np.asarray(S_z).ravel()), n_theta
    )
    exponent = (
        R * R * quadratic
        - 2 * R * (directions @ (inverse @ mu_z))
        + mu_z @ inverse @ mu_z
    )
    density = np.exp(log_norm - 0.5 * exponent)
    return -R * dtheta * (directions.T @ density)
