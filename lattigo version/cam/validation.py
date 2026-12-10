"""Independent validation of returned maneuvers, outside the encrypted server.

The manuscript constrains risk at a fixed nominal TCA. These additional checks
propagate the mean trajectories nonlinearly and search a +/-120 s encounter
window. Covariance/encounter plane stay fixed; this is not a zero-collision proof.
"""

from functools import lru_cache
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar
from cam.orbit import MU, compute_pc


def _state_derivative(t, state):
    """Two-body state dynamics in km and km/s; no unused STM is integrated."""
    r = state[:3]
    return np.concatenate((state[3:], -MU * r / np.linalg.norm(r) ** 3))


def _integrate(state, t0, tf, dense=False):
    """Propagate a nominal/controlled state at the manuscript's tolerances."""
    result = solve_ivp(
        _state_derivative,
        (t0, tf),
        state,
        method="DOP853",
        rtol=1e-12,
        atol=1e-12,
        dense_output=dense,
    )
    if not result.success:
        raise RuntimeError(result.message)
    return result


@lru_cache(maxsize=32)
def _initial_state(state_tuple, first_time):
    """Reuse backward nominal propagation across public-covariance scenarios."""
    return tuple(_integrate(np.asarray(state_tuple), 0.0, first_time).y[:, -1])


def nonlinear_check(case, delta_v, times, pc_max=1e-4, window_s=120.0):
    """Validate risk and deterministic closest approach after applying the burns."""
    times = np.asarray(times, dtype=float)
    if window_s <= 0 or times[-1] > -window_s:
        raise ValueError("Closest-approach window must lie after the last impulse")
    burns = np.asarray(delta_v).reshape(2, len(times), 3)
    curves = []
    for owner, key in enumerate(("obj1", "obj2")):
        original = case["cdm"][key]
        state_at_tca = tuple(np.r_[original["r_eci_km"], original["v_eci_km_s"]])
        state = np.array(_initial_state(state_at_tca, float(times[0])))
        for k, instant in enumerate(times):
            state[3:] += burns[owner, k] * 1e-3  # m/s to km/s
            final = k == len(times) - 1
            finish = window_s if final else times[k + 1]
            integration = _integrate(state, instant, finish, dense=final)
            state = integration.y[:, -1]
        curves.append(integration.sol)

    def relative_position(t):
        """Return controlled relative position at the requested encounter time."""
        return (curves[1](t)[:3] - curves[0](t)[:3]) * 1000

    minimum = minimize_scalar(
        lambda t: np.dot(relative_position(t), relative_position(t)),
        bounds=(-window_s, window_s),
        method="bounded",
        options={"xatol": 1e-9},
    )
    if not minimum.success:
        raise RuntimeError("Nonlinear closest-approach search failed")
    candidates = [-window_s, float(minimum.x), window_s]
    offset = min(candidates, key=lambda t: np.linalg.norm(relative_position(t)))
    covariance = (
        sum(case["private_parts"]) if "private_parts" in case else case["private"]
    )
    pc_tca = compute_pc(
        case["projector"] @ relative_position(0), covariance, case["radius"]
    )
    pc_closest = compute_pc(
        case["projector"] @ relative_position(offset), covariance, case["radius"]
    )
    distance = float(np.linalg.norm(relative_position(offset)))
    linear_mu = case["mu0"] + case["C"] @ delta_v
    return {
        "pc_nonlinear_tca": float(pc_tca),
        "pc_nonlinear_closest_fixed_plane": float(pc_closest),
        "closest_time_offset_s": float(offset),
        "closest_distance_m": distance,
        "no_mean_contact": bool(distance > case["radius"]),
        "linearization_error_m": float(
            np.linalg.norm(case["projector"] @ relative_position(0) - linear_mu)
        ),
        "validation_passed": bool(
            pc_tca <= pc_max and pc_closest <= pc_max and distance > case["radius"]
        ),
        "window_s": float(window_s),
    }


def trajectory_positions(case, dv, observation_times):
    """Propagate both spacecraft with all burns; return ECI positions in metres."""
    times = case["maneuver_times"]
    burns = np.asarray(dv).reshape(2, len(times), 3)
    positions = []
    for owner, key in enumerate(("obj1", "obj2")):
        obj = case["cdm"][key]
        initial = tuple(np.r_[obj["r_eci_km"], obj["v_eci_km_s"]])
        state = np.array(_initial_state(initial, float(times[0])))
        for k, t in enumerate(times):
            state[3:] += burns[owner, k] * 1e-3
            final = k == len(times) - 1
            solution = _integrate(
                state,
                t,
                float(observation_times[-1]) if final else times[k + 1],
                dense=final,
            )
            state = solution.y[:, -1]
        positions.append(solution.sol(observation_times)[:3].T * 1000)
    return np.asarray(positions)
