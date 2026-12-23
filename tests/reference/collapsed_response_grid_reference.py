#!/usr/bin/env python3
"""Generate a dense ground-truth shell-integral reference for the collapsed
response grid (H(v', V)).

Output: tests/reference/collapsed-response-grid-reference.csv
Usage:  uv run python tests/reference/collapsed_response_grid_reference.py
"""

import math
import multiprocessing as mp
import os
from datetime import datetime
from pathlib import Path

import numba
import numpy as np
import pandas as pd
from scipy.integrate import dblquad

from swapi_model.constants import Species
from swapi_model.look_angles import cartesian_flow_to_spherical_look
from swapi_model.pickup_ion.collapsed_response_grid import (
    solar_wind_frame_speed_range,
)
from swapi_model.response.azimuthal_transmission import (
    interpolate_azimuthal_transmission,
)
from swapi_model.response.calibration import SwapiResponseCalibration
from swapi_model.response.measurement_species_response import (
    MeasurementSpeciesResponse,
    passband_center_speed,
)
from swapi_model.response.passband import interpolate_passband

_OUTPUT_PATH = Path(__file__).parent / "collapsed-response-grid-reference.csv"

_N_POINTS = 256
_ESA_VOLTAGE = 5000.0
_SPECIES = Species.HELIUM_PLUS
_MASS_PER_CHARGE = (_SPECIES.mass_kg / _SPECIES.charge_c) / (
    Species.PROTON.mass_kg / Species.PROTON.charge_c
)
_BULK_SPEED = 450.0
_BULK_AZIMUTH_DEG = 5.0
_BULK_ELEVATION_DEG = -10.0

_EFFECTIVE_AREA_CM2_TO_KM2 = 1.0 / 1e5**2
_SPEED_RATIO_MIN = 0.9
_SPEED_RATIO_MAX = 1.1


def load_response_grid(esa_voltage: float) -> MeasurementSpeciesResponse:
    """He+ response at one ESA voltage from the bundled calibration files."""
    calibration = SwapiResponseCalibration.from_bundled_files()
    passband_fit_table = calibration.passband_fit_table
    return MeasurementSpeciesResponse(
        esa_voltage=esa_voltage,
        mass_kg=_SPECIES.mass_kg,
        charge_c=_SPECIES.charge_c,
        central_speed=float(passband_center_speed(esa_voltage, _SPECIES)),
        adjusted_central_effective_area=float(
            calibration.central_effective_area_table.evaluate(
                esa_voltage, datetime(2026, 1, 1), _SPECIES
            )
        ),
        sg_passband=passband_fit_table.evaluate_passband(esa_voltage, "SG"),
        oa_passband=passband_fit_table.evaluate_passband(esa_voltage, "OA"),
        azimuthal_transmission=calibration.azimuthal_transmission,
        inertial_to_swapi=np.eye(3),
    )


def shell_integral_h(
    response_grid,
    v_prime: float,
    bulk_speed: float,
    bulk_azimuth_deg: float,
    bulk_elevation_deg: float,
) -> float:
    """H(v', V) by `dblquad` over the shell ‖v − v_sw‖ = v', split by passband
    region (sunglasses, open-aperture ±φ) for smooth adaptive convergence."""
    bulk_elevation = math.radians(bulk_elevation_deg)
    bulk_azimuth = math.radians(bulk_azimuth_deg)
    central_speed = float(response_grid.central_speed)

    # SWAPI convention: hat{v}(θ,φ) = (-cosθ sinφ, -cosθ cosφ, -sinθ).
    bulk_direction = np.array(
        [
            -math.cos(bulk_elevation) * math.sin(bulk_azimuth),
            -math.cos(bulk_elevation) * math.cos(bulk_azimuth),
            -math.sin(bulk_elevation),
        ]
    )
    velocity = bulk_speed * bulk_direction

    # cos-α band from |v|² = v_sw² + v'² + 2 v_sw v' cos α (law of cosines).
    cos_alpha_bounds = (
        (np.array([_SPEED_RATIO_MIN, _SPEED_RATIO_MAX]) * central_speed) ** 2
        - bulk_speed**2
        - v_prime**2
    ) / (2.0 * bulk_speed * v_prime)
    if cos_alpha_bounds[0] >= 1.0 or cos_alpha_bounds[1] <= -1.0:
        return 0.0
    alpha_max, alpha_min = np.arccos(np.clip(cos_alpha_bounds, -1.0, 1.0))

    # Right-handed orthonormal frame with bulk_direction as polar axis.
    e_in_xy = np.array([-math.cos(bulk_azimuth), math.sin(bulk_azimuth), 0.0])
    rotation = np.column_stack(
        [e_in_xy, np.cross(bulk_direction, e_in_xy), bulk_direction]
    )

    def integrate(passband, azimuth_min_deg, azimuth_max_deg):
        return dblquad(
            lambda alpha, beta: _shell_integrand(
                alpha,
                beta,
                velocity,
                rotation,
                v_prime,
                response_grid,
                passband,
                azimuth_min_deg,
                azimuth_max_deg,
            ),
            0.0,
            2.0 * math.pi,
            alpha_min,
            alpha_max,
            epsabs=1e-13,
            epsrel=1e-3,
        )[0]

    return (
        integrate(response_grid.sg_passband, -20.0, 20.0)
        + integrate(response_grid.oa_passband, 20.0, 180.0)
        + integrate(response_grid.oa_passband, -180.0, -20.0)
    )


@numba.njit
def _shell_integrand(
    alpha,
    beta,
    velocity,
    rotation,
    v_prime,
    response_grid,
    passband,
    azimuth_min_deg,
    azimuth_max_deg,
):
    # `alpha`: polar angle on the shell from bulk-velocity direction;
    #   caller restricts to the α-band where the shell crosses
    #   |v|/v_0 ∈ [SPEED_RATIO_MIN, SPEED_RATIO_MAX].
    # `beta`: azimuth around bulk-velocity direction, ∈ [0, 2π].
    # `passband`/azimuth window: caller picks one region so the integrand is
    #   smooth (returns 0 outside the window).
    sin_alpha = math.sin(alpha)
    local_x = sin_alpha * math.cos(beta)
    local_y = sin_alpha * math.sin(beta)
    local_z = math.cos(alpha)
    shell_x = (
        rotation[0, 0] * local_x + rotation[0, 1] * local_y + rotation[0, 2] * local_z
    )
    shell_y = (
        rotation[1, 0] * local_x + rotation[1, 1] * local_y + rotation[1, 2] * local_z
    )
    shell_z = (
        rotation[2, 0] * local_x + rotation[2, 1] * local_y + rotation[2, 2] * local_z
    )
    vx = velocity[0] + v_prime * shell_x
    vy = velocity[1] + v_prime * shell_y
    vz = velocity[2] + v_prime * shell_z
    speed, azimuth_deg, elevation_deg = cartesian_flow_to_spherical_look(vx, vy, vz)
    if not (azimuth_min_deg <= azimuth_deg <= azimuth_max_deg):
        return 0.0
    effective_area = (
        response_grid.adjusted_central_effective_area
        * _EFFECTIVE_AREA_CM2_TO_KM2
        * interpolate_passband(
            passband, elevation_deg, speed / response_grid.central_speed
        )
        * interpolate_azimuthal_transmission(
            response_grid.azimuthal_transmission, azimuth_deg
        )
    )
    # H is an angular integral (docs convention); dα dβ comes from dblquad, so
    # only the sin α solid-angle factor is multiplied in here.
    d3v = sin_alpha
    return speed * effective_area * d3v


_WORKER_RESPONSE_GRID = None


def _worker_init(response_grid):
    global _WORKER_RESPONSE_GRID
    _WORKER_RESPONSE_GRID = response_grid


def _worker_compute(v_prime):
    return shell_integral_h(
        _WORKER_RESPONSE_GRID,
        v_prime=float(v_prime),
        bulk_speed=_BULK_SPEED,
        bulk_azimuth_deg=_BULK_AZIMUTH_DEG,
        bulk_elevation_deg=_BULK_ELEVATION_DEG,
    )


def main():
    print(f"Loading SWAPI response at V={_ESA_VOLTAGE}...", flush=True)
    response_grid = load_response_grid(_ESA_VOLTAGE)

    v_prime_min, v_prime_max = solar_wind_frame_speed_range(
        response_grid.central_speed, _BULK_SPEED
    )
    v_prime_grid = np.linspace(v_prime_min, v_prime_max, _N_POINTS)

    n_workers = max(1, (os.cpu_count() or 2) - 1)
    print(
        f"Computing {_N_POINTS}-point shell integral (v' ∈ "
        f"[{v_prime_min:.3f}, {v_prime_max:.3f}] km/s) at "
        f"bulk=({_BULK_SPEED}, {_BULK_AZIMUTH_DEG}°, {_BULK_ELEVATION_DEG}°) "
        f"across {n_workers} workers...",
        flush=True,
    )
    h_values = np.empty(_N_POINTS, dtype=float)
    ctx = mp.get_context("spawn")
    with ctx.Pool(
        processes=n_workers,
        initializer=_worker_init,
        initargs=(response_grid,),
    ) as pool:
        for i, h in enumerate(pool.imap(_worker_compute, v_prime_grid, chunksize=1)):
            h_values[i] = h
            if (i + 1) % 16 == 0 or i == _N_POINTS - 1:
                print(
                    f"  {i + 1:>3}/{_N_POINTS}  v'={v_prime_grid[i]:.3f}  H={h:.6e}",
                    flush=True,
                )

    df = pd.DataFrame({"v_prime_kms": v_prime_grid, "h_truth_km3_per_s": h_values})

    header = (
        f"# Collapsed-response-grid shell integral H(v', V), dblquad reference.\n"
        f"# esa_voltage={_ESA_VOLTAGE} V, mass_per_charge={_MASS_PER_CHARGE} m_p/e\n"
        f"# bulk_speed={_BULK_SPEED} km/s, "
        f"bulk_azimuth={_BULK_AZIMUTH_DEG} deg, "
        f"bulk_elevation={_BULK_ELEVATION_DEG} deg\n"
        f"# N_POINTS={_N_POINTS}\n"
    )
    with open(_OUTPUT_PATH, "w") as f:
        f.write(header)
        df.to_csv(f, index=False)
    print(f"Saved {_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
