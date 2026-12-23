"""Collapse the SWAPI response into a matrix for a fixed SW-frame speed grid."""

from __future__ import annotations

import math
from datetime import datetime
from typing import NamedTuple

import numba
import numpy as np
from numpy.typing import NDArray

from swapi_model.constants import Species
from swapi_model.look_angles import cartesian_flow_to_spherical_look
from swapi_model.pickup_ion.uniform_speed_grid import UniformSpeedGrid
from swapi_model.response.azimuthal_transmission import (
    interpolate_azimuthal_transmission,
)
from swapi_model.response.calibration import SwapiResponseCalibration
from swapi_model.response.measurement_species_response import (
    MeasurementSpeciesResponse,
    passband_center_speed,
)
from swapi_model.response.passband import interpolate_passband


class ChunkCollapsedResponse(NamedTuple):
    speed_grid: UniformSpeedGrid  # shared v' grid of N cells
    bin_weights: NDArray[
        float
    ]  # (n_sweeps, n_steps, N); count_rate = bin_weights @ f(v')


class CollapsedResponseGrid(NamedTuple):
    speed_in_sw_frame: NDArray[float]  # (N,) v' samples
    values: NDArray[float]  # (N,) H(v', V) [km^3/s] at each v'


_ELEVATION_RESOLUTION = 32
_SPEED_RATIO_RESOLUTION = 32


def build_chunk_collapsed_response(
    calibration: SwapiResponseCalibration,
    voltages_v: NDArray,
    velocity_inertial_sc: NDArray,
    inertial_to_swapi: NDArray,
    epoch: datetime,
    species: Species,
    cutoff_speed_max_kms: float,
) -> ChunkCollapsedResponse:
    """
    Build the collapsed response for a chunk.

    Parameters
    ----------
    calibration : SwapiResponseCalibration
        Instrument calibration data.
    voltages_v : numpy.ndarray
        ESA voltage magnitude (in volts) of each step (n_steps,).
    velocity_inertial_sc : numpy.ndarray
        Bulk solar wind velocity relative to the spacecraft in the inertial frame in
        km/s (3,).
    inertial_to_swapi : numpy.ndarray
        Rotation matrix from an inertial frame to the SWAPI frame of each measurement
        (n_sweeps, n_steps, 3, 3).
    epoch : datetime.datetime
        UTC time of the chunk, used for the relative efficiency.
    species : Species
        Ion species.
    cutoff_speed_max_kms : float
        Upper end of the solar wind frame speed grid in km/s. The cutoff speeds
        passed to ``calculate_coincidence_rate`` should be below this.

    Returns
    -------
    ChunkCollapsedResponse
        The collapsed response for the chunk.
    """
    voltages_v = np.asarray(voltages_v, dtype=float)
    # fixed dtype and layout avoid numba recompilation of _collapse_response
    rotations = np.array(inertial_to_swapi, dtype=float, order="C")
    n_sweeps, n_steps, _, _ = rotations.shape
    if voltages_v.shape != (n_steps,):
        raise ValueError(
            f"voltages_v shape {voltages_v.shape} must match n_steps={n_steps}"
        )
    bulk_sw_per_bin_kms = rotations @ np.asarray(velocity_inertial_sc, dtype=float)
    central_speeds = passband_center_speed(voltages_v, species)
    areas = calibration.central_effective_area_table.evaluate(
        voltages_v, np.full(n_steps, epoch), species
    )
    passband_fit_table = calibration.passband_fit_table

    speed_grid = UniformSpeedGrid(cutoff_speed_max_kms)
    integration_weights = speed_grid.spherical_shell_integration_weights

    bin_weights = np.zeros((n_sweeps, n_steps, speed_grid.size))
    for sweep_index in range(n_sweeps):
        for step_index in range(n_steps):
            voltage = float(voltages_v[step_index])
            bulk_vec = bulk_sw_per_bin_kms[sweep_index, step_index]
            bulk_speed, bulk_azimuth_deg, bulk_elevation_deg = (
                cartesian_flow_to_spherical_look(bulk_vec[0], bulk_vec[1], bulk_vec[2])
            )
            response_grid = MeasurementSpeciesResponse(
                esa_voltage=voltage,
                mass_kg=float(species.mass_kg),
                charge_c=float(species.charge_c),
                central_speed=float(central_speeds[step_index]),
                adjusted_central_effective_area=float(areas[step_index]),
                sg_passband=passband_fit_table.evaluate_passband(voltage, "SG"),
                oa_passband=passband_fit_table.evaluate_passband(voltage, "OA"),
                azimuthal_transmission=calibration.azimuthal_transmission,
                inertial_to_swapi=rotations[sweep_index, step_index],
            )
            collapsed = build_collapsed_response_grid(
                response_grid,
                bulk_speed,
                bulk_azimuth_deg,
                bulk_elevation_deg,
                speed_in_sw_frame=speed_grid.centers,
            )
            bin_weights[sweep_index, step_index, :] = (
                collapsed.values * integration_weights
            )

    return ChunkCollapsedResponse(speed_grid=speed_grid, bin_weights=bin_weights)


def build_collapsed_response_grid(
    response_grid: MeasurementSpeciesResponse,
    bulk_speed: float,
    bulk_azimuth: float,
    bulk_elevation: float,
    speed_in_sw_frame: NDArray,
) -> CollapsedResponseGrid:
    speed_in_sw_frame = np.asarray(speed_in_sw_frame, dtype=float)
    if speed_in_sw_frame.ndim != 1:
        raise ValueError(
            f"speed_in_sw_frame shape {speed_in_sw_frame.shape} must be 1D"
        )

    v_prime_min, v_prime_max = solar_wind_frame_speed_range(
        response_grid.central_speed, float(bulk_speed)
    )
    i_start = int(np.searchsorted(speed_in_sw_frame, v_prime_min, side="left"))
    i_end = int(np.searchsorted(speed_in_sw_frame, v_prime_max, side="right"))

    values = np.zeros_like(speed_in_sw_frame)
    if i_end > i_start:
        values[i_start:i_end] = _collapse_response(
            speed_in_sw_frame[i_start:i_end],
            response_grid,
            bulk_speed,
            bulk_azimuth,
            bulk_elevation,
        )

    return CollapsedResponseGrid(speed_in_sw_frame=speed_in_sw_frame, values=values)


def solar_wind_frame_speed_range(
    central_speed_kms: float, bulk_speed_kms: float
) -> tuple[float, float]:
    v_prime_min = max(
        0.0,
        0.9 * central_speed_kms - bulk_speed_kms,
        bulk_speed_kms - 1.1 * central_speed_kms,
    )
    v_prime_max = 1.1 * central_speed_kms + bulk_speed_kms
    return v_prime_min, v_prime_max


@numba.njit(fastmath=True)
def _collapse_response(
    speed_in_sw_frame: NDArray,
    response_grid: MeasurementSpeciesResponse,
    bulk_speed: float,
    bulk_azimuth: float,
    bulk_elevation: float,
):
    central_effective_area_km2 = (
        response_grid.adjusted_central_effective_area / 1e5**2  # cm^2 -> km^2
    )
    central_speed = float(response_grid.central_speed)
    cos_bulk_elevation = math.cos(math.radians(bulk_elevation))
    sin_bulk_elevation = math.sin(math.radians(bulk_elevation))

    elevation_points = np.linspace(-15, 15, _ELEVATION_RESOLUTION)
    speed_ratio_points = np.linspace(0.9, 1.1, _SPEED_RATIO_RESOLUTION)
    delta_elevation = math.radians(elevation_points[1] - elevation_points[0])
    delta_speed = central_speed * (speed_ratio_points[1] - speed_ratio_points[0])

    integral = np.zeros_like(speed_in_sw_frame)

    for elevation in elevation_points:
        cos_elevation = math.cos(math.radians(elevation))
        sin_elevation = math.sin(math.radians(elevation))
        for speed_ratio in speed_ratio_points:
            speed = central_speed * speed_ratio
            sg_passband_value = interpolate_passband(
                response_grid.sg_passband, elevation, speed_ratio
            )
            oa_passband_value = interpolate_passband(
                response_grid.oa_passband, elevation, speed_ratio
            )

            if oa_passband_value < 1e-3 and sg_passband_value < 1e-3:
                continue

            cell_coeff = (
                delta_speed
                * delta_elevation
                * speed**2
                * central_effective_area_km2
                / (bulk_speed * cos_bulk_elevation)
            )

            for i in range(speed_in_sw_frame.shape[0]):
                v_prime = speed_in_sw_frame[i]
                cos_angle = (speed**2 + bulk_speed**2 - v_prime**2) / (
                    2.0 * speed * bulk_speed
                )

                cos_delta_azimuth = (cos_angle - sin_elevation * sin_bulk_elevation) / (
                    cos_elevation * cos_bulk_elevation
                )

                if abs(cos_delta_azimuth) >= 1.0 - 1e-5:
                    continue

                sin_delta_azimuth = math.sqrt(1.0 - cos_delta_azimuth**2)
                delta_azimuth = math.degrees(math.acos(cos_delta_azimuth))
                integrand_coeff = cell_coeff / (v_prime * sin_delta_azimuth)
                for azimuth in (
                    bulk_azimuth - delta_azimuth,
                    bulk_azimuth + delta_azimuth,
                ):
                    passband_value = (
                        oa_passband_value if abs(azimuth) > 20.0 else sg_passband_value
                    )
                    transmission = interpolate_azimuthal_transmission(
                        response_grid.azimuthal_transmission, azimuth
                    )
                    integral[i] += integrand_coeff * passband_value * transmission

    return integral
