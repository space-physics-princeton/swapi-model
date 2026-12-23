"""Lookup table for the density of interstellar neutral helium."""

from __future__ import annotations

from importlib.resources import as_file, files

import numpy as np
from numpy import ndarray
from scipy.interpolate import RegularGridInterpolator


class DensityOfNeutralHeliumLookupTable:
    """Neutral helium density [cm^-3] by inflow angle [deg] and distance [au]."""

    def __init__(self, calibration_table: np.ndarray):
        angle = np.unique(calibration_table[:, 0])
        distance = np.unique(calibration_table[:, 1])

        self.grid = (angle, distance)
        values_shape = tuple(len(x) for x in self.grid)
        self.densities = np.ascontiguousarray(
            calibration_table[:, 2].reshape(values_shape)
        )
        if 360.0 not in angle:
            assert angle[0] == 0.0, "expected table to start at angle 0"
            angle_with_360 = np.append(angle, 360.0)
            self.grid = (angle_with_360, distance)
            self.densities = np.append(self.densities, self.densities[0:1], axis=0)

        self._interp = RegularGridInterpolator(
            self.grid, self.densities, bounds_error=False, fill_value=0, method="linear"
        )

    def density(self, angle: ndarray | float, distance: ndarray | float):
        if isinstance(distance, float):
            coords = np.array((angle % 360, distance))
            result = self._interp(coords)[0]
        else:
            coords = np.empty((len(distance), 2))
            coords[:, 0] = angle % 360
            coords[:, 1] = distance
            result = self._interp(coords)

        if not np.all(distance >= self.get_minimum_distance()):
            result = np.where(
                distance > self.get_minimum_distance(),
                result,
                (
                    self.density(
                        angle, np.ones_like(distance) * self.get_minimum_distance()
                    )
                    * (distance / self.get_minimum_distance())
                ),
            )

        return result

    @classmethod
    def from_bundled_file(cls) -> DensityOfNeutralHeliumLookupTable:
        """Parse the ancillary file bundled with the package."""
        with as_file(files("swapi_model") / "data") as data:
            return cls.from_file(
                data / "imap_swapi_density-of-neutral-helium-lut_20241023_v002.dat"
            )

    @classmethod
    def from_file(cls, file):
        data = np.loadtxt(file)
        return cls(data)

    def get_minimum_distance(self) -> float:
        return self.grid[1][0]
