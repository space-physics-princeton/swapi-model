"""The calibration tables used for the SWAPI forward model."""

from __future__ import annotations

from dataclasses import dataclass
from importlib.resources import as_file, files
from pathlib import Path

from swapi_model.response.azimuthal_transmission import AzimuthalTransmissionTable
from swapi_model.response.central_effective_area import CentralEffectiveAreaTable
from swapi_model.response.passband_fit import PassbandFitTable


@dataclass(frozen=True)
class SwapiResponseCalibration:
    """
    A bundle of SWAPI calibration data needed by the forward model.

    Attributes
    ----------
    passband_fit_table : PassbandFitTable
        Passband calibration data.
    central_effective_area_table : CentralEffectiveAreaTable
        Central effective area calibration data.
    azimuthal_transmission : AzimuthalTransmissionTable
        Azimuthal transmission calibration data.
    """

    passband_fit_table: PassbandFitTable
    central_effective_area_table: CentralEffectiveAreaTable
    azimuthal_transmission: AzimuthalTransmissionTable

    @classmethod
    def from_bundled_files(cls) -> SwapiResponseCalibration:
        """
        Parse the ancillary files bundled with the package.

        Returns
        -------
        SwapiResponseCalibration
            The calibration data.
        """
        with as_file(files("swapi_model") / "data") as data:
            return cls.from_files(
                passband_fit_coefficients_path=data
                / "imap_swapi_passband-fit-coefficients_20250924_v001.csv",
                central_effective_area_path=data
                / "imap_swapi_central-effective-area_20250924_v001.csv",
                efficiency_path=data / "imap_swapi_efficiency-lut_20241020_v002.dat",
                azimuthal_transmission_path=data
                / "imap_swapi_azimuthal-transmission_20250924_v001.csv",
            )

    @classmethod
    def from_files(
        cls,
        *,
        passband_fit_coefficients_path: Path,
        central_effective_area_path: Path,
        efficiency_path: Path,
        azimuthal_transmission_path: Path,
    ) -> SwapiResponseCalibration:
        """
        Parse the ancillary files.

        Parameters
        ----------
        passband_fit_coefficients_path : pathlib.Path
            The ``passband-fit-coefficients`` ancillary file path.
        central_effective_area_path : pathlib.Path
            The ``central-effective-area`` ancillary file path.
        efficiency_path : pathlib.Path
            The ``efficiency-lut`` ancillary file path.
        azimuthal_transmission_path : pathlib.Path
            The ``azimuthal-transmission`` ancillary file path.

        Returns
        -------
        SwapiResponseCalibration
            The calibration data.
        """
        return cls(
            passband_fit_table=PassbandFitTable.from_csv(
                path=passband_fit_coefficients_path
            ),
            central_effective_area_table=CentralEffectiveAreaTable.from_files(
                central_effective_area_path=central_effective_area_path,
                efficiency_path=efficiency_path,
            ),
            azimuthal_transmission=AzimuthalTransmissionTable.from_csv(
                path=azimuthal_transmission_path
            ),
        )
