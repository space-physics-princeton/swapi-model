"""Compare `calculate_coincidence_rate` against the independent PUI reference CSV.

The reference (`scripts/swapi/pui_xarray_reference.py` in imap_L3_processing)
integrates the same PUI forward model in solar-wind-frame velocity space, with the radial grid ending at
the exact cutoff speed so the filled-shell edge is the integration boundary
rather than a step inside the integrand. At the parameters baked into that
script, the production kernel's per-ESA-voltage coincidence rate should agree
with the precomputed reference. Agreement is sub-percent across the peak and
rising edge; it loosens to ~3% only on the deep high-voltage falloff, where
production's instrument-coordinate response collapse under-counts the
bulk-aligned geometry near its 1/sin(delta_azimuth) Jacobian singularity, and at
very low rates (covered by `atol`).
"""

import unittest
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from swapi_model.constants import ONE_AU_IN_KM, Species
from swapi_model.pickup_ion.calculate_coincidence_rate import (
    calculate_coincidence_rate,
)
from swapi_model.pickup_ion.collapsed_response_grid import (
    build_chunk_collapsed_response,
)
from swapi_model.pickup_ion.density_of_neutral_helium_lookup_table import (
    DensityOfNeutralHeliumLookupTable,
)
from swapi_model.response.calibration import SwapiResponseCalibration

_REFERENCE_CSV_PATH = (
    Path(__file__).parents[1] / "reference" / "pui-count-rate-reference.csv"
)

# Must match scripts/swapi/pui_xarray_reference.py so the production kernel is
# evaluated at the same point as the precomputed reference CSV.
_SW_SPEED_KMS = 450.0
_SW_AZIMUTH_DEG = 0.0
_SW_ELEVATION_DEG = -10.0
_CUTOFF_SPEED_KMS = 450.0
_IONIZATION_RATE_HZ = 2e-7
_HELIO_DIST_AU = 1.0
_SW_SPEED_INERTIAL_KMS = 450.0
_INFLOW_PSI_DEG = 75.0


class CalculateCoincidenceRateAgainstReferenceTest(unittest.TestCase):
    def test_matches_xarray_reference_per_voltage(self):
        reference = pd.read_csv(_REFERENCE_CSV_PATH)
        voltage_v = reference.iloc[:, 0].to_numpy()
        reference_rate_hz = reference.iloc[:, 1].to_numpy()

        lut = DensityOfNeutralHeliumLookupTable.from_bundled_file()

        # Single (sweep, step) bulk-SW vector in IMAP_SWAPI. SWAPI v̂ convention:
        # (−cos θ sin φ, −cos θ cos φ, −sin θ).
        sw_az_rad = np.radians(_SW_AZIMUTH_DEG)
        sw_el_rad = np.radians(_SW_ELEVATION_DEG)
        bulk_vec = _SW_SPEED_KMS * np.array(
            [
                -np.cos(sw_el_rad) * np.sin(sw_az_rad),
                -np.cos(sw_el_rad) * np.cos(sw_az_rad),
                -np.sin(sw_el_rad),
            ]
        )

        chunk_response = build_chunk_collapsed_response(
            calibration=SwapiResponseCalibration.from_bundled_files(),
            voltages_v=voltage_v.astype(float),
            velocity_inertial_sc=bulk_vec,
            inertial_to_swapi=np.broadcast_to(np.eye(3), (1, voltage_v.size, 3, 3)),
            epoch=datetime(2026, 1, 1),
            species=Species.HELIUM_PLUS,
            cutoff_speed_max_kms=_CUTOFF_SPEED_KMS,
        )

        production_rate_hz = calculate_coincidence_rate(
            chunk_response,
            ionization_rate=_IONIZATION_RATE_HZ,
            cutoff_speed=_CUTOFF_SPEED_KMS,
            distance=_HELIO_DIST_AU * ONE_AU_IN_KM,
            inflow_angle=_INFLOW_PSI_DEG,
            solar_wind_speed_inertial_frame=_SW_SPEED_INERTIAL_KMS,
            density_of_neutral_helium_lookup_table=lut,
        )[0]

        # rtol covers the deep-falloff collapse difference (production reads a
        # few percent low there); atol covers the low-rate tail where the two
        # quadratures' relative spread is large but absolute rates are tiny.
        np.testing.assert_allclose(
            production_rate_hz, reference_rate_hz, atol=0.1, rtol=0.03
        )


if __name__ == "__main__":
    unittest.main()
