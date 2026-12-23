import pytest

from swapi_model.response.calibration import SwapiResponseCalibration


@pytest.fixture(scope="session")
def swapi_calibration() -> SwapiResponseCalibration:
    return SwapiResponseCalibration.from_bundled_files()
