from importlib.resources import as_file, files

import numpy as np
import pandas as pd
import pytest

from swapi_model.response.azimuthal_transmission import (
    AzimuthalTransmissionTable,
    interpolate_azimuthal_transmission,
)


def test_interpolate_azimuthal_transmission_matches_expected():
    target_azimuths = np.linspace(-720, 720)
    with as_file(files("swapi_model") / "data") as data:
        path = data / "imap_swapi_azimuthal-transmission_20250924_v001.csv"
        df = pd.read_csv(path).fillna(0)
        instance = AzimuthalTransmissionTable.from_csv(path)
    actual = np.stack(
        [interpolate_azimuthal_transmission(instance, x) for x in target_azimuths]
    )
    expected = np.interp(
        x=np.abs((target_azimuths + 180) % 360 - 180),
        xp=df.abs_azimuth.values,
        fp=df.transmission.values,
    )
    assert actual == pytest.approx(expected)
