from datetime import datetime

import pytest

from swapi_model.constants import SWAPI_LIVETIME
from swapi_model.response.measurement_times import sweep_measurement_times


def test_sweep_measurement_times():
    sweep_start = datetime(2026, 1, 1)
    times = sweep_measurement_times(sweep_start)

    assert len(times) == 72
    step_spacing = 12 / 72
    ramp_up_s = step_spacing - SWAPI_LIVETIME
    livetime_center_offset = SWAPI_LIVETIME / 2
    for bin_index, time in enumerate(times):
        assert isinstance(time, datetime)

        # center of the livetime that follows the voltage ramp-up.
        seconds_into_sweep = (
            bin_index * step_spacing + ramp_up_s + livetime_center_offset
        )
        elapsed = (time - sweep_start).total_seconds()
        assert elapsed == pytest.approx(seconds_into_sweep, rel=0, abs=1e-6)
