"""Timestamps of the individual ESA steps within a SWAPI sweep."""

from datetime import datetime, timedelta

from swapi_model.constants import (
    NUM_ENERGY_STEPS,
    SWAPI_LIVETIME,
    SWEEP_CADENCE_SECONDS,
)


def sweep_measurement_times(sweep_start: datetime) -> list[datetime]:
    """
    Compute the measurement times for each ESA step within a sweep.

    To associate measurements with the spacecraft orientation at the time the
    measurement was taken, it is necessary to evaluate the exact time each
    measurement was taken. The start time for step ``i`` in ``[0, 71]`` is given
    by::

        t_start[i] = t_start + i * (12 / 72) s

    Counts accumulate during the 145 ms livetime at the end of each
    12 / 72 s ~= 166.67 ms step. The flight software ensures that the beginning
    and end of this window is consistent to within a few milliseconds. The
    measurement time ``t[i]`` of each ESA step is set to the center of that
    livetime::

        t[i] = t_start + (i + 1) * 166.67 ms - 145 ms / 2

    Parameters
    ----------
    sweep_start : datetime.datetime
        Start time of the sweep.

    Returns
    -------
    measurement_times : list[datetime.datetime]
        Measurement times for the 72 steps in the sweep.
    """
    step_period_s = SWEEP_CADENCE_SECONDS / NUM_ENERGY_STEPS
    return [
        sweep_start + timedelta(seconds=(i + 1) * step_period_s - SWAPI_LIVETIME / 2)
        for i in range(NUM_ENERGY_STEPS)
    ]
