"""Shared helpers."""

import re
from datetime import date, datetime, timedelta
from functools import cache
from pathlib import Path

import imap_data_access
import numpy as np
import pandas as pd
import requests
import spiceypy
from spacepy import pycdf

from swapi_model.constants import SWEEP_CADENCE_SECONDS

imap_data_access.config["DATA_DIR"] = Path(__file__).parent / "data"


def load_l3a_protons(time: str | pd.Timestamp) -> dict[str, np.ndarray]:
    """Load the proton solar wind moments for the target time.

    The one-minute fit with the nearest center time is selected.

    Args:
        time: Target time.

    Returns:
        L3a proton solar wind moments.
    """
    return _load_l3a_moments(time, "proton-sw")


def load_l3a_alphas(time: str | pd.Timestamp) -> dict[str, np.ndarray]:
    """Load the alpha solar wind moments for the target time.

    The one-minute fit with the nearest center time is selected.

    Args:
        time: Target time.

    Returns:
        L3a alpha solar wind moments.
    """
    return _load_l3a_moments(time, "alpha-sw")


def load_l3a_pickup_ions(time: str | pd.Timestamp) -> dict[str, np.ndarray]:
    """Load the He+ pickup ion fit for the target time.

    The ten-minute fit with the nearest center time is selected.

    Args:
        time: Target time.

    Returns:
        L3a He+ pickup ion fit parameters and moments.
    """
    return _load_l3a_moments(time, "pui-he")


def _load_l3a_moments(
    time: str | pd.Timestamp, descriptor: str
) -> dict[str, np.ndarray]:
    # load nearest l3a moments for given species
    time = pd.Timestamp(time).to_pydatetime()
    day = _load_cdf_dict(time.date(), "l3a", descriptor)
    nearest = np.argmin(np.abs(day["epoch"] - time))
    return {name: values[nearest] for name, values in day.items()}


def load_l2_data(
    center_time: str | pd.Timestamp, n_sweeps: int
) -> dict[str, np.ndarray]:
    """Load the L2 data of consecutive sweeps centered on the target time.

    Args:
        center_time: Window center.
        n_sweeps: Window width in number of sweeps.

    Returns:
        The L2 data.

    Raises:
        ValueError: If the L2 epochs do not match n_sweeps evenly spaced sweeps
            centered on center_time.
    """
    center_time = pd.Timestamp(center_time).to_pydatetime()
    day = _load_cdf_dict(center_time.date(), "l2", "sci")
    half_width = timedelta(seconds=n_sweeps * SWEEP_CADENCE_SECONDS / 2)
    in_window = np.abs(day["epoch"] - center_time) < half_width
    
    # validate timestamps
    epochs = day["epoch"][in_window]
    offsets = (np.arange(n_sweeps) - (n_sweeps - 1) / 2) * SWEEP_CADENCE_SECONDS
    expected = center_time + offsets * timedelta(seconds=1)
    tolerance = timedelta(seconds=0.01)
    if len(epochs) != n_sweeps or np.any(np.abs(epochs - expected) > tolerance):
        raise ValueError(
            f"Invalid {n_sweeps}-sweep window centered at {center_time}."
        )

    l2_data = {name: values[in_window] for name, values in day.items()}
    l2_data["sci_start_time"] = np.array(
        [datetime.fromisoformat(start) for start in l2_data["sci_start_time"]]
    )
    return l2_data


def load_spice(
    min_time: str | pd.Timestamp, max_time: str | pd.Timestamp
) -> list[str]:
    """Download and furnish the SPICE kernels.

    Be advised that the first time this is called, you can expect a ~1 GB
    download.

    Args:
        min_time: Earliest time to cover.
        max_time: Latest time to cover.

    Returns:
        File names of the loaded kernels.
    """
    metakernel = requests.get(
        f"{imap_data_access.config['DATA_ACCESS_URL']}/metakernel",
        params={
            "start_time": f"{pd.Timestamp(min_time):%Y%m%d}",
            "end_time": f"{pd.Timestamp(max_time):%Y%m%d}",
        },
    )
    metakernel.raise_for_status()
    spiceypy.kclear()
    kernels = re.findall(r"'\w+/(.+)'", metakernel.text)
    for file_name in kernels:
        spiceypy.furnsh(str(imap_data_access.download(file_name)))
    return kernels


@cache
def _load_cdf_dict(
    date: date, data_level: str, descriptor: str
) -> dict[str, np.ndarray]:
    day = date.strftime("%Y%m%d")
    files = imap_data_access.query(
        instrument="swapi",
        data_level=data_level,
        descriptor=descriptor,
        start_date=day,
        end_date=day,
        version="latest",
    )
    if not files:
        raise ValueError(f"No SWAPI {data_level} {descriptor} file for {day}.")
    path = imap_data_access.download(files[0]["file_path"])
    with pycdf.CDF(str(path)) as cdf:
        variables = {name: var[...] for name, var in cdf.items() if var.rv()}
        for name, values in variables.items():
            if values.dtype.kind == "f":
                values[np.isclose(values, cdf[name].attrs["FILLVAL"])] = np.nan
    return variables
