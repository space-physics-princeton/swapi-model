from datetime import datetime, timedelta

import pytest

from swapi_model.constants import Species


def test_central_effective_area(swapi_calibration):
    table = swapi_calibration.central_effective_area_table
    epoch = datetime(2026, 1, 1)

    proton_1k = table.evaluate(1000 / 1.89, epoch, Species.PROTON)
    assert proton_1k == pytest.approx(0.38, rel=0.5 / 100)

    alpha_1k_per_q = table.evaluate(1000 / 1.89, epoch, Species.ALPHA)
    assert alpha_1k_per_q == pytest.approx(0.38 * 1.05, rel=0.5 / 100)

    min_tabulated_voltage = 53.18792553
    at_min = table.evaluate(min_tabulated_voltage, epoch, Species.PROTON)
    below_min = table.evaluate(min_tabulated_voltage / 2, epoch, Species.PROTON)
    assert below_min == pytest.approx(at_min)

    max_tabulated_voltage = 10512.34043
    at_max = table.evaluate(max_tabulated_voltage, epoch, Species.PROTON)
    above_max = table.evaluate(max_tabulated_voltage * 2, epoch, Species.PROTON)
    assert above_max == pytest.approx(at_max)


def test_relative_efficiency_changes_at_table_epoch(swapi_calibration):
    table = swapi_calibration.central_effective_area_table
    change = datetime(2025, 11, 8, 16, 43, 39, 134959)
    epochs = [change - timedelta(microseconds=1), change]

    before, after = table.evaluate([1000.0, 1000.0], epochs, Species.PROTON)
    assert before / after == pytest.approx(0.0882)
