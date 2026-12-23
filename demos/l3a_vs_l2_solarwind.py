# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "imap-data-access",
#     "marimo>=0.23.11",
#     "matplotlib",
#     "numpy",
#     "pandas",
#     "requests",
#     "spacepy",
#     "spiceypy",
#     "swapi-model @ git+https://github.com/space-physics-princeton/swapi-model",
# ]
# ///

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")

with app.setup:
    import common
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import spiceypy

    from swapi_model.constants import NOMINAL_K_FACTOR, Species
    from swapi_model.maxwellian.builder import maxwellian_model
    from swapi_model.response.calibration import SwapiResponseCalibration
    from swapi_model.response.deadtime import simulate_deadtime
    from swapi_model.response.measurement_times import sweep_measurement_times


@app.cell
def _():
    time = mo.ui.text(value="2026-01-15T12:00:00", label="Time (UTC)")
    time
    return (time,)


@app.cell
def _(time):
    protons = common.load_l3a_protons(time.value)
    alphas = common.load_l3a_alphas(time.value)
    l2_data = common.load_l2_data(protons)

    times = np.array(
        [sweep_measurement_times(start) for start in l2_data["sci_start_time"]]
    )
    common.load_spice(times.min(), times.max())
    rtn_to_swapi = np.array(
        [
            spiceypy.pxform("IMAP_RTN", "IMAP_SWAPI", spiceypy.str2et(t.isoformat()))
            for t in times.ravel()
        ]
    )
    return alphas, l2_data, protons, rtn_to_swapi, times


@app.cell
def _(alphas, l2_data, protons, rtn_to_swapi, times):
    energy = l2_data["esa_energy"]
    calibration = SwapiResponseCalibration.from_bundled_files()

    def model_count_rates(species, moments):
        model = maxwellian_model(
            esa_voltages=energy.ravel() / NOMINAL_K_FACTOR,
            epochs=times.ravel(),
            species=species,
            inertial_to_swapi=rtn_to_swapi,
            calibration=calibration,
        )
        rates, _ = model(
            density=moments["density"],
            temperature=moments["temperature"],
            velocity_inertial_sc=moments["velocity_rtn"],
        )
        return rates.reshape(energy.shape)

    ideal_proton_rate = model_count_rates(Species.PROTON, protons)
    ideal_alpha_rate = model_count_rates(Species.ALPHA, alphas)
    proton_rate = simulate_deadtime(ideal_proton_rate)
    alpha_rate = simulate_deadtime(ideal_alpha_rate)
    total_rate = simulate_deadtime(ideal_proton_rate + ideal_alpha_rate)
    return alpha_rate, energy, proton_rate, total_rate


@app.cell
def _(alpha_rate, energy, l2_data, proton_rate, protons, total_rate):
    l2_rate = l2_data["swp_coin_rate"]
    l2_error = np.stack(
        [
            l2_data["swp_coin_rate_stat_uncert_minus"],
            l2_data["swp_coin_rate_stat_uncert_plus"],
        ]
    )
    center_time = protons["epoch"]
    n = len(l2_rate)

    # each sweep has 1 throw-away step, 62 coarse steps followed by 9 fine steps
    coarse, fine = slice(1, 63), slice(63, 72)
    steps = np.arange(72)

    fig = plt.figure(figsize=(11, 9), layout="constrained")
    fig.suptitle(
        "SWAPI Solar Wind Fit Model vs. Measurements, "
        f"{center_time:%Y-%m-%d %H:%M:%S} UTC"
    )
    top, middle, bottom = fig.subfigures(3, height_ratios=[1, 1, 1.3])
    mean_ax = top.subplots()
    sweep_axes = middle.subplots(1, n, sharey=True)
    coarse_ax, fine_ax = bottom.subplots(1, 2, sharex=True, sharey=True)

    l2_style = {"fmt": ".", "ms": 4, "lw": 0.6, "color": "0.5", "label": "L2"}
    proton_style = {"color": "tab:blue", "label": "Proton model"}
    alpha_style = {"color": "tab:red", "label": "Alpha model"}
    total_style = {"color": "k", "lw": 1, "ls": "--", "label": "Total model"}
    log_rate_axis = {"yscale": "log", "ylim": (1, 3 * np.nanmax(l2_rate))}
    sweep_colors = ["#e08a00", "#1b9e77", "#e377c2", "#5e3c99", "#8c6d1f"]

    # Top row: coarse steps
    x = energy.mean(axis=0)[coarse]
    l2_mean = l2_rate[:, coarse].mean(axis=0)
    l2_mean_error = np.sqrt((l2_error[:, :, coarse] ** 2).mean(axis=1) / n)
    mean_ax.errorbar(x, l2_mean, l2_mean_error, **l2_style)
    mean_ax.plot(x, proton_rate[:, coarse].mean(axis=0), **proton_style)
    mean_ax.plot(x, alpha_rate[:, coarse].mean(axis=0), **alpha_style)
    mean_ax.plot(x, total_rate[:, coarse].mean(axis=0), **total_style)
    mean_ax.set(title="Sweep mean", xscale="log", **log_rate_axis)
    mean_ax.set(xlabel="Energy per charge [eV/q]", ylabel="Rate [counts/s]")
    energy_ticks = [100, 200, 500, 1000, 2000, 5000, 10000, 20000]
    mean_ax.set_xticks(energy_ticks, energy_ticks)
    mean_ax.legend(fontsize=8)

    # Middle row: one panel per sweep
    for i, ax in enumerate(sweep_axes):
        ax.axvspan(62.5, 71.5, color="0.92")
        ax.errorbar(steps[1:], l2_rate[i, 1:], l2_error[:, i, 1:], **l2_style)
        ax.plot(steps[1:], proton_rate[i, 1:], **proton_style)
        ax.plot(steps[1:], alpha_rate[i, 1:], **alpha_style)
        ax.plot(steps[1:], total_rate[i, 1:], **total_style)
        ax.set_title(f"Sweep {i + 1}", color=sweep_colors[i])
        # energy decreases with step, so reverse the axis to put low energy left
        ax.set(xlim=(71.5, 0.5), xticks=range(10, 71, 10), **log_rate_axis)
        ax.set_xlabel("ESA step")
    sweep_axes[0].set_ylabel("Rate [counts/s]")

    # Bottom row: measurements and proton model near the peak
    peak_step = steps[coarse][np.argmax(l2_mean)]
    coarse_peak = steps[peak_step - 2 : peak_step + 3]
    for i in range(n):
        color = sweep_colors[i]
        x = energy[i, coarse_peak]
        error = l2_error[:, i, coarse_peak]
        coarse_ax.errorbar(x, l2_rate[i, coarse_peak], error, fmt="o", color=color)
        coarse_ax.plot(x, proton_rate[i, coarse_peak], color=color)

        # some fine steps can be far below the peak energy, so leave those out
        fine_peak = steps[fine][energy[i, fine] > 100]
        x = energy[i, fine_peak]
        error = l2_error[:, i, fine_peak]
        fine_ax.errorbar(x, l2_rate[i, fine_peak], error, fmt="o", color=color)
        fine_ax.plot(x, proton_rate[i, fine_peak], color=color)
    coarse_ax.set(title="Proton peak, coarse steps", ylabel="Rate [counts/s]")
    coarse_ax.set_xlabel("Energy per charge [eV/q]")
    fine_ax.set(title="Proton peak, fine steps", xlabel="Energy per charge [eV/q]")

    for ax in fig.axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color="0.9")
    fig
    return


if __name__ == "__main__":
    app.run()
