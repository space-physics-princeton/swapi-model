# swapi-model

Forward model toolbox to model how SWAPI measures particle distributions

Note: This code mirrors code in [imap_processing](https://github.com/IMAP-Science-Operations-Center/imap_processing) and [imap_L3_processing](https://github.com/IMAP-Science-Operations-Center/imap_L3_processing).
This mirror is provided for convenience in research applications.

If you use this, please cite the instrument paper [Rankin et al. 2025](https://link.springer.com/article/10.1007/s11214-025-01229-8).

Additionally, please contact H. Farooki from the SWAPI instrument team for assistance to ensure that it is used correctly:
`hafarooki@pm.me`

## Demo

- [`demos/l3a_vs_l2_solarwind.ipynb`](demos/l3a_vs_l2_solarwind.ipynb): L3a solar wind fits compared with L2 count rates
- [`demos/l3a_vs_l2_pickup_ions.ipynb`](demos/l3a_vs_l2_pickup_ions.ipynb): L3a solar wind and He+ pickup ion fits compared with L2 count rates

To run locally:
```sh
uv run --group demo jupyter lab demos
```
