# XRO (vendored, unchanged)

The eXtended nonlinear Recharge Oscillator of Zhao et al. (2024), version 1.0.4, by Sen Zhao.

| | |
|---|---|
| Upstream | https://github.com/senclimate/XRO |
| Commit | `502600142f96582e0f11f5a099e9728ae13bf4da` (2026-10-24) |
| Files | `XRO/__init__.py`, `core.py`, `state.py`, `stats.py`, `visual.py`, copied unchanged |
| License | CC BY 4.0, `LICENSE` here |

Zhao, S., Jin, F.-F., Stuecker, M. F., Thompson, P. R., Kug, J.-S., McPhaden, M. J., Cane, M. A., Wittenberg, A. T.,
& Cai, W. (2024). Explainable El Niño predictability from climate mode interactions. *Nature*, 630, 891-898.
https://doi.org/10.1038/s41586-024-07534-6

Zhao, S. (2024). Extended nonlinear Recharge Oscillator (XRO) model for "Explainable El Niño predictability from
climate mode interactions". Zenodo. https://doi.org/10.5281/zenodo.10681114

`enso2026/xro_forecasts.py` puts this folder on the import path and uses `XRO.core.XRO` (`fit_matrix`, `reforecast`).
