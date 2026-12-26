# Soiling–thermal–degradation model for utility-scale photovoltaics

Model and analysis code for the manuscript *When does soiling-induced heating
matter? Bounding the soiling–thermal–degradation coupling in utility-scale
photovoltaics* (Solar Energy, manuscript SEJ-D-26-04142, second revision).

Author: Abu Hena MD Shatil, American International University-Bangladesh.

## Requirements

```
pip install -r requirements.txt
```

Python 3.11 or later, with the package versions in requirements.txt.

## Layout

```
data/       Four PVGIS typical-meteorological-year files, 8760 hourly records each
src/        Analysis and figure scripts
output/     Intermediate results written by the scripts, and the printed output
            of each script from a reference run (reference_<script>.txt)
figures/    Figure output, named by manuscript figure number
```

## Reproducing the results

All scripts are run from within `src/`:

```
cd src
python results_main.py
python supporting_analyses.py
python thermal_correction.py
python deposit_calibration.py
python field_comparison.py
python seasonality_and_technology.py
python sensitivity.py
python economic_results.py
python parameter_search.py
python figure_workflow.py
python figures_main.py
python figure_seasonal_technology.py
python figure_graphical_abstract.py
```

`sensitivity.py` must run before `figures_main.py`, which reads
`output/sensitivity.json`. Everything except `parameter_search.py` takes a few
minutes. The search takes about half an hour per site on one processor core;
sites can be named on the command line and run in parallel.

## Where each result comes from

| Script | Manuscript item |
|---|---|
| `coupled_model.py` | Shared model: temperature, degradation and NPV, averaged over all cleaning-cycle start offsets |
| `results_main.py` | Table 2 (sites); Table 4 (temperature rise by absorptance); Table 6 (Arrhenius multipliers); Table 8 (field-equivalent anchor) |
| `supporting_analyses.py` | Table 5 (wind and irradiance decomposition); wind-height factor (Section 2.6); power-proxy bias (Section 2.2) |
| `thermal_correction.py` | Table 7 (heat-loss decomposition); source-spectrum check (Section 3.5) |
| `deposit_calibration.py` | Table 1; loading-to-optical-loss conversion (Supplementary S4) |
| `field_comparison.py` | Tables 9 and 10 |
| `seasonality_and_technology.py` | Supplementary S3; Table 18 |
| `sensitivity.py` | Table 13; data for Figure 7 |
| `economic_results.py` | Tables 11, 12 and 14; night-time and longwave values (Sections 2.3 and 2.4); net threshold (Section 3.2); LCOE comparison (Section 3.7); resolution (Section 3.9); array-to-array variation (Section 3.10); coupon method (Section 4.5, Supplementary S6); infrared error (Section 3.6) |
| `parameter_search.py` | Table 15 |
| `figure_*.py`, `figures_main.py` | Figures 1-7 and graphical abstract |

`economic_results.py` and `supporting_analyses.py` accept part numbers, for
example `python economic_results.py 1 4`.

## Model summary

```
dT_SW = G * SL * (a - alpha + eta) / U
dT_LW = (eps_clean - eps(SL)) * sigma * (T_mod^4 - T_sky^4) / U
U     = U0 + U1 * v
```

The shortwave term changes sign at the shortwave threshold `a* = alpha - eta`,
0.69 for crystalline silicon. The longwave term is positive, so the net
temperature change is zero at a lower absorptance, about 0.63. Degradation is an
irradiance-weighted Arrhenius acceleration, and the economic layer optimises the
cleaning interval on 25-year NPV.

## Notes on the economic calculations

NPV is averaged over every possible start offset of the cleaning cycle. The
penalty is the loss in coupled NPV from using the interval that is optimal
without the coupling. Intervals are whole days, so the penalty is zero when both
models choose the same day and otherwise takes small discrete values. The
penalty as a percentage of NPV is ill-conditioned where NPV is close to zero;
`parameter_search.py` therefore also reports the loss in USD per kW.

## Adding a site

Download a TMY file from PVGIS:

```
https://re.jrc.ec.europa.eu/api/tmy?lat=LAT&lon=LON&outputformat=csv
```

then load it with `tmy_loader.load_tmy(path)`. PVGIS CSV, EPW and NSRDB CSV are
detected automatically, as are PVGIS files re-saved by a spreadsheet
application or a browser. Keep the loader's physical range checks: a parser
fault that drops alternate records produces a complete-looking dataset with
half the annual irradiance, and only an annual-irradiance check will catch it.

## Data source

Meteorological data: Photovoltaic Geographical Information System (PVGIS),
European Commission Joint Research Centre, https://re.jrc.ec.europa.eu/pvg_tools/

## Licence

Released with the published article. Please cite the article when using this
code.
