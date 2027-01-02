# RocketPy Change Log

All notable changes to `RocketPy` project will be documented in this file.

The format is based on [Keep a Changelog](http://keepachangelog.com/)
and this project adheres to [Semantic Versioning](http://semver.org/).

<!-- Types of changes:
    - `Added` for new features.
    - `Changed` for changes in existing functionality.
    - `Deprecated` for soon-to-be removed features.
    - `Removed` for now removed features.
    - `Fixed` for any bug fixes.
    - `Security` in case of vulnerabilities.

    Should not be here:
    - tests
    - github maintenance
    - merge commits

    Types of messages:
    - Usually the message is the PR title and number
    - If the PR is too long to accomplish all the changes (it shouldn't be...),
      you can use a second line to describe it

-->

## [Unreleased] - yyyy-mm-dd

<!-- These are the changes that were not released yet, please add them correctly.
Attention: The newest changes should be on top -->

### Breaking changes

- Python 3.10 is no longer supported; the minimum version is 3.11. [#1356](https://github.com/RocketPy-Team/RocketPy/pull/1356)
- `NaN` and infinite values now raise `ValueError` in `Function` data and scalars (thrust, wind and drag tables), in the drag, `radius`, `mass` and `inertia` of a `Rocket`, and in the `dry_mass` and `dry_inertia` of a motor. `FlightDataImporter` and `FlightComparator` drop those samples, and skip columns without any finite value. [#1367](https://github.com/RocketPy-Team/RocketPy/pull/1367)
- Stochastic models raise an error when `grain_number`, the number of fins `n` or the nose cone `kind` is given as a list of values to vary. [#1301](https://github.com/RocketPy-Team/RocketPy/pull/1301)
- `Flight(..., atol=0)` raises `ValueError` at launch instead of silently using the default tolerances. Omit `atol` or pass `None` to get the defaults. [#1364](https://github.com/RocketPy-Team/RocketPy/pull/1364)
- An explicit `None` for an eccentricity already declared in a `StochasticRocket` now removes it. Omit the argument to keep the current setting. [#1308](https://github.com/RocketPy-Team/RocketPy/pull/1308)
- `EnvironmentAnalysis` raises `ValueError` at construction when a weather file has no data in the requested date and hour range. [#1322](https://github.com/RocketPy-Team/RocketPy/pull/1322)
- Some results change because of bug fixes: unit conversions with `ft/s^2`, `atm`, `mg`, `g`, `deg` and `grad`, `EnvironmentAnalysis` values, `env.pressure` above about 78 km and below -2 km ASL, the apogees and rail exit speeds of the by-mass utilities, and Monte Carlo runs of a `Rocket` with eccentricities of its own. [#1199](https://github.com/RocketPy-Team/RocketPy/pull/1199) [#1331](https://github.com/RocketPy-Team/RocketPy/pull/1331) [#1312](https://github.com/RocketPy-Team/RocketPy/pull/1312) [#1277](https://github.com/RocketPy-Team/RocketPy/pull/1277) [#1279](https://github.com/RocketPy-Team/RocketPy/pull/1279) [#1281](https://github.com/RocketPy-Team/RocketPy/pull/1281) [#1323](https://github.com/RocketPy-Team/RocketPy/pull/1323)
- Some inputs that used to run now raise an error: the same stochastic wrapper added twice to a `StochasticRocket`, a different `random_seed` when a finished convergence study is rerun, and, in `FlightDataImporter`, a time column in a unit that is not of time or an acceleration in a mass or angle unit. [#1314](https://github.com/RocketPy-Team/RocketPy/pull/1314) [#1265](https://github.com/RocketPy-Team/RocketPy/pull/1265) [#1199](https://github.com/RocketPy-Team/RocketPy/pull/1199)
- `fin_flutter_analysis` returns flutter Mach numbers and safety factors lower by a factor of sqrt(2), after an extra factor of 2 was removed from the equation. [#1201](https://github.com/RocketPy-Team/RocketPy/pull/1201)
- The center of pressure of LV-Haack and parabolic nose cones changes, which lowers the static margin of rockets that use them. [#1252](https://github.com/RocketPy-Team/RocketPy/pull/1252)
- `set_atmospheric_model(type="Windy")` needs a Windy Point Forecast API key, via `api_key` or the `WINDY_API_KEY` environment variable. It accepts only `GFS` (now the default, instead of `ECMWF`) and `ICONEU`: `ECMWF` and `ICON` raise `ValueError` and point to Open-Meteo. `fetch_atmospheric_data_from_windy` takes the key as its 4th argument. [#1254](https://github.com/RocketPy-Team/RocketPy/pull/1254)

### Added

- ENH: separate altitude from z in FlightComparator [#1380](https://github.com/RocketPy-Team/RocketPy/pull/1380)
- ENH: Make `origin_lat` and `origin_lon` optional in `MonteCarlo.export_ellipses_to_kml`. They default to the coordinates of the study's environment. [#1294](https://github.com/RocketPy-Team/RocketPy/pull/1294)
- ENH: Add a convergence plot, `MonteCarlo.plots.convergence()`, with the bootstrap confidence interval of a statistic against the number of simulations. [#1310](https://github.com/RocketPy-Team/RocketPy/pull/1310)

### Changed

- ENH: `cl` of an aerodynamic surface (nose cones, fins, tails and generic surfaces) is now its roll moment coefficient. What `surface.cl(alpha, mach)` used to return is the normal force coefficient, now `surface.cN(alpha, 0, mach, 0, 0, 0, 0)`; `surface.cL` is the lift coefficient in the wind frame. The name was reused, so no warning can be given: update code that calls `cl` for the lift. [#1064](https://github.com/RocketPy-Team/RocketPy/pull/1064)
- ENH: a table of two or more inputs whose points form a complete grid is now interpolated linearly on that grid by default, where it used `shepard`. This holds for `Function` and for every coefficient given as such a table, and changes the values between the points and outside the grid, where the table now extends its edge cells in a straight line without bound. Pass `interpolation="shepard"` to get the previous values, or `extrapolation="constant"` to keep the values outside the grid within the data. Coefficients given to a `GenericSurface` already hold their edge values. [#1064](https://github.com/RocketPy-Team/RocketPy/pull/1064)
- CI: run the changelog workflow on pushes to develop [#1381](https://github.com/RocketPy-Team/RocketPy/pull/1381)
- CI: sum up the pull request checks in a single required check [#1401](https://github.com/RocketPy-Team/RocketPy/pull/1401)
- MNT: bring master back into develop [#1400](https://github.com/RocketPy-Team/RocketPy/pull/1400)
- MNT: Run macOS tests only for master [#1375](https://github.com/RocketPy-Team/RocketPy/pull/1375)
- MNT: Bump minimum Python version to 3.11 and test on 3.15 [#1356](https://github.com/RocketPy-Team/RocketPy/pull/1356)
- MNT: Move the fin selection out of `fin_flutter_analysis` for pylint [#1352](https://github.com/RocketPy-Team/RocketPy/pull/1352)
- DOC: Stop downloading live weather data during documentation builds [#1334](https://github.com/RocketPy-Team/RocketPy/pull/1334)
- TST: Check Monte Carlo reproducibility with spawn and forkserver [#1326](https://github.com/RocketPy-Team/RocketPy/pull/1326)
- TST: Validate the standard atmosphere against the published values of U.S. Standard Atmosphere, 1976 [#1309](https://github.com/RocketPy-Team/RocketPy/pull/1309)
- TST: Keep the remaining Monte Carlo test outputs out of the working directory [#1253](https://github.com/RocketPy-Team/RocketPy/pull/1253)
- MNT: Draw Monte Carlo box plots with `orientation` instead of `vert`, which Matplotlib 3.13 removes. The minimum Matplotlib version is now 3.10. [#1235](https://github.com/RocketPy-Team/RocketPy/pull/1235)

### Fixed

- BUG: Flight results change for any flight with propellant and a side load, such as a crosswind. In the default `standard` equations of motion, the aerodynamic moments are now taken about the center of mass of the rocket with its propellant, where they were taken about its center of dry mass. The drag given to `Rocket` now acts along the rocket axis only, so the drag force carries the cosine of the total angle of attack. [#1064](https://github.com/RocketPy-Team/RocketPy/pull/1064)
- BUG: Validate airfoil angle units in fin and stochastic models [#1339](https://github.com/RocketPy-Team/RocketPy/pull/1339)
- BUG: Extrapolate atmospheric profiles below lowest weather level [#1368](https://github.com/RocketPy-Team/RocketPy/pull/1368)
- BUG: Keep the contents of a `LevelBasedTank` at their initial and final states outside `flux_time` instead of dropping them to zero, and make `net_mass_flow_rate` zero there in `LevelBasedTank`, `MassBasedTank` and `UllageBasedTank` [#1366](https://github.com/RocketPy-Team/RocketPy/pull/1366)
- BUG: Reject non-finite drag, wind, thrust, mass, radius, and inertia inputs. NumPy scalars are now accepted as `dry_mass` and as a constant drag coefficient. [#1367](https://github.com/RocketPy-Team/RocketPy/pull/1367)
- BUG: Prevent float32 complex-step division from producing `NaN` on NumPy 2 [#1365](https://github.com/RocketPy-Team/RocketPy/pull/1365)
- BUG: Raise `StochasticTypeError` for unsupported motor types in `StochasticRocket.add_motor` [#1300](https://github.com/RocketPy-Team/RocketPy/pull/1300)
- BUG: Label apogee ellipses correctly in `export_ellipses_to_kml` [#1355](https://github.com/RocketPy-Team/RocketPy/pull/1355)
- BUG: Reject varying `grain_number`, number of fins and `NoseCone` kind in stochastic models [#1301](https://github.com/RocketPy-Team/RocketPy/pull/1301)
- BUG: Make the 2-sigma curves of `average_wind_speed_profile` symmetric [#1374](https://github.com/RocketPy-Team/RocketPy/pull/1374)
- BUG: Show the coldest altitudes in `average_temperature_profile` [#1372](https://github.com/RocketPy-Team/RocketPy/pull/1372)
- BUG: Keep the flight's rocket unchanged in the by-mass utilities. Each tested mass now updates all mass-dependent values, so the apogees and rail exit speeds they return change slightly. [#1281](https://github.com/RocketPy-Team/RocketPy/pull/1281)
- BUG: Prevent center-of-mass derivative spikes at ignition and burnout, sampling the center-of-mass offset at the motor's own times [#1214](https://github.com/RocketPy-Team/RocketPy/pull/1214) [#1266](https://github.com/RocketPy-Team/RocketPy/pull/1266)
- BUG: Plot surface wind speed evolution when dates have different hours [#1371](https://github.com/RocketPy-Team/RocketPy/pull/1371)
- BUG: Rebuild flight drag when `power_off_drag` or `power_on_drag` is assigned after construction [#1244](https://github.com/RocketPy-Team/RocketPy/pull/1244)
- BUG: Remove a declared eccentricity when it is set back to `None` [#1308](https://github.com/RocketPy-Team/RocketPy/pull/1308)
- BUG: Label `EnvironmentAnalysis` limit bands with the drawn values. `wind_speed_limit` and `clear_range_limits` also accept numbers. [#1302](https://github.com/RocketPy-Team/RocketPy/pull/1302)
- BUG: Keep the rail button height, radius and name in sampled and reloaded rockets. `Rocket.set_rail_buttons` accepts `button_height` and `name`. [#1330](https://github.com/RocketPy-Team/RocketPy/pull/1330) [#1353](https://github.com/RocketPy-Team/RocketPy/pull/1353)
- BUG: Accept a NumPy array as the `atol` of a `Flight` [#1364](https://github.com/RocketPy-Team/RocketPy/pull/1364)
- BUG: Read latitude before longitude in `EnvironmentAnalysis` weather files. Results change, because they now come from the requested location. [#1331](https://github.com/RocketPy-Team/RocketPy/pull/1331)
- BUG: Log the right `upper_button_position` for `nose_to_tail` rockets [#1354](https://github.com/RocketPy-Team/RocketPy/pull/1354)
- BUG: Store clamped tank centers of mass in the `Function` source [#1306](https://github.com/RocketPy-Team/RocketPy/pull/1306)
- BUG: Include individual trapezoidal fins in `fin_flutter_analysis` [#1307](https://github.com/RocketPy-Team/RocketPy/pull/1307)
- BUG: Raise `ValueError` when no weather data is in the requested range [#1322](https://github.com/RocketPy-Team/RocketPy/pull/1322)
- BUG: Keep the input rocket's eccentricities in `StochasticRocket.create_object` [#1323](https://github.com/RocketPy-Team/RocketPy/pull/1323)
- BUG: Let a `batch_size=1` convergence study reach a second result [#1233](https://github.com/RocketPy-Team/RocketPy/pull/1233)
- BUG: Accept `discretize=None` in `MassFlowRateBasedTank` [#1335](https://github.com/RocketPy-Team/RocketPy/pull/1335)
- BUG: Read and write `.eng` files independently of the locale encoding [#1274](https://github.com/RocketPy-Team/RocketPy/pull/1274)
- DOC: Compare Hedy apogees above ground level and fix the example's data paths [#1262](https://github.com/RocketPy-Team/RocketPy/pull/1262)
- BUG: Fix `fin_flutter_analysis` for flights without wind [#1250](https://github.com/RocketPy-Team/RocketPy/pull/1250)
- BUG: Reject adding the same stochastic wrapper twice to a rocket [#1314](https://github.com/RocketPy-Team/RocketPy/pull/1314)
- BUG: Fix default Earth radius in the geopotential height conversions. `EnvironmentAnalysis` heights change slightly. [#1312](https://github.com/RocketPy-Team/RocketPy/pull/1312)
- BUG: Reject `(n, 3)` arrays and 1D lists as stochastic airfoil curves with a `StochasticValueError` instead of an `IndexError` [#1298](https://github.com/RocketPy-Team/RocketPy/pull/1298)
- BUG: Fix the 80 km base pressure of the Standard Atmosphere table (`8.86272e-2` → `8.86272e-1` Pa), which put `env.pressure` off from about 78 km up (-27 % at 80.5 km). [#1275](https://github.com/RocketPy-Team/RocketPy/issues/1275) [#1277](https://github.com/RocketPy-Team/RocketPy/pull/1277)
- BUG: `pressure_ISA` extrapolates `"constant"` above its top knot (81 km ASL) instead of naturally, so `env.pressure` above 81 km keeps the 80 km base pressure instead of going negative and then growing, and `barometric_height` keeps the height of that knot below 0.886 Pa instead of returning decreasing heights. Results above 81 km ASL and below -2 km ASL (pressures above 127 774 Pa) change. [#1278](https://github.com/RocketPy-Team/RocketPy/issues/1278) [#1279](https://github.com/RocketPy-Team/RocketPy/pull/1279)
- BUG: Reject a different `random_seed` when a finished convergence study is rerun [#1265](https://github.com/RocketPy-Team/RocketPy/pull/1265)
- BUG: Fix center of pressure of LV-Haack and parabolic nose cones [#1252](https://github.com/RocketPy-Team/RocketPy/pull/1252)
- BUG: Remove the extra factor of 2 from the fin flutter equation [#1201](https://github.com/RocketPy-Team/RocketPy/pull/1201)
- BUG: Skip blank lines when counting the loaded simulations [#1256](https://github.com/RocketPy-Team/RocketPy/pull/1256)
- BUG: Seed the `MonteCarlo.simulate_convergence` bootstrap from the study seed and read Monte Carlo logs back in simulation order, so the same seed stops after the same batch, in parallel too. A finished study now warns that nothing was run. [#1198](https://github.com/RocketPy-Team/RocketPy/pull/1198)
- BUG: fetch Windy forecasts from the official Point Forecast API, which requires an API key [#1254](https://github.com/RocketPy-Team/RocketPy/pull/1254)
- BUG: Fix inverted and wrong factors in the units conversion table. Results computed with `ft/s^2`, `atm`, `mg`, `g`, `deg` and `grad` change, and those with `lb`, `mmHg` and `inHg` change by at most about 3 parts per million. [#1199](https://github.com/RocketPy-Team/RocketPy/pull/1199)
- BUG: Use one height unit throughout `EnvironmentAnalysis`. With the imperial unit system, the pressures at 1000, 10000 and 30000 ft change, since they were evaluated at the wrong height. `original_pressure_level_data` now keeps the units of the file. [#1199](https://github.com/RocketPy-Team/RocketPy/pull/1199)
- BUG: `FlightDataImporter` converts the time column when its unit is given, and raises `ValueError` for unsupported units (it was `KeyError`), for a time column in a unit that is not of time, and for accelerations in mass or angle units. [#1199](https://github.com/RocketPy-Team/RocketPy/pull/1199)

## [v1.14.0] - 2026-11-29

### Breaking changes

- Monte Carlo runs with a fixed seed give different results from v1.13. Every simulation is now reseeded from one study `random_seed`, and each `StochasticRocket` component draws from its own random stream, so fixed-seed baselines have to be regenerated. [#1187](https://github.com/RocketPy-Team/RocketPy/pull/1187) [#1170](https://github.com/RocketPy-Team/RocketPy/pull/1170) [#1213](https://github.com/RocketPy-Team/RocketPy/pull/1213)
- Seeds set on individual stochastic models are ignored by `MonteCarlo`; pass a non-negative integer `random_seed` to reproduce a study. Without one, a new study generates and prints its own. [#1187](https://github.com/RocketPy-Team/RocketPy/pull/1187) [#1213](https://github.com/RocketPy-Team/RocketPy/pull/1213)
- Serial Monte Carlo runs are numbered `0..n-1` instead of `1..n`, matching parallel runs. Appending to a v1.13 log keeps its rows, adds index 0 to a one-based serial log, and warns that the original draws cannot be reproduced. [#1187](https://github.com/RocketPy-Team/RocketPy/pull/1187) [#1213](https://github.com/RocketPy-Team/RocketPy/pull/1213)
- `CustomSampler` reset callbacks receive a 128-bit integer seed, retried with its low 32 bits when they raise `ValueError`, so fixed-seed `CustomSampler` baselines change. [#1102](https://github.com/RocketPy-Team/RocketPy/pull/1102) [#1213](https://github.com/RocketPy-Team/RocketPy/pull/1213)
- A `StochasticRocket` now flies the parachute it sampled, with its `radius`, `height`, `porosity` and `drag_coefficient`, so Monte Carlo descent dynamics change for parachutes that set them. [#1098](https://github.com/RocketPy-Team/RocketPy/pull/1098)
- Assigning `Rocket.static_margin` is deprecated and emits a `DeprecationWarning`. The static margin is computed lazily, so an assigned value is kept only until the next geometry, mass or surface change. [#1225](https://github.com/RocketPy-Team/RocketPy/pull/1225)
- A parachute trigger that fires before the rocket leaves the rail now raises `ValueError`. Before, it crashed `Flight` or silently dropped the parachute. [#1226](https://github.com/RocketPy-Team/RocketPy/pull/1226)
- Flight results shift slightly. The tip-off phase now always runs when both rail buttons start on the rail, and the equations of motion were fixed: the position-vector convention and the nozzle gyration tensor in the default equations, and the angular rates in `solid_propulsion`. [#1217](https://github.com/RocketPy-Team/RocketPy/pull/1217) [#1195](https://github.com/RocketPy-Team/RocketPy/pull/1195) [#1196](https://github.com/RocketPy-Team/RocketPy/pull/1196) [#1188](https://github.com/RocketPy-Team/RocketPy/pull/1188)
- `Flight.potential_energy` and `Flight.total_energy` change sign and are now computed from `Environment.gravity`, so stored values from earlier versions differ. [#1204](https://github.com/RocketPy-Team/RocketPy/pull/1204) [#1224](https://github.com/RocketPy-Team/RocketPy/pull/1224)
- `Accelerometer` readings taken with `consider_gravity=True` change sign in the gravity term. [#1175](https://github.com/RocketPy-Team/RocketPy/pull/1175)
- The sensors' default `operating_temperature` is now 298.15 K instead of 25. [#1118](https://github.com/RocketPy-Team/RocketPy/pull/1118)

### Added

- ENH: Warn when a drag CSV with more than one input, given to `Rocket` as `power_off_drag` or `power_on_drag`, does not form a regular grid. The file still loads, but the drag coefficient is then interpolated between scattered points. [#1239](https://github.com/RocketPy-Team/RocketPy/pull/1239) [#1238](https://github.com/RocketPy-Team/RocketPy/issues/1238)
- ENH: Add `Flight.plots.trajectory_on_map()`, an interactive Folium map of the ground track with launch and landing markers, behind the new optional `maps` extra (included in `rocketpy[all]`). [#1132](https://github.com/RocketPy-Team/RocketPy/pull/1132) [#963](https://github.com/RocketPy-Team/RocketPy/issues/963)
- ENH: Reuse atmosphere data that was already downloaded. Within one Python session, a repeated `set_atmospheric_model` call for the same forecast shortcut (`file="GFS"`, `"NAM"` and so on), place and launch time keeps the forecast in memory and downloads it again only when the server has published a new model run. Pass `cache=True` to also save forecasts, and reanalysis data given by a web address, in the system cache folder and reuse them in later sessions; nothing is saved on disk without it. This adds the `platformdirs` dependency. [#1137](https://github.com/RocketPy-Team/RocketPy/pull/1137) [#1219](https://github.com/RocketPy-Team/RocketPy/pull/1219) [#654](https://github.com/RocketPy-Team/RocketPy/issues/654)
- ENH: Add `Flight.plots.center_of_pressure()`, which plots the center of pressure, the center of mass and the static margin against time, and include it in `Flight.plots.all()`. [#1130](https://github.com/RocketPy-Team/RocketPy/pull/1130) [#954](https://github.com/RocketPy-Team/RocketPy/issues/954)
- ENH: Accept `random_seed` in `MonteCarlo.simulate_convergence`, including across batches. [#1213](https://github.com/RocketPy-Team/RocketPy/pull/1213) [#1209](https://github.com/RocketPy-Team/RocketPy/issues/1209)
- ENH: Reproducible Monte Carlo seeding, and an append that continues the same study [#1187](https://github.com/RocketPy-Team/RocketPy/pull/1187) [#1053](https://github.com/RocketPy-Team/RocketPy/issues/1053) [#1075](https://github.com/RocketPy-Team/RocketPy/issues/1075)
- ENH: 3-DOF single rail button flight phase (tip-off analysis). Between the upper rail button leaving the rail and the lower one following it, the rocket pivots about the lower button under a solved constraint wrench instead of jumping straight to free 6-DOF flight. The phase always runs when both rail buttons start on the rail, with `simulation_mode="6 DOF"` and `equations_of_motion="standard"`; there is no flag to enable it. The window is reported as `tip_off_end_time`, `tip_off_end_velocity`, `tip_off_end_state` and `tip_off_duration`, and the lower button's force as `rail_button2_normal_force` and `rail_button2_shear_force`. The window is printed by `Flight.info()` and shaded in the attitude plots. Rail exits are found with a root finder, and the phase is validated against an independent rigid-body model. [#920](https://github.com/RocketPy-Team/RocketPy/pull/920) [#1217](https://github.com/RocketPy-Team/RocketPy/pull/1217)
- ENH: Support fixed-time parachute deployment triggers [#1133](https://github.com/RocketPy-Team/RocketPy/pull/1133) [#437](https://github.com/RocketPy-Team/RocketPy/issues/437)
- DOC: Add SIL parachute ejection integration example [#1131](https://github.com/RocketPy-Team/RocketPy/pull/1131) [#524](https://github.com/RocketPy-Team/RocketPy/issues/524)
- ENH: Model unbonded solid-motor grain CM shift [#1138](https://github.com/RocketPy-Team/RocketPy/pull/1138) [#1223](https://github.com/RocketPy-Team/RocketPy/pull/1223) [#340](https://github.com/RocketPy-Team/RocketPy/issues/340)
- DOC: Document angle-of-attack drag inputs, with notes on the angles, the Reynolds number length and the table grid of the drag coefficient models [#1142](https://github.com/RocketPy-Team/RocketPy/pull/1142) [#1232](https://github.com/RocketPy-Team/RocketPy/pull/1232)
- ENH: Create ensembles from user-defined profiles with `Environment.create_ensemble`. The ensemble is kept in memory and needs no launch date; pass `file_name` to also save it to a file that any other `Environment` can load. [#1141](https://github.com/RocketPy-Team/RocketPy/pull/1141) [#1231](https://github.com/RocketPy-Team/RocketPy/pull/1231)
- ENH: Add the `TubeFins` aerodynamic surface, based on the ring wing measurements of NACA TN 4117, with roll damping and no stall cap on the normal force. Attach it to a rocket with `Rocket.add_surfaces`. [#1144](https://github.com/RocketPy-Team/RocketPy/pull/1144) [#1218](https://github.com/RocketPy-Team/RocketPy/pull/1218) [#816](https://github.com/RocketPy-Team/RocketPy/issues/816)
- ENH: `StochasticFreeFormFins`, so free-form fin sets can be used in Monte Carlo simulations. The outline is randomized as a block, since a shape is only meaningful as a complete set of points: every coordinate is perturbed by its own draw, the fin root is held on the body line, and a list of candidate outlines can have a different number of points in each. [#1117](https://github.com/RocketPy-Team/RocketPy/pull/1117) [#953](https://github.com/RocketPy-Team/RocketPy/issues/953)
- ENH: Support for Open Meteo API in the `Environment` class, adding the `open_meteo` and `open_meteo_ensemble` atmospheric models. Pressure-level forecasts, past forecasts (from 2021 onwards) and ensembles are read straight from a keyless JSON API, with no external files and no netCDF/OPeNDAP dependency. [#520](https://github.com/RocketPy-Team/RocketPy/issues/520) [#1119](https://github.com/RocketPy-Team/RocketPy/pull/1119)
- ENH: Add simplified opening shock force estimation [#1092](https://github.com/RocketPy-Team/RocketPy/pull/1092)
- ENH: Add Qodo PR-Agent workflow using Google Gemini [#1089](https://github.com/RocketPy-Team/RocketPy/pull/1089)
- ENH: Support for Meteomatics API in the `Environment` class [#1079](https://github.com/RocketPy-Team/RocketPy/pull/1079)

### Changed

- REL: bumps up rocketpy version to 1.14.0 [#1245](https://github.com/RocketPy-Team/RocketPy/pull/1245)
- MNT: Raise `StochasticTypeError` or `StochasticValueError`, from `rocketpy.exceptions`, for invalid inputs to the stochastic models instead of a bare `AssertionError`. Both also subclass `AssertionError`, so existing `except AssertionError` code keeps working. [#1221](https://github.com/RocketPy-Team/RocketPy/pull/1221) [#1209](https://github.com/RocketPy-Team/RocketPy/issues/1209)
- BUG: Negate `com_to_cdm_function` and `nozzle_to_cdm` where `u_dot_generalized` reads them. Both are defined pointing at the center of dry mass and the derivation measures from it, so the moment arm they formed had the wrong sign. Every result out of the generalized equations of motion changes, so a study built on the old numbers will not reproduce. On the measured 2024 Defiance flight the apogee error against 9308.32 m AGL goes from 0.6928 % to 0.6483 %. [#1196](https://github.com/RocketPy-Team/RocketPy/pull/1196) [#1186](https://github.com/RocketPy-Team/RocketPy/issues/1186)
- ENH: Number new Monte Carlo runs from zero in both execution modes, as the parallel path already did; serial runs used `1..n`, so their `index` shifts by one. Every simulation is now reseeded from one study `random_seed` (a non-negative integer), so individual object seeds are ignored and fixed-seed results from v1.13 change. New input and output rows record that `seed`, and an append refuses logs whose seeds disagree; metadata is kept out of results, statistics and plots. Legacy checkpoints keep their rows when extended, filling index 0 like any other hole, with a warning that their original draws cannot be reproduced. [#1187](https://github.com/RocketPy-Team/RocketPy/pull/1187) [#1209](https://github.com/RocketPy-Team/RocketPy/issues/1209)
- ENH: Compute the rocket static margin lazily [#1135](https://github.com/RocketPy-Team/RocketPy/pull/1135) [#780](https://github.com/RocketPy-Team/RocketPy/issues/780)
- DOC: Tighten the comments that came with the sampler seed groups [#1154](https://github.com/RocketPy-Team/RocketPy/pull/1154)
- CI: make the Gemini PR reviewer actually review [#1140](https://github.com/RocketPy-Team/RocketPy/pull/1140)
- MNT: declare dependency floors the package can actually run on [#1108](https://github.com/RocketPy-Team/RocketPy/pull/1108)
- CI: build the docs for pull requests into develop as well [#1104](https://github.com/RocketPy-Team/RocketPy/pull/1104)
- CI: make changelog automation LLM-based (Gemini) and race-safe [#1082](https://github.com/RocketPy-Team/RocketPy/pull/1082)
- ENH: Resolve pressure_ISA discretization bounds TODO [#1056](https://github.com/RocketPy-Team/RocketPy/pull/1056)

### Fixed

- BUG: `set_atmospheric_model(type="Forecast", file="NAM")` raises a `ValueError` that points to HRRR, RAP or GFS. UCAR THREDDS stopped publishing NAM on 2026-11-03, and the shortcut failed with "Chosen launch time is not available". [#1246](https://github.com/RocketPy-Team/RocketPy/pull/1246)
- BUG: Install `contextily` with the `monte-carlo` extra on Python 3.14 too, so the background map of the Monte Carlo plots is available there. [#1243](https://github.com/RocketPy-Team/RocketPy/pull/1243)
- BUG: Keep the members of an `open_meteo_ensemble` on the same pressure levels. When members had data at different levels, some of them got a pressure profile shifted by one level. [#1242](https://github.com/RocketPy-Team/RocketPy/pull/1242) [#1209](https://github.com/RocketPy-Team/RocketPy/issues/1209)
- BUG: Load a saved `PointMassMotor`, `PointMassRocket` or a flight of them. Loading raised a `TypeError`, and the propellant masses and `weathercock_coeff` were not saved. [#1234](https://github.com/RocketPy-Team/RocketPy/pull/1234)
- BUG: Compute `Flight.potential_energy` from `Environment.gravity` instead of a hard-coded inverse-square `mu`, so `total_energy` matches the integrated dynamics. Stored `potential_energy` and `total_energy` values change; trajectories do not. [#1224](https://github.com/RocketPy-Team/RocketPy/pull/1224) [#1216](https://github.com/RocketPy-Team/RocketPy/issues/1216)
- BUG: Stop a time parachute trigger that fires on the rail from crashing `Flight`. `Parachute` now rejects a `("time", t)` trigger with `t <= 0`, and `Flight` raises a `ValueError` naming the parachute, its deploy time and the rail exit time when a trigger fires before the rocket leaves the rail. Before, it crashed with "No valid roots found when solving for impact time" or silently dropped the parachute. [#1226](https://github.com/RocketPy-Team/RocketPy/pull/1226) [#1209](https://github.com/RocketPy-Team/RocketPy/issues/1209)
- BUG: Accept the assignment `Rocket.static_margin = ...` again, with a `DeprecationWarning`. It raised `AttributeError` once the static margin became lazy; the assigned value is kept until the next geometry, mass or surface change. [#1225](https://github.com/RocketPy-Team/RocketPy/pull/1225) [#1209](https://github.com/RocketPy-Team/RocketPy/issues/1209)
- BUG: Use the angular rates in the `solid_propulsion` equations of motion. `Flight.u_dot` zeroed them, so flights with `equations_of_motion="solid_propulsion"` had no aerodynamic damping and a frozen attitude. The propellant offset terms now sit on the rocket axis and the inertia rate is corrected. The default equations are not affected. [#1195](https://github.com/RocketPy-Team/RocketPy/pull/1195) [#1209](https://github.com/RocketPy-Team/RocketPy/issues/1209)
- BUG: Evaluate the gravity an `Accelerometer` applies with `consider_gravity=True` at the altitude. It was evaluated at the x velocity, so any height-dependent gravity model gave the wrong reading. [#1215](https://github.com/RocketPy-Team/RocketPy/pull/1215) [#1209](https://github.com/RocketPy-Team/RocketPy/issues/1209)
- BUG: Fix the sign of `Flight.potential_energy`, which was negative and fell as the rocket climbed; `Flight.total_energy` inherited the error. [#1204](https://github.com/RocketPy-Team/RocketPy/pull/1204) [#1202](https://github.com/RocketPy-Team/RocketPy/issues/1202)
- BUG: Keep checkpoint metadata out of Monte Carlo plots and statistics, recover missing simulation indices without repeating completed flights, and warn when appending v1.13 logs. Preserve explicit initial flight states, `terminate_on_apogee` (warning when an inherited `True` stops every sampled flight at apogee) and solid-motor grain bonding in stochastic models. [#1209](https://github.com/RocketPy-Team/RocketPy/issues/1209)
- BUG: A `Flight` continued from another `Flight` object now records `t_initial`, so a rocket carrying sensors or controllers no longer raises `AttributeError` on that path. [#920](https://github.com/RocketPy-Team/RocketPy/pull/920)
- BUG: Re-raise `KeyboardInterrupt` after an interrupted `MonteCarlo.simulate` run instead of returning as if the study had finished, and keep the input and output files paired when the interrupt lands between the two writes. [#1177](https://github.com/RocketPy-Team/RocketPy/pull/1177) [#1151](https://github.com/RocketPy-Team/RocketPy/issues/1151)
- BUG: Correct the parallel axis term of the nozzle gyration tensor in `Rocket.evaluate_nozzle_gyration_tensor`, which was a quarter of what the exit plane integral gives. [#1188](https://github.com/RocketPy-Team/RocketPy/pull/1188)
- BUG: Accept the seed type a parallel Monte Carlo worker is handed. Workers received a `SeedSequence` that `_sampler_seed` rejected, so parallel runs hung. [#1181](https://github.com/RocketPy-Team/RocketPy/pull/1181)
- BUG: Reject `Generator` and `BitGenerator` objects as sensor seeds with a `TypeError` at construction, instead of failing later when the sensor is serialized. [#1174](https://github.com/RocketPy-Team/RocketPy/pull/1174)
- BUG: Give each `StochasticRocket` component its own random stream, so a main and a drogue parachute with the same specification no longer draw the same values, and bring air brakes into the reseed. [#1170](https://github.com/RocketPy-Team/RocketPy/pull/1170)
- BUG: Keep the nominal values of stochastic models stable across reseeds. Each reseed read the nominal back from an object that the previous simulation had written its sampled value to, so values drifted from one simulation to the next. [#1169](https://github.com/RocketPy-Team/RocketPy/pull/1169)
- BUG: Correct the gravity sign an `Accelerometer` applies when `consider_gravity=True`. The gravitational field was added to the inertial acceleration instead of subtracted from it, so the sensor reported the negative of the proper acceleration along the vertical: one at rest read -g rather than +g. Recorded accelerometer data taken with `consider_gravity=True` changes sign in that term. [#1175](https://github.com/RocketPy-Team/RocketPy/pull/1175)
- BUG: Report a Monte Carlo worker that fails instead of hanging or passing for a finished run [#1182](https://github.com/RocketPy-Team/RocketPy/pull/1182)
- BUG: Set the default `operating_temperature` of the sensors to 298.15 K, as their docstrings state, instead of 25. [#1118](https://github.com/RocketPy-Team/RocketPy/pull/1118)
- BUG: Make the input validation in `stochastic/` survive `python -O`: the `assert` statements are now explicit checks that still raise `AssertionError`. [#1111](https://github.com/RocketPy-Team/RocketPy/pull/1111)
- BUG: Fly the parachute that `StochasticParachute` sampled. `StochasticRocket.create_object` rebuilt it without `radius`, `height`, `porosity` and `drag_coefficient`, so they fell back to defaults. [#1098](https://github.com/RocketPy-Team/RocketPy/pull/1098) [#1094](https://github.com/RocketPy-Team/RocketPy/issues/1094)
- DOC: Make the `CustomSampler` examples respond to their seed; `reset_seed` built a generator and discarded it. [#1097](https://github.com/RocketPy-Team/RocketPy/pull/1097) [#1096](https://github.com/RocketPy-Team/RocketPy/issues/1096)
- BUG: Sample `StochasticFlight` inputs once per simulation [#1126](https://github.com/RocketPy-Team/RocketPy/pull/1126) [#1090](https://github.com/RocketPy-Team/RocketPy/issues/1090)
- BUG: Fix spurious `ValueError` from floating-point roundoff at exact tank depletion. `Function.compose` now accepts inner values outside the domain by at most 1e-9 of the domain size. [#1166](https://github.com/RocketPy-Team/RocketPy/pull/1166) [#1222](https://github.com/RocketPy-Team/RocketPy/pull/1222)
- BUG: Draw each declared eccentricity once per simulation [#1168](https://github.com/RocketPy-Team/RocketPy/pull/1168)
- BUG: Accept numpy integer types as a `Parachute` trigger [#1116](https://github.com/RocketPy-Team/RocketPy/pull/1116)
- BUG: Refuse to run a Monte Carlo over a results file it cannot write [#1161](https://github.com/RocketPy-Team/RocketPy/pull/1161)
- BUG: Write MonteCarlo input and output rows atomically [#1125](https://github.com/RocketPy-Team/RocketPy/pull/1125) [#1110](https://github.com/RocketPy-Team/RocketPy/issues/1110)
- BUG: Draw the eccentricities again, whichever way they were added [#1167](https://github.com/RocketPy-Team/RocketPy/pull/1167)
- BUG: Serialize numpy `SeedSequence` for sensor seeds [#1124](https://github.com/RocketPy-Team/RocketPy/pull/1124) [#1087](https://github.com/RocketPy-Team/RocketPy/issues/1087)
- BUG: Build the Monte Carlo flights with the configuration they were given [#1164](https://github.com/RocketPy-Team/RocketPy/pull/1164)
- BUG: Apply the wind factors to the ensemble member that was selected [#1160](https://github.com/RocketPy-Team/RocketPy/pull/1160)
- BUG: Avoid scalar statistics for structured Monte Carlo results [#1146](https://github.com/RocketPy-Team/RocketPy/pull/1146) [#1145](https://github.com/RocketPy-Team/RocketPy/issues/1145)
- BUG: Evaluate parachute triggers once per time node [#1121](https://github.com/RocketPy-Team/RocketPy/pull/1121) [#1086](https://github.com/RocketPy-Team/RocketPy/issues/1086)
- BUG: Stop `dict_generator` from sampling `initial_solution` [#1122](https://github.com/RocketPy-Team/RocketPy/pull/1122) [#1109](https://github.com/RocketPy-Team/RocketPy/issues/1109)
- BUG: Report missing impact roots explicitly [#1148](https://github.com/RocketPy-Team/RocketPy/pull/1148) [#1147](https://github.com/RocketPy-Team/RocketPy/issues/1147)
- DOC: Correct the `Flight` aerodynamic moment units [#1149](https://github.com/RocketPy-Team/RocketPy/pull/1149)
- BUG: Draw the parachute pressure noise from a per-instance random generator instead of the process-global one, so a Monte Carlo study can reproduce it. The seed is set by `StochasticParachute`, not through the `Parachute` constructor. [#1134](https://github.com/RocketPy-Team/RocketPy/pull/1134) [#1227](https://github.com/RocketPy-Team/RocketPy/pull/1227) [#1091](https://github.com/RocketPy-Team/RocketPy/issues/1091)
- BUG: Restore the UTC fallback without timezonefinder [#1143](https://github.com/RocketPy-Team/RocketPy/pull/1143)
- BUG: Pick between the candidate values of a list input with the stochastic model's own seeded generator. `random.choice` was used, which draws from the interpreter-wide stream that `_set_stochastic` does not reseed, so a fixed seed did not reproduce the values chosen from a list, and Monte Carlo workers forked from one process walked a single shared stream instead of sampling independently. Fixed-seed baselines that vary a list input change. [#953](https://github.com/RocketPy-Team/RocketPy/issues/953)
- BUG: Report the atmospheric model time period and ensemble member count for lower-case model types. `set_atmospheric_model` documents `type` as case-insensitive, but `Environment.info()` and `all_info()` compared against capitalised literals, so `type="ensemble"` printed no time period and no member count, and skipped the ensemble comparison plot. [#520](https://github.com/RocketPy-Team/RocketPy/issues/520)
- BUG: Give each `CustomSampler` input its own deterministic stream, and seed samplers sharing one generator once as a group. Reset callbacks receive a 128-bit integer, retried with its low 32 bits when they raise `ValueError` as `RandomState` does; existing fixed-seed baselines change. [#1102](https://github.com/RocketPy-Team/RocketPy/pull/1102) [#1209](https://github.com/RocketPy-Team/RocketPy/issues/1209)
- BUG: Accept the callable parachute triggers `StochasticParachute` documents, and reject the ones it cannot mean. An invalid string, an empty list or a boolean now fails during validation instead of reaching `Parachute` or becoming a one-metre height trigger. [#1103](https://github.com/RocketPy-Team/RocketPy/pull/1103)
- BUG: Accept a deterministic aerodynamic surface in `StochasticRocket.add_nose`, `add_trapezoidal_fins`, `add_elliptical_fins` and `add_tail`. Each wrapped the surface with a `component=` keyword none of the stochastic classes accept, so passing anything other than an already-stochastic surface raised a `TypeError`. [#953](https://github.com/RocketPy-Team/RocketPy/issues/953)
- BUG: rocket with a late-starting thrust curve never leaves the rail [#1085](https://github.com/RocketPy-Team/RocketPy/pull/1085)

## [v1.13.0] - 2026-07-21

### Added

- ENH: BUG/MNT: pre-release v1.13.0 review fixes [#1074](https://github.com/RocketPy-Team/RocketPy/pull/1074)
- ENH: `Function` vectorized speed-up and refactor [#1049](https://github.com/RocketPy-Team/RocketPy/pull/1049)
- ENH: Interactive 3D Flight Trajectory and Attitude Animation (PyVista) [#1066](https://github.com/RocketPy-Team/RocketPy/pull/1066)
- ENH: Add optional `max_time` to `StochasticFlight` and carry base-flight attributes into created objects [#1070](https://github.com/RocketPy-Team/RocketPy/pull/1070)
- ENH: seed sensor measurement noise per instance [#1052](https://github.com/RocketPy-Team/RocketPy/pull/1052)
- DEV: Claude Code ruff hooks (auto-format on edit + pre-push lint guard) [#1046](https://github.com/RocketPy-Team/RocketPy/pull/1046)
- CI: create a CI for testing docs updates + solve different docs issues [#1045](https://github.com/RocketPy-Team/RocketPy/pull/1045)
- MNT: final fixes before next release [#1044](https://github.com/RocketPy-Team/RocketPy/pull/1044)
- ENH: Individual Fins: add `Fin`, `TrapezoidalFin`, `EllipticalFin`, and `FreeFormFin` classes for modeling asymmetric or individually-positioned fins [#818](https://github.com/RocketPy-Team/RocketPy/pull/818)
- ENH: Add AIGFS and HRRR forecast models to the Environment class [#951](https://github.com/RocketPy-Team/RocketPy/pull/951)
- ENH: Add RingClusterMotor for annular clustered motor modeling [#924](https://github.com/RocketPy-Team/RocketPy/pull/924)
- ENH: Discrete and Continuous Controllers [#946](https://github.com/RocketPy-Team/RocketPy/pull/946)
- ENH: Add custom exceptions and unstable rocket warning [#970](https://github.com/RocketPy-Team/RocketPy/pull/970)
- ENH: Adopt built-in Python logging instead of print() calls (closes [#450](https://github.com/RocketPy-Team/RocketPy/issues/450)) [#973](https://github.com/RocketPy-Team/RocketPy/pull/973)
- ENH: Pass acceleration (`u_dot`) data to parachute trigger functions [#911](https://github.com/RocketPy-Team/RocketPy/pull/911)
- ENH: Monte Carlo Formatting Options [#947](https://github.com/RocketPy-Team/RocketPy/pull/947)
- ENH: Adaptive Monte Carlo via Convergence Criteria [#922](https://github.com/RocketPy-Team/RocketPy/pull/922)
- ENH: Auto-Detection of Pressure Conversion Factor [#966](https://github.com/RocketPy-Team/RocketPy/pull/966)
- ENH: Introduce pressure unit conversion when using forecast/reanalysis/ensemble data [#955](https://github.com/RocketPy-Team/RocketPy/pull/955)
- DOC: Add aerodynamic surfaces user guide [#1043](https://github.com/RocketPy-Team/RocketPy/pull/1043)
- DOC: Add Valkyrie flight example (Bisky Team) [#967](https://github.com/RocketPy-Team/RocketPy/pull/967)
- DOC: Configure AI instructions and update developer docs [#975](https://github.com/RocketPy-Team/RocketPy/pull/975)
- ENH: Auto Populate Changelog [#919](https://github.com/RocketPy-Team/RocketPy/pull/919)
- MNT: Sync develop's Renovate config with master (#1039) [#1040](https://github.com/RocketPy-Team/RocketPy/pull/1040)
- MNT: Configure Renovate Bot targeting develop branch [#972](https://github.com/RocketPy-Team/RocketPy/pull/972)

### Changed

- REL: bumps up rocketpy version to 1.13.0 [#1048](https://github.com/RocketPy-Team/RocketPy/pull/1048)
- MNT: Remove unused pylint disable statements [#1067](https://github.com/RocketPy-Team/RocketPy/pull/1067)
- MNT: Discrete controllers are now called exactly once per time node (previously twice); results may change for stateful controllers and `observed_variables` no longer contains duplicated entries [#949](https://github.com/RocketPy-Team/RocketPy/pull/949)
- MNT: Multi-dimensional linear `Function` objects now apply their extrapolation rule to points outside the data's convex hull (previously returned NaN) [#969](https://github.com/RocketPy-Team/RocketPy/pull/969)
- MNT: Informational messages previously shown with `print()` now use Python logging and are silent by default; call `rocketpy.utilities.enable_logging()` to see them [#973](https://github.com/RocketPy-Team/RocketPy/pull/973)
- ENH: Refactor flight.py latitude/longitude to use inverted_haversine [#1055](https://github.com/RocketPy-Team/RocketPy/pull/1055)
- MNT: `Function` with `interpolation="akima"` now matches the canonical (SciPy) Akima spline; interpolated values differ slightly from previous releases [#1049](https://github.com/RocketPy-Team/RocketPy/pull/1049)
- MNT: `Function.differentiate` on 1-D array Functions now returns the analytical derivative of the interpolation (previously central finite differences); values at knots and domain edges may change [#1049](https://github.com/RocketPy-Team/RocketPy/pull/1049)

### Deprecated

- MNT: Rename `radius` to `radius_function` in `CylindricalTank` and `SphericalTank`; old `radius=` keyword argument now raises `DeprecationWarning` [#957](https://github.com/RocketPy-Team/RocketPy/pull/957)

### Removed

- MNT: Remove redundant, unused per-level `wind_heading`/`wind_direction` functions from `EnvironmentAnalysis` pressure-level data (derivable from `wind_velocity_x`/`wind_velocity_y`) [#1041](https://github.com/RocketPy-Team/RocketPy/pull/1041)

### Fixed

- BUG: Environment not Encoding Necessary Parameters for Decode [#1059](https://github.com/RocketPy-Team/RocketPy/pull/1059)
- BUG: fix individual fin (`TrapezoidalFin`, `EllipticalFin`, `FreeFormFin`) serialization crash when saving rockets/flights [#1048](https://github.com/RocketPy-Team/RocketPy/pull/1048)
- BUG: support the new Wyoming sounding WSGI page format (legacy cgi-bin endpoint was discontinued by UWyo) [#1048](https://github.com/RocketPy-Team/RocketPy/pull/1048)
- FIX: pre-release hardening — bug fixes across the unreleased features [#1047](https://github.com/RocketPy-Team/RocketPy/pull/1047)
- BUG: Remove duplicate controller process; controllers were being invoked twice per time node [#949](https://github.com/RocketPy-Team/RocketPy/pull/949)
- BUG: fix wind heading and direction wraparound interpolation [#974](https://github.com/RocketPy-Team/RocketPy/pull/974)
- BUG: fix NaN in ND linear interpolation outside convex hull (closes [#926](https://github.com/RocketPy-Team/RocketPy/issues/926)) [#969](https://github.com/RocketPy-Team/RocketPy/pull/969)
- BUG: Add wraparound logic for wind direction in environment plots [#939](https://github.com/RocketPy-Team/RocketPy/pull/939)

## [v1.12.1] - 2026-04-03

### Fixed

- HOTFIX: Migrate Forecasts to UCAR THREDDS [#943](https://github.com/RocketPy-Team/RocketPy/pull/943)

## [v1.12.0] - 2026-03-08

### Added

- ENH: Air brakes controller functions now support 8-parameter signature [#854](https://github.com/RocketPy-Team/RocketPy/pull/854)
- TST: Add acceptance tests for 3DOF flight simulation based on Bella Lui rocket [#914] (https://github.com/RocketPy-Team/RocketPy/pull/914_
- ENH: Add background map auto download functionality to Monte Carlo plots [#896](https://github.com/RocketPy-Team/RocketPy/pull/896)
- MNT: net thrust addition to 3 dof in flight class [#907] (https://github.com/RocketPy-Team/RocketPy/pull/907)
- ENH: 3-dof lateral motion improvement [#883](https://github.com/RocketPy-Team/RocketPy/pull/883)
- ENH: Add multi-dimensional drag coefficient support (Cd as function of M, Re, α) [#875](https://github.com/RocketPy-Team/RocketPy/pull/875)
- ENH: Add save functionality to `_MonteCarloPlots.all` method [#848](https://github.com/RocketPy-Team/RocketPy/pull/848)
- ENH: add animations for motor propellant mass and tank fluid volumes [#894](https://github.com/RocketPy-Team/RocketPy/pull/894)
- ENH: Rail button bending moments calculation in Flight class [#893](https://github.com/RocketPy-Team/RocketPy/pull/893)
- ENH: Implement Bootstrapping for Confidence Interval Estimation [#891](https://github.com/RocketPy-Team/RocketPy/pull/897)
- ENH: Built-in flight comparison tool (`FlightComparator`) to validate simulations against external data [#888](https://github.com/RocketPy-Team/RocketPy/pull/888)
- ENH: Add persistent caching for ThrustCurve API [#881](https://github.com/RocketPy-Team/RocketPy/pull/881)
- ENH: Add axial_acceleration attribute to the Flight class [#876](https://github.com/RocketPy-Team/RocketPy/pull/876)
- ENH: custom warning no motor or aerosurface [#871](https://github.com/RocketPy-Team/RocketPy/pull/871)
- ENH: Add thrustcurve api integration to retrieve motor eng data [#870](https://github.com/RocketPy-Team/RocketPy/pull/870)
- ENH: Compatibility with MERRA-2 atmosphere reanalysis files [#825](https://github.com/RocketPy-Team/RocketPy/pull/825)
- ENH: Enable only radial burning [#815](https://github.com/RocketPy-Team/RocketPy/pull/815)

### Changed

- ENH: Improve multi-variable drag compatibility, regular-grid handling, and related tests/docs [#927](https://github.com/RocketPy-Team/RocketPy/pull/927/changes)
- ENH: replace if elif else chains with match statement [#921](https://github.com/RocketPy-Team/RocketPy/pull/921/changes)
- ENH: Refactor Flight class to improve time node handling and sensor/controllers [#843](https://github.com/RocketPy-Team/RocketPy/pull/843)

### Fixed

- BUG: Fix hard-coded radius value for parachute added mass calculation [#889](https://github.com/RocketPy-Team/RocketPy/pull/889)
- BUG: Fix incorrect Jacobian in `only_radial_burn` branch of `SolidMotor.evaluate_geometry` [#944](https://github.com/RocketPy-Team/RocketPy/pull/944)
- ENH: Restore `power_off_drag`/`power_on_drag` as `Function` objects and preserve raw user input in `_input` attributes [#941](https://github.com/RocketPy-Team/RocketPy/pull/941)
- ENH: Add explicit timeouts to ThrustCurve API requests [#940](https://github.com/RocketPy-Team/RocketPy/pull/940)
- DOC: Fix documentation build [#908](https://github.com/RocketPy-Team/RocketPy/pull/908)
- BUG: energy_data plot not working for 3 dof sims [[#906](https://github.com/RocketPy-Team/RocketPy/issues/906)]
- BUG: Fix CSV column header spacing in FlightDataExporter [#864](https://github.com/RocketPy-Team/RocketPy/issues/864)
- BUG: Fix parallel Monte Carlo simulation showing incorrect iteration count [#806](https://github.com/RocketPy-Team/RocketPy/pull/806)
- BUG: Fix missing titles in roll parameter plots for fin sets [#934](https://github.com/RocketPy-Team/RocketPy/pull/934)
- BUG: Duplicate _controllers in Flight.TimeNodes.merge() [#931](https://github.com/RocketPy-Team/RocketPy/pull/931)

## [v1.11.0] - 2025-11-01

### Added

- ENH: Tank Fluids with Variable Density from Temperature and Pressure [#852](https://github.com/RocketPy-Team/RocketPy/pull/852)
- ENH: Controller (AirBrakes) and Sensors Encoding [#849](https://github.com/RocketPy-Team/RocketPy/pull/849)
- EHN: Addition of ensemble variable to ECMWF dictionaries [#842](https://github.com/RocketPy-Team/RocketPy/pull/842)
- ENH: Added Crop and Clip Methods to Function Class [#817](https://github.com/RocketPy-Team/RocketPy/pull/817)
- DOC: Add Flight class usage documentation and update index [#841](https://github.com/RocketPy-Team/RocketPy/pull/841)
- ENH: Discretized and No-Pickle Encoding Options [#827](https://github.com/RocketPy-Team/RocketPy/pull/827)
- ENH: Add the Coriolis Force to the Flight class [#799](https://github.com/RocketPy-Team/RocketPy/pull/799)
- ENH: Improve parachute geometric parametrization [#835](https://github.com/RocketPy-Team/RocketPy/pull/835)
- ENH: Changing ellipses plot axis label [#855](https://github.com/RocketPy-Team/RocketPy/pull/855)

### Changed

- REL: bumps up rocketpy version to 1.11.0 [#868](https://github.com/RocketPy-Team/RocketPy/pull/868)
- MNT: allow for exporting of non apogee flights. [#863](https://github.com/RocketPy-Team/RocketPy/pull/863)
- TST: remove remaining files after test session. [#862](https://github.com/RocketPy-Team/RocketPy/pull/862)
- MNT: bumps min python version to 3.10 [#857](https://github.com/RocketPy-Team/RocketPy/pull/857)
- DOC: Update docs dependencies and sub dependencies [#851](https://github.com/RocketPy-Team/RocketPy/pull/851)
- MNT: extract flight data exporters [#845](https://github.com/RocketPy-Team/RocketPy/pull/845)
- ENH: _MotorPrints inheritance - issue #460 [#828](https://github.com/RocketPy-Team/RocketPy/pull/828)
- MNT: fix deprecations and warnings [#829](https://github.com/RocketPy-Team/RocketPy/pull/829)

### Fixed

- BUG: correct encoding for trapezoidal sweep length and angle. [#861](https://github.com/RocketPy-Team/RocketPy/pull/861)
- BUG: Fix no time initialization when passing initial_solution as array to Flight object [#844](https://github.com/RocketPy-Team/RocketPy/pull/844)


## [v1.10.0] - 2025-05-16

### Added

- ENH: Support for ND arithmetic in Function class. [#810] (https://github.com/RocketPy-Team/RocketPy/pull/810)
- ENH: allow users to provide custom samplers [#803](https://github.com/RocketPy-Team/RocketPy/pull/803)
- ENH: Implement Multivariate Rejection Sampling (MRS) [#738] (https://github.com/RocketPy-Team/RocketPy/pull/738)
- ENH: Create a rocketpy file to store flight simulations [#800](https://github.com/RocketPy-Team/RocketPy/pull/800)
- ENH: Support for the RSE file format has been added to the library [#798](https://github.com/RocketPy-Team/RocketPy/pull/798)
- ENH: Introduce Net Thrust with pressure corrections [#789](https://github.com/RocketPy-Team/RocketPy/pull/789)
- ENH: Environment object from EnvironmentAnalysis [#813](https://github.com/RocketPy-Team/RocketPy/pull/813)

### Changed


### Fixed

- BUG: Unecessary Gyroscope Rotation and Wrong Acceleremoter Rotation [#811](https://github.com/RocketPy-Team/RocketPy/pull/811)
- BUG: Fix the handling of reference pressure for older rpy files. [#808](https://github.com/RocketPy-Team/RocketPy/pull/808)
- BUG: Non-overshootable simulations error on time parsing. [#807](https://github.com/RocketPy-Team/RocketPy/pull/807)
- BUG: Wrong Phi Initialization For nose_to_tail Rockets [#809](https://github.com/RocketPy-Team/RocketPy/pull/809)
- BUG: Fix StochasticFlight time_overshoot None bug [#805](https://github.com/RocketPy-Team/RocketPy/pull/805)

## [v1.9.0] - 2025-03-24

### Added

- ENH: Parallel mode for monte-carlo simulations 2 [#768](https://github.com/RocketPy-Team/RocketPy/pull/768)
- DOC: ASTRA Flight Example [#770](https://github.com/RocketPy-Team/RocketPy/pull/770)
- ENH: Add Eccentricity to Stochastic Simulations [#792](https://github.com/RocketPy-Team/RocketPy/pull/792)
- ENH: Introduce the StochasticAirBrakes class [#785](https://github.com/RocketPy-Team/RocketPy/pull/785)

### Changed

- DEP: Remove Pending Deprecations and Add Warnings Where Needed [#794](https://github.com/RocketPy-Team/RocketPy/pull/794)
- DOCS: reshape docs (closes #659) [#781](https://github.com/RocketPy-Team/RocketPy/pull/781)
- MNT: EmptyMotor class inherits from Motor(ABC) [#779](https://github.com/RocketPy-Team/RocketPy/pull/779)

### Fixed

- BUG: do not allow drawing rockets with no aerodynamic surface [#774](https://github.com/RocketPy-Team/RocketPy/pull/774)
- BUG: update flight simulation logic to include burn start time [#778](https://github.com/RocketPy-Team/RocketPy/pull/778)
- BUG: fixes get_instance_attributes for Flight objects containing a Rocket object without rail buttons [#786](https://github.com/RocketPy-Team/RocketPy/pull/786)
- BUG: fixed AGL altitude print for parachutes with lag [#788](https://github.com/RocketPy-Team/RocketPy/pull/788)
- BUG: fix the wind velocity factors usage and better visualization of uniform distributions in Stochastic Classes [#783](https://github.com/RocketPy-Team/RocketPy/pull/783)


## [v1.8.0] - 2025-01-20

To install this version, run `pip install rocketpy==1.8.0`

### Added

- DOC: EREBUS Flight Example [#757](https://github.com/RocketPy-Team/RocketPy/pull/757))
- DOC: Lince Flight Example [#752](https://github.com/RocketPy-Team/RocketPy/pull/752)
- DOC: Andromeda Flight Example [#754](https://github.com/RocketPy-Team/RocketPy/pull/754)
- ENH: create a dataset of pre-registered motors. See #664 [#744](https://github.com/RocketPy-Team/RocketPy/pull/744)
- DOC: add Defiance flight example [#742](https://github.com/RocketPy-Team/RocketPy/pull/742)
- ENH: Allow for Alternative and Custom ODE Solvers. [#748](https://github.com/RocketPy-Team/RocketPy/pull/748)
- ENH: Expansion of Encoders Implementation for Full Flights. [#679](https://github.com/RocketPy-Team/RocketPy/pull/679)

### Changed

- REL: bumps up rocketpy version to 1.8.0 [#762](https://github.com/RocketPy-Team/RocketPy/pull/762)
- ENH: Display more information in MonteCarlo prints and plots [#760](https://github.com/RocketPy-Team/RocketPy/pull/760)
- MNT: move piecewise functions to separate file [#746](https://github.com/RocketPy-Team/RocketPy/pull/746)
- DOC: flight comparison improvements [#755](https://github.com/RocketPy-Team/RocketPy/pull/755)

## [v1.7.1] - 2024-12-07

### Changed

- REL: update version to 1.7.1 in configuration files [#750](https://github.com/RocketPy-Team/RocketPy/pull/750)
- MNT: Refactor Tank's testing Assertion with CAD data. [#678](https://github.com/RocketPy-Team/RocketPy/pull/678)

### Fixed

- BUG: Correctly update atmospheric conditions after changing date and location [#743](https://github.com/RocketPy-Team/RocketPy/pull/743)


## [v1.7.0] - 2024-11-30

### Added

- DOC: GENESIS Flight Example [#734](https://github.com/RocketPy-Team/RocketPy/pull/734)
- DOC: Camoes Flight Example [#733](https://github.com/RocketPy-Team/RocketPy/pull/733)
- ENH: Callback function for collecting additional data from Monte Carlo sims [#702](https://github.com/RocketPy-Team/RocketPy/pull/702)
- ENH: Implement optional plot saving [#597](https://github.com/RocketPy-Team/RocketPy/pull/597)

### Changed

- REL: update version to 1.7.0 in configuration files [#741](https://github.com/RocketPy-Team/RocketPy/pull/741)
- MNT: Place filename save parameter to the end. [#739](https://github.com/RocketPy-Team/RocketPy/pull/739)
- DOC: improvements to developers documentation [#732](https://github.com/RocketPy-Team/RocketPy/pull/732)

### Fixed

- BUG: Allow multiple sets of stochastic fins [#737](https://github.com/RocketPy-Team/RocketPy/pull/737)
- BUG: forecast and reanalysis models - Update ECMWF dictionary values [#736](https://github.com/RocketPy-Team/RocketPy/pull/736)
- BUG: forecast and reanalysis models - move wind_speed to correct position [#735](https://github.com/RocketPy-Team/RocketPy/pull/735)
- BUG: Sideslip Angle and Damping Coefficient Calculation [#729](https://github.com/RocketPy-Team/RocketPy/pull/729)
- DOC: fixed documentation about spherical caps [#728](https://github.com/RocketPy-Team/RocketPy/pull/728)

## [v1.6.2] - 2024-11-08

### Added

- ENH: add structural to total mass ratio for motor and rocket [#713](https://github.com/RocketPy-Team/RocketPy/pull/713)

### Changed

- REL: bumps up rocketpy version to v1.6.2 [#724](https://github.com/RocketPy-Team/RocketPy/pull/724)

### Fixed

- BUG: fix export ellipses to kml function [#712](https://github.com/RocketPy-Team/RocketPy/pull/712)

## [v1.6.1] - 2024-10-10

### Changed

- REL: v1.6.1 [#708](https://github.com/RocketPy-Team/RocketPy/pull/708)
- DEP: deprecate NOAA's RuC sounding [#706](https://github.com/RocketPy-Team/RocketPy/pull/706)

### Fixed

- BUG: Fix Motor Zero Dry Mass Check [#710](https://github.com/RocketPy-Team/RocketPy/pull/710)
- BUG: Fix Environment.max_expected_height for custom atmosphere [#707](https://github.com/RocketPy-Team/RocketPy/pull/707)
- BUG: Initialize _Controller Init Parameters [#703](https://github.com/RocketPy-Team/RocketPy/pull/703)
- BUG: Rail Buttons Not Accepted in Add Surfaces [#701](https://github.com/RocketPy-Team/RocketPy/pull/701)
- BUG: Vector encoding breaks MonteCarlo export. [#704](https://github.com/RocketPy-Team/RocketPy/pull/704)
- BUG: Single Point Functions Can Not Be Defined [#700](https://github.com/RocketPy-Team/RocketPy/pull/700)
- BUG: savetxt Not Accepting lambda Functions [#698](https://github.com/RocketPy-Team/RocketPy/pull/698)

## [v1.6.0] - 2024-09-29

### Added

- REL: v1.6.0 [#697](https://github.com/RocketPy-Team/RocketPy/pull/697)
- ENH: Generic Surfaces and Generic Linear Surfaces [#680](https://github.com/RocketPy-Team/RocketPy/pull/680)
- ENH: Free-Form Fins [#694](https://github.com/RocketPy-Team/RocketPy/pull/694)
- ENH: Expand Polation Options for ND Functions. [#691](https://github.com/RocketPy-Team/RocketPy/pull/691)

## [v1.5.0] - 2024-09-15

### Added

- ENH: Adds Sensors classes [#683](https://github.com/RocketPy-Team/RocketPy/pull/683)
- DOC: Cavour Flight Example [#682](https://github.com/RocketPy-Team/RocketPy/pull/682)
- DOC: Halcyon Flight Example [#681](https://github.com/RocketPy-Team/RocketPy/pull/681)
- ENH: Adds GenericMotor.load_from_eng_file() method [#676](https://github.com/RocketPy-Team/RocketPy/pull/676)
- ENH: Introducing local sensitivity analysis [#575](https://github.com/RocketPy-Team/RocketPy/pull/575)
- ENH: Add STFT function to Function class [#620](https://github.com/RocketPy-Team/RocketPy/pull/620)
- ENH: Rocket Axis Definition [#635](https://github.com/RocketPy-Team/RocketPy/pull/635)

### Changed

- DOC: New Environment class docs pages [#644](https://github.com/RocketPy-Team/RocketPy/pull/644)

### Fixed

- ENH: Fix Orientation Param of Inertial Sensors [#688](https://github.com/RocketPy-Team/RocketPy/pull/688)
- BUG: Zero Mass Flow Rate in Liquid Motors breaks Exhaust Velocity [#677](https://github.com/RocketPy-Team/RocketPy/pull/677)
- DOC: Fix documentation dependencies [#651](https://github.com/RocketPy-Team/RocketPy/pull/651)
- DOC: Fix documentation warnings [#645](https://github.com/RocketPy-Team/RocketPy/pull/645)
- BUG: Rotational EOMs Not Relative To CDM [#674](https://github.com/RocketPy-Team/RocketPy/pull/674)
- BUG: Pressure ISA Extrapolation as "linear" [#675](https://github.com/RocketPy-Team/RocketPy/pull/675)
- BUG: fix the Frequency Response plot of Flight class [#653](https://github.com/RocketPy-Team/RocketPy/pull/653)

## [v1.4.3] - 2024-09-11

You can install this version by running `pip install rocketpy==1.4.3`

### Changed

- REL: Bump versioning to RocketPy v1.4.3 [#687](https://github.com/RocketPy-Team/RocketPy/pull/687)

### Fixed

- BUG: Rollback Prandtl-Glauert corrections for Tail and Nose. [#685](https://github.com/RocketPy-Team/RocketPy/pull/685)

## [v1.4.2] - 2024-08-03

You can install this version by running `pip install rocketpy==1.4.2`

### Changed

- REL: Bump versioning to RocketPy v1.4.2 [#648](https://github.com/RocketPy-Team/RocketPy/pull/648)
- ENH: Adding rocket radius to RailButtons class [#643](https://github.com/RocketPy-Team/RocketPy/pull/643)

### Fixed

- BUG: Time Node Merge Not Including Controllers [#647](https://github.com/RocketPy-Team/RocketPy/pull/647)

## [v1.4.1] - 2024-07-20

You can install this version by running `pip install rocketpy==1.4.1`

### Changed

- REL: Bumps rocketpy version to 1.4.1 [#646](https://github.com/RocketPy-Team/RocketPy/pull/646)
- ENH: Insert apogee state into solution list during flight simulation [#638](https://github.com/RocketPy-Team/RocketPy/pull/638)
- MNT: Refactor AeroSurfaces [#634](https://github.com/RocketPy-Team/RocketPy/pull/634)
- ENH: Environment class major refactor may 2024 [#605](https://github.com/RocketPy-Team/RocketPy/pull/605)
- MNT: Refactors the code to adopt flake8 [#631](https://github.com/RocketPy-Team/RocketPy/pull/631)
- MNT: Refactors the code to adopt pylint [#621](https://github.com/RocketPy-Team/RocketPy/pull/621)

## [1.4.0] - 2024-07-06

You can install this version by running `pip install rocketpy==1.4.0`

### Added

- DOC: Adding testing guidelines for RocketPy. [#626](https://github.com/RocketPy-Team/RocketPy/pull/626)
- ENH: CP and Thrust Eccentricity Effects Generate Roll Moment [#617](https://github.com/RocketPy-Team/RocketPy/pull/617)
- ENH: Add Prandtl-Gauss transformation to NoseCone and Tail [#609](https://github.com/RocketPy-Team/RocketPy/pull/609)
- ENH: Implement power series nose cones [#603](https://github.com/RocketPy-Team/RocketPy/pull/603)

### Changed

- ENH: Eliminating multiple plots for inertia components [#566](https://github.com/RocketPy-Team/RocketPy/pull/566)
- MNT: Fix warnings in test suite and adds support for numpy 2.0 [#623](https://github.com/RocketPy-Team/RocketPy/pull/623)
- MNT: bump minimum Python version to 3.9. [#624](https://github.com/RocketPy-Team/RocketPy/pull/624)
- DOC: Change rocketpy Landing Page to Standard Code docs [#584](https://github.com/RocketPy-Team/RocketPy/pull/584)

## [1.3.0.post1] - 2024-06-02

You can install this version by running `pip install rocketpy==1.3.0.post1`

### Fixed

- BUG: pyproject.toml Main Module Finding. [#616](https://github.com/RocketPy-Team/RocketPy/pull/616)

## [1.3.0] - 2024-06-01

You can install this version by running `pip install rocketpy==1.3.0`

### Added

- DOC: Adds prometheus data, Spaceport America 2022 [#601](https://github.com/RocketPy-Team/RocketPy/pull/601)
- ENH: Pre-calculate attributes in Rocket class [#595](https://github.com/RocketPy-Team/RocketPy/pull/595)
- ENH: Complex step differentiation [#594](https://github.com/RocketPy-Team/RocketPy/pull/594)
- ENH: Exponential backoff decorator (fix #449) [#588](https://github.com/RocketPy-Team/RocketPy/pull/588)
- ENH: Function Validation Rework & Swap `np.searchsorted` to `bisect_left` [#582](https://github.com/RocketPy-Team/RocketPy/pull/582)
- ENH: Add new stability margin properties to Flight class [#572](https://github.com/RocketPy-Team/RocketPy/pull/572)
- ENH: adds `Function.remove_outliers` method [#554](https://github.com/RocketPy-Team/RocketPy/pull/554)

### Changed

- REL: Bump versioning to RocketPy v1.3.0 [#614](https://github.com/RocketPy-Team/RocketPy/pull/614)
- ENH: Adds StochasticModel.visualize_attributes() method [#612](https://github.com/RocketPy-Team/RocketPy/pull/612)
- DOC: Monte carlo documentation updates [#607](https://github.com/RocketPy-Team/RocketPy/pull/607)
- MNT: refactor u_dot parachute method [#596](https://github.com/RocketPy-Team/RocketPy/pull/596)
- BLD: Change setup.py to pyproject.toml [#589](https://github.com/RocketPy-Team/RocketPy/pull/589)
- DEP: delete deprecated rocketpy.tools.cached_property [#587](https://github.com/RocketPy-Team/RocketPy/pull/587)
- ENH: Flight simulation speed up [#581](https://github.com/RocketPy-Team/RocketPy/pull/581)
- MNT: Modularize Rocket Draw [#580](https://github.com/RocketPy-Team/RocketPy/pull/580)
- DOC: Improvements of Environment docstring phrasing [#565](https://github.com/RocketPy-Team/RocketPy/pull/565)
- MNT: Refactor flight prints module [#579](https://github.com/RocketPy-Team/RocketPy/pull/579)
- DOC: Convert CompareFlights example notebooks to .rst files [#576](https://github.com/RocketPy-Team/RocketPy/pull/576)
- MNT: Refactor inertia calculations using parallel axis theorem [#573](https://github.com/RocketPy-Team/RocketPy/pull/573)
- ENH: Optional argument to show the plot in Function.compare_plots [#563](https://github.com/RocketPy-Team/RocketPy/pull/563)

### Fixed

- BUG: Fixes StochasticNoseCone powerseries issue #838 [#839](https://github.com/RocketPy-Team/RocketPy/pull/839)
- MNT: Alter PYPI classifier naming. [#615](https://github.com/RocketPy-Team/RocketPy/pull/615)
- DOC: Solve Dependencies Conflicts and pyproject build [#613](https://github.com/RocketPy-Team/RocketPy/pull/613)
- BUG: Fixes nose cone bluffness issue #610 [#611](https://github.com/RocketPy-Team/RocketPy/pull/611)
- BUG: plot drag curves when function source is callable [#599](https://github.com/RocketPy-Team/RocketPy/pull/599)
- BUG: Fix minor type hinting problems [#598](https://github.com/RocketPy-Team/RocketPy/pull/598)
- BUG: Optional Dependencies Naming in pyproject.toml. [#592](https://github.com/RocketPy-Team/RocketPy/pull/592)
- BUG: Swap rocket.total_mass.differentiate for motor.total_mass_flow rate [#585](https://github.com/RocketPy-Team/RocketPy/pull/585)
- BUG: export_eng 'Motor' method would not work for liquid motors. [#559](https://github.com/RocketPy-Team/RocketPy/pull/559)

## [v1.2.2] - 2024-03-22

You can install this version by running `pip install rocketpy==1.2.2`

- BUG: wrong rocket mass in parachute u dot method [#569](https://github.com/RocketPy-Team/RocketPy/pull/569)

## [v1.2.1] - 2024-02-22

You can install this version by running `pip install rocketpy==1.2.1`

### Fixed

- BUG: Add reference area factor correction to aero surfaces (solves #557) [#558](https://github.com/RocketPy-Team/RocketPy/pull/558)

## [v1.2.0] - 2024-02-12

You can install this version by running `pip install rocketpy==1.2.0`

### Added

- ENH: Function Support for CSV Header Inputs [#542](https://github.com/RocketPy-Team/RocketPy/pull/542)
- ENH: Argument for Optional Mutation on Function Discretize [#519](https://github.com/RocketPy-Team/RocketPy/pull/519)
- ENH: Add of a line for saving the filtered dataset [#518](https://github.com/RocketPy-Team/RocketPy/pull/518)
- ENH: Shepard Optimized Interpolation - Multiple Inputs Support [#515](https://github.com/RocketPy-Team/RocketPy/pull/515)
- ENH: adds new Function.savetxt method [#514](https://github.com/RocketPy-Team/RocketPy/pull/514)
- DOC: add juno3 flight example [#513](https://github.com/RocketPy-Team/RocketPy/pull/513)
- ENH: add Function.low_pass_filter method [#508](https://github.com/RocketPy-Team/RocketPy/pull/508)
- ENH: Air Brakes [#426](https://github.com/RocketPy-Team/RocketPy/pull/426)
-

### Changed

- MNT: Final refactor before v1.2 [#553](https://github.com/RocketPy-Team/RocketPy/pull/553)
- ENH: Plotting both power on and off drag curves in a single plot [#547](https://github.com/RocketPy-Team/RocketPy/pull/547)
- DOC: Replacing git clone command with curl in notebooks. [#544](https://github.com/RocketPy-Team/RocketPy/pull/544)
- DOC: Installing imageio library on dispersion analysis notebook [#540](https://github.com/RocketPy-Team/RocketPy/pull/540)
- MNT: improve the low pass filter and document an example [#538](https://github.com/RocketPy-Team/RocketPy/pull/538)
- MNT: Encapsulate quaternion conversions [#537](https://github.com/RocketPy-Team/RocketPy/pull/537)
- ENH: Precalculate Barometric Height [#511](https://github.com/RocketPy-Team/RocketPy/pull/511)
- ENH: optimize get_value_opt in class Function [#501](https://github.com/RocketPy-Team/RocketPy/pull/501)
- DOC: Update Header Related Docs [#495](https://github.com/RocketPy-Team/RocketPy/pull/495)
- ENH: Function Reverse Arithmetic Priority [#488](https://github.com/RocketPy-Team/RocketPy/pull/488)
- MNT: Add repr method to Parachute class [#490](https://github.com/RocketPy-Team/RocketPy/pull/490)

### Fixed

- BUG: Update flight trajectory plot axes limits [#552](https://github.com/RocketPy-Team/RocketPy/pull/552)
- BUG: fix `get_controller_observed_variables` in the air brakes examples [#551](https://github.com/RocketPy-Team/RocketPy/pull/551)
- MNT: small fixes before v1.2 [#550](https://github.com/RocketPy-Team/RocketPy/pull/550)
- BUG: Elliptical Fins Draw [#548](https://github.com/RocketPy-Team/RocketPy/pull/548)
- BUG: 3D trajectory plot not labeling axes [#533](https://github.com/RocketPy-Team/RocketPy/pull/533)
- FIX: EmptyMotor is breaking the Rocket.draw() method [#516](https://github.com/RocketPy-Team/RocketPy/pull/516)
- BUG: fin_flutter_analysis doesn't find any fin set [#510](https://github.com/RocketPy-Team/RocketPy/pull/510)
- ENH: Parachute trigger doesn't work if "Apogee" is used instead of "apogee" [#489](https://github.com/RocketPy-Team/RocketPy/pull/489)


## [v1.1.5] - 2024-01-21

You can install this version by running `pip install rocketpy==1.1.5`

### Fixed

- BUG: Parachute Pressures not being Set before All Info. [#534](https://github.com/RocketPy-Team/RocketPy/pull/534)
- BUG: Invalid Arguments on Two Dimensional Discretize. [#521](https://github.com/RocketPy-Team/RocketPy/pull/521)

## [v1.1.4] - 2023-12-09

You can install this version by running `pip install rocketpy==1.1.4`

### Fixed

- FIX: changes Generic Motor exhaust velocity to cached property [#497](https://github.com/RocketPy-Team/RocketPy/pull/497)
- DOC: Change from % to ! in the first cell to run properly in Colab. [#496](https://github.com/RocketPy-Team/RocketPy/pull/496)

## [v1.1.3] - 2023-11-29

You can install this version by running `pip install rocketpy==1.1.3`

### Fixed

- FIX: Never ending Flight simulations when using a GenericMotor [#497](https://github.com/RocketPy-Team/RocketPy/pull/497)
- FIX: Broken Function.get_value_opt for N-Dimensional Functions [#492](https://github.com/RocketPy-Team/RocketPy/pull/492)

## [v1.1.2] - 2023-11-27

You can install this version by running `pip install rocketpy==1.1.2`

### Fixed

- BUG: Function breaks if a header is present in the csv file [#485](https://github.com/RocketPy-Team/RocketPy/pull/485)

## [v1.1.1] - 2023-11-24

You can install this version by running `pip install rocketpy==1.1.1`

### Added

- ENH: Prevent out of bounds Tanks from Instantiation #484 [#484](https://github.com/RocketPy-Team/RocketPy/pull/484)
- DOC: Added this changelog file [#472](https://github.com/RocketPy-Team/RocketPy/pull/472)

### Fixed

- HOTFIX: Tanks Overfill not Being Detected [#479](https://github.com/RocketPy-Team/RocketPy/pull/479)
- HOTFIX: 2D .CSV Function and missing set_get_value_opt call [#478](https://github.com/RocketPy-Team/RocketPy/pull/478)
- HOTFIX: Negative Static Margin [#476](https://github.com/RocketPy-Team/RocketPy/pull/476)

## [v1.1.0] - 2023-11-19

You can install this version by running `pip install rocketpy==1.1.0`

### Added

- DOC: first simulation all_info [#466](https://github.com/RocketPy-Team/RocketPy/pull/466)
- DOC: Documentation for Function Class Usage [#465](https://github.com/RocketPy-Team/RocketPy/pull/465)
- DOC: add documentation for flight data export. [#464](https://github.com/RocketPy-Team/RocketPy/pull/464)
- ENH: Add mass_flow_rate() to GenericMotor class [#459](https://github.com/RocketPy-Team/RocketPy/pull/459)
- DOC: Add documentation on how to build the docs [#452](https://github.com/RocketPy-Team/RocketPy/pull/452)
- ENH: draw motors [#436](https://github.com/RocketPy-Team/RocketPy/pull/436)
- ENH: new Flight.get_solution_at_time() method [#441](https://github.com/RocketPy-Team/RocketPy/pull/441)
- ENH: rocket drawing [419](https://github.com/RocketPy-Team/RocketPy/pull/419)
- ENH: Adding Stability Margin with Mach dependency [#377](https://github.com/RocketPy-Team/RocketPy/pull/377)

### Changed

- ENH: Clean Plots and Prints sub packages init files [#457](https://github.com/RocketPy-Team/RocketPy/pull/457)
- ENH: Add \_MotorPlots Inheritance to Motor Plots Classes [#456](https://github.com/RocketPy-Team/RocketPy/pull/456)
- ENH: Spherical Caps Included in Total Length [#455](https://github.com/RocketPy-Team/RocketPy/pull/455)
  - Important: This changes behavior of `TankGeometry.add_spherical_caps()`
- DOC: improve mass and inertia docs [#445](https://github.com/RocketPy-Team/RocketPy/pull/445)
- DOC: organize flight examples folder [#429](https://github.com/RocketPy-Team/RocketPy/pull/429)

### Fixed

- BUG: Fix find_input() Function to Return a Single Value [#471](https://github.com/RocketPy-Team/RocketPy/pull/471)
- MNT: Refactor exhaust velocity calculation to avoid ZeroDivisionError [#470](https://github.com/RocketPy-Team/RocketPy/pull/470)
- DOC: refactor dispersion analysis notebook [#463](https://github.com/RocketPy-Team/RocketPy/pull/463)
- DOC: fix positions and coordinate system documentation page [#454](https://github.com/RocketPy-Team/RocketPy/pull/454)
- BUG: User input checks added for Function class [#451](https://github.com/RocketPy-Team/RocketPy/pull/451)
- MNT: fix env plots legends [#440](https://github.com/RocketPy-Team/RocketPy/pull/440)
- BUG: flight.prints.max_values() fails when launching an EmptyMotor [#438](https://github.com/RocketPy-Team/RocketPy/pull/438)
- MNT: Fix env plots max heights [#433](https://github.com/RocketPy-Team/RocketPy/pull/433)
- BUG: Maintaining Extrapolation when Adding Discrete Functions with Constants [#432](https://github.com/RocketPy-Team/RocketPy/pull/432)


# [v1.0.1] - 2023-10-07

You can install this version by running `pip install rocketpy==1.0.1`

### Fixed

- BUG: Remove NoseCone Warning [#428](https://github.com/RocketPy-Team/RocketPy/pull/428)
- BUG: motor coordinates [#423](https://github.com/RocketPy-Team/RocketPy/pull/423)
