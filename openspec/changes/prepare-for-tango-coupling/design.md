# Design

## Context

What we found reading the code at `efc3bea` and running it on the synthetic example data (`example_DH_data.xlsx`, `Munich_tech_data.xlsx`) with Python 3.12 and HiGHS (`appsi_highs`):

| Case | Model size | HiGHS solve | Objective |
|---|---|---|---|
| N1, 4 representative days | 4,400 variables | 0.6 s, optimal | EUR 19,403,870 |
| N1, 24 representative days | 27,455 variables | 1.2 s, optimal | EUR 22,305,869 |
| N4 (HT-BTES, 150 boreholes), 4 days | 13,645 variables | about 20 min, gap 0.43% | EUR 19,767,077 |
| N2 (revORC) | | does not run | the `.joblib` bundles are not in the repository |

- Entry points `run_rd.py`, `run_full.py`, `run_rh.py`, each a `main()` configured by environment variables; `run_rd.py` is the core the others import from.
- `src/models/rd_model.py` `DistrictHeatingModel` (`build`, `solve`, `get_results`, `compute_lcoh`); the geothermal (SAPHEA) and revORC blocks are added after `build()` by functions in `run_rd.py`.
- Brine inputs come from the `Geothermal Resource` sheet as single values (`data_loader.py` `load_geothermal_resource`); hourly supply, return and ambient temperatures are one series for all years.
- Results are written as files under `results/rd/`; `get_results()` returns only the objective, capacities and annual generation.

## Decisions

### D1: Small pull requests, one concern each

Each mandatory, proposed change is a separate pull request, stacked in this order so each can be reviewed alone: solver and dependencies; tests and CI; packaging and import side effects; reporting fixes. The first three do not change any result, and the tests show it. The reporting fixes change reported values only, never the objective, and say which values change.

### D2: HiGHS by default, Gurobi still available

A free default solver lets anyone, including CI and TANGO users, run the model. Gurobi stays selectable for the large cases where it is faster; its options are passed only to Gurobi. We have not compared HiGHS with Gurobi results, because we have no Gurobi licence; HiGHS solved the small cases to optimality and the HT-BTES case to a 0.43% gap.

### D3: Tests freeze today's results on small cases

The tests run N1 at 4 and 24 representative days with HiGHS and compare the objective, capacities and representative-day dispatch with stored values. They take seconds. The HT-BTES case takes about 20 minutes with HiGHS and is not part of CI.

### D4: One revORC model for both of us

TANGO couples the revORC through NTUA's RevORCHP-SM package. If this model keeps its own copy of older scripts, the two models disagree about the same plant. We propose depending on NTUA's released package instead, once its packaged release exists; until then this is listed, not drafted.

### D5: A library interface comes after agreement

A clean interface (build a case, solve, read results as data) is the largest change and shapes how TANGO calls the model, so we draft it only after we agree on it and on the requested items 8 to 12.

## Who does what

To agree. We have drafted items 1 to 4.

| Item | Kind | Proposed | Agreed |
|---|---|---|---|
| 1. Solver setting, tsam pin | Mandatory, proposed | TANGO team (drafted) | |
| 2. Regression tests and CI | Mandatory, proposed | TANGO team (drafted) | |
| 3. Installable package, no import side effects | Mandatory, proposed | TANGO team (drafted) | |
| 4. Reporting fixes | Mandatory, proposed | TANGO team (drafted) | |
| 5. Library interface | Mandatory, proposed | TANGO team, after agreement | |
| 6. NTUA's revORC package | Mandatory, proposed | open | |
| 7. Tagged releases | Mandatory, proposed | author | |
| 8–13. Requested items | Mandatory, requested | author | |

## Reporting bugs found

- The cost breakdown reads a technology's `carrier`, but the data loader stores `energy_carrier`; the Carrier column is empty and electricity-driven technologies are costed at the flat fuel price instead of the hourly electricity price in `Fuel_cost_EUR`. The objective is not affected.
- The Excel dispatch sheets use the base-year demand for every year (for 2045: 79,815 MWh in the sheet against 86,201 MWh in `dispatch_hourly_2045.csv`).
- The user guide says `dispatch_hourly_<yr>.csv` contains reinjected heat and the revORC mode; it does not.
- Not fixed, only noted: the hourly dispatch rebuilt from representative days differs from the hourly demand by up to 9 MW; `rep_dispatch_<yr>.csv` balances.

## Assumption: this model decides the dispatch

We assume this model's MILP decides the hourly dispatch, including when the revORC runs as an ORC or as a heat pump and how much heat goes to storage. TANGO does not re-optimize it: TANGO passes in the brine and network conditions, reads the dispatch back, and uses it to drive its subsurface and plant models. TANGO's own optimizer would at most vary a few design choices around the model (for example the number of wells), with this model solving the dispatch inside each run. Please tell us if you see it differently.

## Open Questions

Each question says why we ask it. To answer, open the "Files changed" tab of the pull request, hover over the question's line and click "+" to comment; each answer then gets its own thread. A short answer is fine, and "I don't know yet" is a useful answer too.

1. **How is the reinjection temperature computed?** TANGO's reservoir model needs the temperature of the brine sent back into the ground each hour, because it determines how fast the reservoir cools. Today the model has `T_inject_min` (45 °C in the example data) but does not report an hourly reinjection temperature. It depends on what the brine passed through in that hour: direct heat exchange only, the ORC running in parallel, the heat pump in series cooling the brine further, or BTES charging; and on how much of the flow was reinjected unused. How would you compute it per hour from the model's variables? And is `T_inject_min` a hard lower limit that the dispatch must respect, or a design value that the real temperature may differ from?

2. **How should TANGO pass in network temperatures?** The supply and return temperatures come from one hourly series (`supply_temp`, `return_temp` in the demand data), used for every milestone year. TANGO's scenarios may lower network temperatures over the years, which changes the heat-pump COP and how much heat the brine can deliver directly. You mentioned a "small change" would let the model read them per year. What do you have in mind: one column per year, like `corrected_demand_<year>`, or something else?

3. **Should the brine conditions change over the years?** Brine flow, production temperature, `T_inject_min` and pressure are read once from the `Geothermal Resource` sheet, and the doublet's capacity is derived from them once for the whole horizon. In TANGO the reservoir cools over the decades, so the production temperature in 2045 will be lower than in 2025. Can the model take these values per milestone year? Is that a small change, or does it touch constraints that assume a single value (for example the doublet capacity)?

4. **Will the model use NTUA's revORC package?** Your `revers_surrogates/` folder contains an older copy of NTUA's surrogate scripts. TANGO will use NTUA's published package, RevORCHP-SM 1.0.2. If both models use the same package, they agree on the plant's performance. Would you switch to it? Your code also loads a heat-pump bundle trained for series operation (`…hp55_75_out35_45_sourcebalanced.joblib`, dated 2026-07-30). Is that bundle in NTUA's package, or is it your own? And can you share the `.joblib` bundles with us? Without them scenario N2 does not run.

5. **Which formulation should TANGO use?** The repository has three: representative days (`run_rd.py`), the full year (`run_full.py`) and representative hours (`run_rh.py`, marked experimental in `docs/getting_started.md`). Representative days solve in seconds; the full year is slower but gives a true hourly dispatch. Which one do you consider the reference? Should TANGO leave representative hours out for now?

6. **How should hourly dispatch be read from representative days?** TANGO's subsurface model steps through every hour of the year. When we expand the representative-day dispatch back to 8,760 hours (as the model does for `dispatch_hourly_<year>.csv`), it differs from the hourly demand by up to 9 MW in some hours, while the per-representative-day results (`rep_dispatch_<year>.csv`) balance exactly. Is that mismatch expected from the method? Is there a way you would prefer TANGO to rebuild the hourly profile, or should TANGO use the representative days directly?

7. **Is HiGHS acceptable as the default solver?** Our pull request makes HiGHS (free) the default and keeps Gurobi selectable, so that anyone, including CI and TANGO users without a licence, can run the model. HiGHS solved the small cases to optimality and the HT-BTES case to a 0.43% gap, but we could not compare its results with Gurobi's because we have no licence. Does anything depend on Gurobi-specific behavior, for example the `NumericFocus` option (`GRB_NUMERIC_FOCUS` in `run_rd.py`)?

8. **Is the HT-BTES library still valid for other temperatures?** The HT-BTES model uses a precomputed library of storage behavior (`design_library.json`, built by `data/btes/gen/build_model_library.py` from simulation output). If TANGO passes a different production temperature or different network temperatures than the ones used to build the library, can the library still be used, or does it need to be regenerated? If it needs regenerating, how long do the underlying simulations take, and which tool produces them?

9. **Why is N1 infeasible in the full-year and representative-hours models?** With the example data and HiGHS, scenario N1 solves in `run_rd.py` but is infeasible in `run_full.py` and `run_rh.py`. This happens on the unchanged code too, so it is not caused by our pull requests. Is it infeasible with Gurobi as well? One possible cause is the geothermal must-run (the plant always on at its minimum load) against low summer demand, which the representative days might smooth out.

10. **Should the cost report price ambient and waste heat the way the objective does?** The objective prices the carriers "ambient heat" and "waste heat*" at the hourly electricity price, but the cost-breakdown report does so only for "electricity", so the reported costs do not add up to the objective. Which is intended? Our reporting pull request fixes a related bug (an empty Carrier column) but does not change this.

11. **Where should data files be found after installation?** After a regular (non-editable) `pip install`, the revORC surrogate folder, its map cache and the default HT-BTES library are still looked up next to the source checkout, so the installed model cannot find them. Would an environment variable that points to them (for example `DH_MULTIYEAR_ROOT`) work for you, or would you prefer another way?

12. **Should solver statistics be reported for HiGHS?** `computational_params.csv` reads its statistics from Gurobi's model object, so with HiGHS the solver columns are empty. Would you like it to report HiGHS's statistics too (solve time, gap, model size)?

13. **Should these documents stay in your repository?** This proposal is in an `openspec/` folder, a format we use in TANGO to agree on changes before writing code. You can keep the folder, so the agreed decisions stay next to the code, or we can move the discussion to a pull request or issue and leave your repository without it. Either is fine with us.
