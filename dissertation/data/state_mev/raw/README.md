# State-level MEV raw inputs

Raw source files for the state-level MEV set (arm D, H3.2 / H4.3). Shared by the
dynamic design, the resolved holdout and the EDA. Derived tables go in `../derived/`.

## Files

| File | Source | Downloaded | Notes |
|---|---|---|---|
| `State_Policy_Uncertainty.xlsx` | Baker, Davis and Levy, state-level Economic Policy Uncertainty, https://www.policyuncertainty.com/state_epu.html ("Download Data") | 2026-12-08 | One sheet, monthly, 1985-01 to 2025-12. Columns `EPU_National{ST}`, `EPU_State{ST}`, `EPU_Composite{ST}` for 50 states + DC. SHA-256 `e244701f6830dfd2845cc6deb87817cfa4c12aefdf6194858e8ca201c2517d19` |

FRED series (`{ST}UR`, `{ST}STHPI`, `{ST}PHCI`, `USPHCI`, regional CPI `CUUR0100SA0`..`CUUR0400SA0`;
157 series) are downloaded by `dissertation/scripts/state_mev/build_state_mev.py` and cached in
`fred/<SERIES_ID>.csv`. Later runs reuse the cache, so the numbers stay fixed even if FRED revises
the data; `--refresh` downloads again. Fetch dates are recorded in `../derived/MANIFEST.json`.

## Known data properties

- Only `EPU_State{ST}` (EPU-S) is used.
- `EPU_State` is exactly 0 in 57 state-months between 2006 and 2016 (SD 21, DE 10, DC 6, WY 4, NH 4,
  MT 3, HI 3, AL 2, MS 2, LA 1), so `pct_change` is undefined there. Planned transform: first
  difference of log(1 + EPU), the zero-safe version of the percentage change used for USEPUINDXM.
- Levels differ widely across states (2006-2016 means: CA 105.7, WY 99.0, ND 32.1, DC 24.7).

## Citation

S. R. Baker, S. J. Davis, and J. A. Levy, "State-level economic policy uncertainty," *J. Monetary
Econ.*, vol. 132, pp. 81-99, 2022, doi: 10.1016/j.jmoneco.2022.08.004.
