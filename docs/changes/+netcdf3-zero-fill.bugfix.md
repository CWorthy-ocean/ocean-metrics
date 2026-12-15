Exact zeros in netCDF-3 files (CDF-5, as ParallelIO writes ROMS output, and the classic formats many grids use) no longer read as missing through a kerchunk reference, where run health counted them as non-finite.
* A variable without a `_FillValue` now reads as it does from a netCDF-4 file: only netCDF's default fill for its type (9.97e36 for floating point) is missing, as are values a declared `_FillValue` or `missing_value` names.
* `ensure_catalog` and forcing references (`ref=`) rebuild a reference made before this fix once; rebuild one you made with `make_kerchunk` or `build_kerchunk` yourself.
* Saved comparisons, run-health steps and input-health tables are recomputed once.
