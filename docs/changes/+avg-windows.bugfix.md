Records of ROMS averaged output are timed at the middle of their averaging window, so `_bgc_avg` and `_cdr` records are no longer matched, binned or reported one window late.
* The window is read from `avg_begin_time` and `avg_end_time` (ucla-roms 0.16.0 and later); for older output, declare where the stamps fall with the catalog entry's `time_stamp` (`"start"`, `"center"` or `"end"`). Averages that declare neither warn.
* A time in seconds is rounded to the nearest second instead of truncated, and counts from the date its coordinate states when the entry has no `reference_date`; with no date anywhere it is an error, not 2000-01-01.
* A `_cdr` file written without averaging is read as snapshots.
