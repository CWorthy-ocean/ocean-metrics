Records of ROMS averaged output are timed at the middle of their averaging window, so `_bgc_avg` and `_cdr` records are no longer matched, binned or reported one window late, and a rebuilt catalog's time coverage spans the windows.
* The window is read from `avg_begin_time` and `avg_end_time`, which ucla-roms writes from 0.16.0 (`_cdr` from 0.13.1); for older output, declare where the stamps fall with the catalog entry's `time_stamp` (`"start"`, `"center"` or `"end"`).
* A time in seconds is rounded to the nearest second instead of truncated, and a hand-written entry without `reference_date` counts from the date the time coordinate states, or fails if it states none, instead of assuming 2000-01-01.
* A `_cdr` file written without averaging is read as snapshots.
