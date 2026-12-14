"""The times of ROMS averaged output: each record at the middle of its window.

ucla-roms stamps a ``_bgc_avg`` or ``_cdr`` record at the end of its averaging window,
and a physics ``_avg`` record at the mean of its steps' times (the middle plus half a
step). From 0.16.0 every averages file also carries the window, ``avg_begin_time`` and
``avg_end_time``. The files here are small synthetic ones in that layout, written with
netCDF4 directly so that an unwritten window record holds the netCDF fill value, as it
does in a ``_cdr`` file written without averaging.
"""

from __future__ import annotations

import warnings

import netCDF4
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ocean_metrics import align as A
from ocean_metrics import build, catalog, operators, roms, sources
from ocean_metrics.run_health import health

NS, NY, NX = 2, 3, 4
DAY = 86400.0
EPOCH = np.datetime64("2000-01-01T00:00:00")
#: Accumulated float time is never exact. The written stamps sit a few microseconds
#: *past* their second, where the old truncating cast still landed on the right second,
#: so the window tests fail on the old code because of the windows, not the rounding.
#: Rounding a stamp just *short* of its second is tested on its own.
NOISE = 3e-6


def _secs(when) -> float:
    return float((np.datetime64(when, "s") - EPOCH) / np.timedelta64(1, "s"))


def _write(path, ends, *, kind="bgc", windows="all", fill_attr=False, step=DAY):
    """Write one UCLA-style averages file with a record per window ending at ``ends``.

    ``kind`` is ``"bgc"`` (``avg_`` long names, no ``type``), ``"cdr"`` (neither),
    ``"avg"`` (physics: ``type = "ROMS averages file"``, stamped at the mean of the
    steps' times, here 60 s steps) or ``"his"`` (``type = "ROMS history file"``:
    snapshots at ``ends``). ``windows`` is ``"all"``, ``"none"`` (both window
    variables defined, no record written: the fill), ``"first"`` (only the first record
    written) or ``"absent"`` (no window variables, ucla-roms before 0.16.0). The
    record ``i`` field is ``i + 1`` everywhere.
    """
    ends = np.array([_secs(e) for e in ends])
    begins = ends - step
    if kind == "avg":
        stamps = (begins + ends) / 2 + 30.0
    else:
        stamps = ends + NOISE
    with netCDF4.Dataset(path, "w") as nc:
        nc.createDimension("time", None)
        nc.createDimension("s_rho", NS)
        nc.createDimension("eta_rho", NY)
        nc.createDimension("xi_rho", NX)
        nc.hc, nc.Vtransform, nc.theta_s, nc.theta_b = 20.0, 2, 6.0, 3.0
        if kind == "avg":
            nc.type = "ROMS averages file"
        elif kind == "his":
            nc.type = "ROMS history file"
        rho = ("eta_rho", "xi_rho")
        lon, lat = np.meshgrid(200.0 + np.arange(NX), 10.0 + np.arange(NY))
        for name, value in (
            ("lon_rho", lon),
            ("lat_rho", lat),
            ("h", np.full((NY, NX), 100.0)),
            ("mask_rho", np.ones((NY, NX))),
            ("angle", np.zeros((NY, NX))),
            ("pm", np.full((NY, NX), 1 / 5000.0)),
            ("pn", np.full((NY, NX), 1 / 5000.0)),
        ):
            nc.createVariable(name, "f8", rho)[:] = value
        sigma = np.linspace(-1.0, 0.0, NS + 1)
        nc.createVariable("sigma_r", "f8", ("s_rho",))[:] = (sigma[1:] + sigma[:-1]) / 2
        nc.createVariable("Cs_r", "f8", ("s_rho",))[:] = (sigma[1:] + sigma[:-1]) / 2
        t = nc.createVariable("ocean_time", "f8", ("time",))
        t.long_name, t.units = "Time since 2000/01/01", "second"
        t[:] = stamps
        if windows != "absent":
            fill = netCDF4.default_fillvals["f8"] if fill_attr else None
            for name, values in (("avg_begin_time", begins), ("avg_end_time", ends)):
                var = nc.createVariable(name, "f8", ("time",), fill_value=fill)
                var.units = "second"
                if windows == "all":
                    var[:] = values
                elif windows == "first":
                    var[0] = values[0]
        field = np.arange(1.0, len(ends) + 1)[:, None, None, None]
        temp = nc.createVariable("temp", "f4", ("time", "s_rho", *rho))
        temp.long_name = "avg_temp" if kind == "bgc" else "potential temperature"
        temp[:] = np.broadcast_to(field, (len(ends), NS, NY, NX))
        alk = nc.createVariable("ALK", "f4", ("time", "s_rho", *rho))
        alk.long_name = "avg_Alkalinity" if kind == "bgc" else "Alkalinity"
        alk[:] = np.broadcast_to(field, (len(ends), NS, NY, NX))
        zeta = nc.createVariable("zeta", "f4", ("time", *rho))
        zeta[:] = np.zeros((len(ends), NY, NX))
    return path


def _days(first: str, n: int) -> list[np.datetime64]:
    """``n`` daily window ends, the first at midnight after ``first``."""
    start = np.datetime64(first, "s")
    return [start + np.timedelta64(i + 1, "D") for i in range(n)]


def _catalog(isolated_catalogs, **entries) -> None:
    """Save ``entries`` (``name=(path_or_url, metadata)``) as catalog ``avg``."""
    cat = build.new_catalog(title="averaged output")
    for name, (url, metadata) in entries.items():
        build.add_source(cat, name, str(url), **metadata)
    build.save(cat, isolated_catalogs / "avg.yaml")
    sources.read.cache_clear()


def _read(name: str) -> xr.Dataset:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return sources.read(f"avg:{name}")


def _times(ds) -> list[np.datetime64]:
    return list(ds["time"].values.astype("datetime64[s]"))


# ======================================================================================
# Decoding: rounding and the epoch
# ======================================================================================


def test_seconds_round_to_the_second_they_stand_for():
    got = roms.decode_relative_time(
        np.array([86399.9999999, 90.5, np.nan]), 1, "2000-01-01"
    )
    assert got[0] == np.datetime64("2000-01-02T00:00:00")
    assert got[1] == np.datetime64("2000-01-01T00:01:30")  # half rounds to even
    assert np.isnat(got[2])
    # integers stay exact, whatever their size
    big = np.array([10**9 + 1], dtype="int64")
    assert roms.decode_relative_time(big, 1, "2000-01-01")[0] == np.datetime64(
        "2000-01-01T00:00:00"
    ) + np.timedelta64(10**9 + 1, "s")


def test_seconds_count_from_the_date_the_coordinate_states():
    t = xr.DataArray(
        [0.0, DAY],
        dims="time",
        attrs={"long_name": "Time since 2012/01/01", "units": "second"},
    )
    ds = xr.Dataset({"ocean_time": t})
    assert _times(roms._decode_time(ds, {})) == [
        np.datetime64("2012-01-01T00:00:00"),
        np.datetime64("2012-01-02T00:00:00"),
    ]
    # the entry's reference_date still wins over the coordinate's
    out = roms._decode_time(ds, {"reference_date": "2000-01-01"})
    assert _times(out)[0] == np.datetime64("2000-01-01T00:00:00")
    # and with neither, seconds fail as hours and days do, not as 2000-01-01
    bare = xr.Dataset({"ocean_time": ("time", [0.0], {"units": "second"})})
    with pytest.raises(ValueError, match="no 'reference_date'"):
        roms._decode_time(bare, {})


# ======================================================================================
# The file's own windows, through the catalog read every caller takes
# ======================================================================================


@pytest.mark.parametrize("kind", ["bgc", "cdr", "avg"])
def test_a_record_is_stamped_at_the_middle_of_its_window(
    tmp_path, isolated_catalogs, kind
):
    path = _write(tmp_path / f"out_{kind}.nc", _days("2012-01-01", 3), kind=kind)
    _catalog(isolated_catalogs, out=(path, {}))
    ds = _read("out")
    assert _times(ds) == [
        np.datetime64("2012-01-01T12:00:00"),
        np.datetime64("2012-01-02T12:00:00"),
        np.datetime64("2012-01-03T12:00:00"),
    ]
    assert ds["time"].attrs[A.STAMP_ATTR] == "center"
    fields = [n for n in ds.data_vars if "time" in ds[n].dims and ds[n].ndim > 1]
    assert fields
    for name in fields:
        assert ds[name].attrs["cell_methods"] == "time: mean", name
    for name in roms.AVG_WINDOW_VARIABLES:  # the windows are not means of anything
        assert "cell_methods" not in ds[name].attrs, name


def test_the_catalog_covers_the_windows_not_the_stamps(tmp_path, isolated_catalogs):
    """Written at window ends, the stamps alone would start the coverage a day late."""
    path = _write(tmp_path / "bgc.nc", _days("2012-01-01", 3))
    _catalog(isolated_catalogs, bgc=(path, {}))
    meta = catalog.resolve("avg:bgc").metadata
    assert (meta["time_coverage_start"], meta["time_coverage_end"]) == (
        "2012-01-01",
        "2012-01-04",
    )


def test_windows_survive_a_kerchunk_reference(tmp_path, isolated_catalogs):
    files = [
        _write(tmp_path / f"bgc.{i}.nc", _days(f"2012-01-0{i + 1}", 1))
        for i in range(3)
    ]
    refs = build.make_kerchunk(files, out=tmp_path / "refs.json")
    _catalog(isolated_catalogs, bgc=(refs, {}))
    ds = _read("bgc")
    assert _times(ds) == [np.datetime64(f"2012-01-0{i + 1}T12:00:00") for i in range(3)]


@pytest.mark.parametrize("fill_attr", [False, True], ids=["raw-fill", "FillValue"])
def test_filled_windows_mean_snapshots(tmp_path, isolated_catalogs, fill_attr):
    """A ``_cdr`` file written without averaging fills both window variables."""
    path = _write(
        tmp_path / "cdr.nc",
        _days("2012-01-01", 2),
        kind="cdr",
        windows="none",
        fill_attr=fill_attr,
    )
    _catalog(isolated_catalogs, cdr=(path, {}))
    ds = _read("cdr")
    assert _times(ds) == [
        np.datetime64("2012-01-02T00:00:00"),
        np.datetime64("2012-01-03T00:00:00"),
    ]
    assert A.STAMP_ATTR not in ds["time"].attrs
    assert ds[ALK].attrs["cell_methods"] == "time: point"


def test_a_source_mixing_windowed_and_filled_records_is_refused(
    tmp_path, isolated_catalogs
):
    path = _write(tmp_path / "mixed.nc", _days("2012-01-01", 3), windows="first")
    _catalog(isolated_catalogs, mixed=(path, {}))
    with pytest.raises(ValueError, match="2 of the 3 records have no averaging window"):
        _read("mixed")


def test_health_reports_each_record_at_the_middle_of_its_window(
    tmp_path, isolated_catalogs, monkeypatch
):
    path = _write(tmp_path / "bgc.nc", _days("2012-01-01", 2))
    _catalog(isolated_catalogs, bgc=(path, {}))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        result = health("avg:bgc", cache=False)
    assert sorted(pd.DatetimeIndex(result.steps["time"].unique())) == [
        pd.Timestamp("2012-01-01T12:00:00"),
        pd.Timestamp("2012-01-02T12:00:00"),
    ]


# ======================================================================================
# Binning against the windows
# ======================================================================================


#: ``ALK`` as the read names it (renamed to its standard name).
ALK = build.ROMS_STANDARD_NAMES["ALK"]


def _lane(ds) -> xr.DataArray:
    return ds[ALK].isel(s_rho=-1, eta_rho=1, xi_rho=1, drop=True)


def test_a_daily_mean_lands_in_the_month_it_averages(tmp_path, isolated_catalogs):
    """Jan 31's mean, written at Feb 1 00:00, is January's: the bin it was late into."""
    path = _write(tmp_path / "bgc.nc", _days("2012-01-01", 40))
    _catalog(isolated_catalogs, bgc=(path, {}))
    test = _lane(_read("bgc"))
    reference = xr.DataArray(
        [0.0, 0.0],
        dims="time",
        coords={"time": pd.to_datetime(["2012-01-01", "2012-02-01"])},
        attrs={"cell_methods": "time: mean"},
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        binned, _, report = A.match_axis(test, reference, over="time")
    assert report["match_method"] == "mean"
    # record i holds i + 1: January is days 1-31, February's first nine days 32-40
    assert binned.values.tolist() == [16.0, 36.0]


def test_a_declared_middle_is_not_mistaken_for_a_window_start(
    tmp_path, isolated_catalogs
):
    """Windows from noon to noon have their middles at midnight."""
    ends = [
        np.datetime64("2012-01-01T12:00:00") + np.timedelta64(i, "D")
        for i in range(1, 4)
    ]
    path = _write(tmp_path / "noon.nc", ends)
    _catalog(isolated_catalogs, noon=(path, {}))
    test = _lane(_read("noon"))
    assert A.infer_bin_anchor(test["time"].values) == "start"  # what a guess says
    assert A.bin_anchor_of(test, "time") == "center"
    # an instant at 06:00 on Jan 2 is inside the first window (Jan 1 12:00 to Jan 2
    # 12:00), not the second
    reference = xr.DataArray(
        [0.0], dims="time", coords={"time": pd.to_datetime(["2012-01-02T06:00"])}
    )
    moved, _, report = A.match_axis(
        test, reference, over="time", method="contained", min_overlap=1
    )
    assert report["bin_anchor"] == "center"
    assert moved.values.tolist() == [1.0]


def test_a_declared_middle_bins_a_finer_reference_into_the_right_window(
    tmp_path, isolated_catalogs
):
    """The averaged lane is the frame here, so its own declaration places the bins."""
    ends = [
        np.datetime64("2012-01-01T12:00:00") + np.timedelta64(i, "D")
        for i in range(1, 4)
    ]
    path = _write(tmp_path / "noon.nc", ends)
    _catalog(isolated_catalogs, noon=(path, {}))
    test = _lane(_read("noon"))
    hours = pd.date_range("2012-01-01T13:00", "2012-01-04T12:00", freq="h")
    # 1 inside the first window (Jan 1 12:00 to Jan 2 12:00), 2 in the second, ...
    which = (hours - pd.Timestamp("2012-01-01T12:00")).total_seconds() // DAY + 1
    reference = xr.DataArray(
        which.to_numpy(), dims="time", coords={"time": hours}, name="ref"
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        _, binned, report = A.match_axis(test, reference, over="time", min_overlap=1)
    assert report["match_target"] == "test" and report["bin_anchor"] == "center"
    assert binned.values.tolist() == [1.0, 2.0, 3.0]


def test_a_resampled_lane_no_longer_claims_a_centered_stamp(
    tmp_path, isolated_catalogs
):
    """Resample labels each bin at its start: the reader's "center" no longer holds."""
    path = _write(tmp_path / "bgc.nc", _days("2012-01-01", 60))
    _catalog(isolated_catalogs, bgc=(path, {}))
    lane = _lane(_read("bgc"))
    monthly = operators.aggregate(lane, {"time": {"resample": "1MS", "reduce": "mean"}})
    assert A.STAMP_ATTR not in monthly["time"].attrs
    assert A.bin_anchor_of(monthly, "time") == "start"


def test_a_stamp_attribute_outside_the_anchors_is_refused():
    da = xr.DataArray(
        [1.0, 2.0],
        dims="time",
        coords={
            "time": (
                "time",
                pd.to_datetime(["2012-01-01", "2012-01-02"]),
                {A.STAMP_ATTR: "middle"},
            )
        },
    )
    with pytest.raises(ValueError, match="not one of"):
        A.bin_anchor_of(da, "time")


# ======================================================================================
# Output without windows: the catalog entry declares the stamp
# ======================================================================================


def test_a_declared_stamp_moves_each_record_to_its_middle(tmp_path, isolated_catalogs):
    ends = _days("2012-01-01", 3)
    end_file = _write(tmp_path / "end.nc", ends, windows="absent")
    start_file = _write(
        tmp_path / "start.nc",
        [e - np.timedelta64(1, "D") for e in ends],
        windows="absent",
    )
    _catalog(
        isolated_catalogs,
        end=(end_file, {"time_stamp": "end"}),
        start=(start_file, {"time_stamp": "start"}),
        center=(end_file, {"time_stamp": "center"}),
    )
    noon = [np.datetime64(f"2012-01-0{i + 1}T12:00:00") for i in range(3)]
    for name in ("end", "start"):
        ds = _read(name)
        assert _times(ds) == noon, name
        assert ds["time"].attrs[A.STAMP_ATTR] == "center"
    center = _read("center")
    assert _times(center) == [np.datetime64(e) for e in ends]  # kept, and declared
    assert center["time"].attrs[A.STAMP_ATTR] == "center"


def test_a_history_file_ignores_a_declared_stamp(tmp_path, isolated_catalogs):
    """One time_stamp can go to every stream of a run: snapshots have no window."""
    path = _write(
        tmp_path / "his.nc", _days("2012-01-01", 2), kind="his", windows="absent"
    )
    _catalog(isolated_catalogs, his=(path, {"time_stamp": "end"}))
    ds = _read("his")
    assert _times(ds) == [
        np.datetime64("2012-01-02T00:00:00"),
        np.datetime64("2012-01-03T00:00:00"),
    ]
    assert A.STAMP_ATTR not in ds["time"].attrs
    assert ds[ALK].attrs["cell_methods"] == "time: point"


def test_undeclared_averages_without_windows_warn_and_keep_their_stamps(
    tmp_path, isolated_catalogs
):
    path = _write(tmp_path / "old.nc", _days("2012-01-01", 2), windows="absent")
    _catalog(isolated_catalogs, old=(path, {}))
    with pytest.warns(UserWarning, match="declares no time_stamp"):
        ds = sources.read("avg:old")
    assert _times(ds) == [
        np.datetime64("2012-01-02T00:00:00"),
        np.datetime64("2012-01-03T00:00:00"),
    ]
    assert A.STAMP_ATTR not in ds["time"].attrs


def test_a_declared_start_or_end_needs_two_records_and_a_known_value():
    one = xr.Dataset(
        {"ocean_time": ("time", [DAY], {"long_name": "Time since 2000/01/01"})}
    )
    with pytest.raises(ValueError, match="1 distinct record time"):
        roms._decode_time(one, {"time_stamp": "end"})
    with pytest.raises(ValueError, match="is not one of"):
        roms._decode_time(one, {"time_stamp": "middle"})
    # a declared middle needs no spacing
    out = roms._decode_time(one, {"time_stamp": "center"})
    assert _times(out) == [np.datetime64("2000-01-02T00:00:00")]
