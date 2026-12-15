"""netCDF-3 files read through a kerchunk reference as netCDF-4 files do.

ParallelIO writes ROMS output as CDF-5, and many grids are classic netCDF-3. Neither
declares a ``_FillValue`` on most variables; virtualizarr's ``NetCDF3Parser`` then gave
the reference a fill of 0, which xarray masks, so every exact 0 read back as NaN. The
files are written here, in ``tmp_path``.
"""

from __future__ import annotations

import netCDF4
import numpy as np
import pytest
import xarray as xr

import ocean_metrics as om
from ocean_metrics import build

NETCDF3 = ["NETCDF3_CLASSIC", "NETCDF3_64BIT_OFFSET", "NETCDF3_64BIT_DATA"]

#: What netCDF itself fills an undeclared double with: missing, in either format.
DEFAULT_F8 = netCDF4.default_fillvals["f8"]

#: name -> (type, dims, values, declared _FillValue or None). The zeros are data.
VARIABLES = {
    "pH": (
        "f8",
        ("time", "x"),
        [[0, 8.1, 0, -1, DEFAULT_F8], [0, 0, 7.9, 1e37, 2]],
        None,
    ),
    "flux": ("f4", ("time", "x"), [[0, 1.5, 0, -2, 3], [4, 0, 0, 5, 6]], None),
    "flag": ("i4", ("time", "x"), [[0, 1, 0, 2, 3], [0, 0, 4, 5, 6]], None),
    "count": ("i2", ("x",), [0, 1, 0, 2, 3], None),
    "declared": ("f8", ("time", "x"), [[0, -999, 0, 1, 2], [3, 0, 4, 5, 6]], -999.0),
    # coordinates: the dimension's own, and one named by pH's ``coordinates``
    "x": ("f8", ("x",), [0, 1, 2, 3, 4], None),
    "lon": ("f8", ("x",), [0, -1, 0, 1, 2], None),
}


def _write(path, fmt):
    with netCDF4.Dataset(path, "w", format=fmt) as nc:
        nc.createDimension("time", None)
        nc.createDimension("x", 5)
        t = nc.createVariable("ocean_time", "f8", ("time",))
        t.units = "second"
        t[:] = [0.0, 86400.0]
        for name, (kind, dims, values, fill) in VARIABLES.items():
            var = nc.createVariable(name, kind, dims, fill_value=fill)
            var[:] = np.array(values)
        nc.variables["pH"].coordinates = "lon"
    return path


def _through_reference(tmp_path, fmt, suffix):
    nc = _write(tmp_path / f"{fmt}.nc", fmt)
    return build.open_reference(
        build.make_kerchunk([nc], tmp_path / f"{fmt}{suffix}"), decode_times=False
    ).load()


@pytest.mark.parametrize("suffix", [".parquet", ".json"])
@pytest.mark.parametrize("fmt", NETCDF3)
def test_a_netcdf3_file_reads_through_its_reference_as_netcdf4_does(
    tmp_path, fmt, suffix
):
    ours = _through_reference(tmp_path, fmt, suffix)
    netcdf4 = _through_reference(tmp_path, "NETCDF4", suffix)
    for name in VARIABLES:
        # equal values, NaN where NaN, and the same dtype
        np.testing.assert_array_equal(ours[name].values, netcdf4[name].values, name)
        assert ours[name].dtype == netcdf4[name].dtype, name
    assert np.count_nonzero(ours["pH"].values == 0) == 4
    assert np.count_nonzero(ours["flux"].values == 0) == 4
    assert np.count_nonzero(ours["flag"].values == 0) == 4
    assert np.count_nonzero(ours["count"].values == 0) == 2
    assert {"x", "lon"} <= set(ours.coords)
    assert ours["x"].values.tolist() == [0, 1, 2, 3, 4]
    assert ours["lon"].values.tolist() == [0, -1, 0, 1, 2]
    # missing: only netCDF's own default fill, and the fill a file declares
    assert np.isnan(ours["pH"].values).tolist() == [
        [False, False, False, False, True],
        [False] * 5,
    ]
    assert np.isnan(ours["declared"].values).sum() == 1
    assert np.count_nonzero(ours["declared"].values == 0) == 3


def test_a_classic_grid_merged_into_netcdf4_output_keeps_its_zeros(tmp_path):
    """ROMS output beside a classic netCDF-3 grid: ``mask_rho`` is 0 on land."""
    out = tmp_path / "his.nc"
    xr.Dataset(
        {"temp": (("time", "eta_rho", "xi_rho"), np.ones((2, 2, 3)))},
        coords={"ocean_time": ("time", [0.0, 3600.0])},
    ).to_netcdf(out, format="NETCDF4")
    grid = tmp_path / "grid.nc"
    with netCDF4.Dataset(grid, "w", format="NETCDF3_CLASSIC") as nc:
        nc.createDimension("eta_rho", 2)
        nc.createDimension("xi_rho", 3)
        for name, values in {
            "mask_rho": [[0, 1, 1], [0, 0, 1]],
            "angle": [[0, 0, 0.1], [0, 0.2, 0]],
        }.items():
            nc.createVariable(name, "f8", ("eta_rho", "xi_rho"))[:] = values
    ds = build.open_reference(
        build.make_kerchunk([out], tmp_path / "his.parquet", grid=grid),
        decode_times=False,
    ).load()
    assert ds["mask_rho"].values.tolist() == [[0, 1, 1], [0, 0, 1]]
    assert ds["angle"].values.tolist() == [[0, 0, 0.1], [0, 0.2, 0]]


def _ucla_cdf5(path):
    """A small UCLA-layout ROMS file carrying its grid, written as CDF-5 with no fills.

    Some ocean cells hold exactly 0 °C, as MARBL's pH holds 0 where MARBL skips a cell;
    the corner cell is land.
    """
    ny, nx, ns, nt = 3, 4, 2, 2
    rho2 = ("eta_rho", "xi_rho")
    mask = np.ones((ny, nx))
    mask[0, 0] = 0.0
    temp = np.full((nt, ns, ny, nx), 10.0)
    temp[:, :, 1, 1] = 0.0
    temp[1, 0, 2, 3] = 0.0
    lon, lat = np.meshgrid(np.linspace(-150, -148, nx), np.linspace(58, 60, ny))
    s_w = np.linspace(-1.0, 0.0, ns + 1)
    ds = xr.Dataset(
        {
            "Cs_r": ("s_rho", np.linspace(-0.9, -0.1, ns)),
            "Cs_w": ("s_w", np.linspace(-1.0, 0.0, ns + 1)),
            "sigma_r": ("s_rho", 0.5 * (s_w[:-1] + s_w[1:])),
            "sigma_w": ("s_w", s_w),
            "h": (rho2, np.linspace(20.0, 200.0, ny * nx).reshape(ny, nx)),
            "mask_rho": (rho2, mask),
            "angle": (rho2, np.zeros((ny, nx))),
            "pm": (rho2, np.full((ny, nx), 1e-3)),
            "pn": (rho2, np.full((ny, nx), 1e-3)),
            "lon_rho": (rho2, lon),
            "lat_rho": (rho2, lat),
            "ocean_time": (
                "time",
                np.arange(nt) * 3600.0,
                {"long_name": "time since 2012-01-01 00:00:00"},
            ),
            "zeta": (("time", *rho2), np.zeros((nt, ny, nx))),
            "temp": (("time", "s_rho", *rho2), temp),
        }
    )
    ds.attrs.update(hc=20.0, Vtransform=2, theta_s=5.0, theta_b=1.0)
    # as ROMS writes it: no _FillValue (xarray would otherwise declare NaN)
    encoding = {name: {"_FillValue": None} for name in ds.variables}
    # engine named: xarray before 2026.12 refuses to choose one for CDF-5
    ds.to_netcdf(path, format="NETCDF3_64BIT_DATA", engine="netcdf4", encoding=encoding)
    return path, temp, mask


def test_cdf5_roms_output_keeps_its_zeros_through_a_catalog(
    tmp_path, isolated_catalogs
):
    """``make_kerchunk`` -> catalog -> ``om.read``: the path run health reads by."""
    path, temp, mask = _ucla_cdf5(tmp_path / "run_avg.nc")
    refs = build.make_kerchunk([path], out=tmp_path / "run.parquet")
    build.build_catalog({"run": str(refs)}, isolated_catalogs / "cdf5.yaml", title="t")

    ds = om.read("cdf5:run")

    dims = ("time", "s_rho", "eta_rho", "xi_rho")
    got = ds["sea_water_potential_temperature"].transpose(*dims).values
    ocean = np.broadcast_to(mask == 1, temp.shape)
    np.testing.assert_array_equal(got[ocean], temp[ocean])
    assert np.isnan(got[~ocean]).all()  # land, masked by mask_rho, which read as 0
    zeta = ds["sea_surface_height_above_geoid"].values
    assert (zeta[:, mask == 1] == 0).all()
    assert (ds["angle"].values == 0).all()
