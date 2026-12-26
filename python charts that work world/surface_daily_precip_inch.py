#!/usr/bin/env python3
"""
SFC_Daily_Precip_Inch_SLP.py

Daily (00–00 UTC) accumulated precipitation (inches) and SLP (hPa)
with H/L markers on a Cartopy map.

Key behaviors:
    * Daily accumulation between consecutive 00Z valid times:
        daily_rain_00z = (RAINC + RAINNC + RAINSH)_current
                        - (RAINC + RAINNC + RAINSH)_previous
      converted from mm to inches using 0.0393701.

    * Uses SLP smoothed with Gaussian sigma=5.0.
    * Uses the same SLP contour spacing (2 hPa, 870–1090 hPa).
    * Uses the same precip color levels and colormap.

v3 structure:
    * Supports multiple wrfout_<domain>* files and multi-time files.
    * Discover all (file, time_index) combinations.
    * Select only 00Z times for daily frames and pair consecutive 00Z times.
    * One PNG per frame (one current 00Z, using previous 00Z for accumulation).
    * No xarray; uses netCDF4 + wrf-python for field access.
    * Geometry (lat/lon, grid spacing, extent, cities) recomputed per frame.
"""

###############################################################################
# Imports (clean, ordered)
###############################################################################
import glob
import os
import re
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta

import cartopy.crs as crs
import cartopy.feature as cfeature
import geopandas as gpd
import matplotlib.pyplot as plt
import metpy.calc as mpcalc
import numpy as np
import wrf
from cartopy.mpl.ticker import LatitudeFormatter, LongitudeFormatter
LATITUDE_FORMATTER = LatitudeFormatter()
LONGITUDE_FORMATTER = LongitudeFormatter()
from metpy.units import units
from netCDF4 import Dataset
from PIL import Image
from scipy.ndimage import gaussian_filter
from wrf import ALL_TIMES, to_np

###############################################################################
# Warning suppression
###############################################################################
warnings.filterwarnings("ignore")

###############################################################################
# STANDALONE WRF PRECIPITATION / MOVING-NEST CALCULATIONS
# This block is intentionally embedded in every precipitation chart. No custom
# imports or helper files are needed. SciPy is already used for smoothing.
###############################################################################

def _precip_datetime(value):
    """Normalize WRF valid time; UTC-naive, suitable for matching model UTC."""
    from datetime import timezone
    if hasattr(value, 'to_pydatetime'):
        value = value.to_pydatetime()
    if isinstance(value, np.datetime64):
        value = datetime.fromisoformat(np.datetime_as_string(value, unit='us'))
    if not isinstance(value, datetime):
        raise TypeError(f'Invalid model timestamp: {value!r}')
    if value.tzinfo is not None:
        value = value.astimezone(timezone.utc).replace(tzinfo=None)
    return value


def precip_time_pairs(dated_frames, hours):
    """Return every frame with its exact UTC predecessor, if one exists.

    No 1/3/24-hour accumulation is invented from a nearby frame. When an
    interval is unavailable the chart instead plots an explicitly labeled
    WRF cumulative-counter snapshot. WRF restarts with duplicate times are
    reported and the last chronologically discovered frame is retained.
    """
    from datetime import timedelta
    records = {}
    for path, index, valid in dated_frames:
        dt = _precip_datetime(valid)
        if dt in records:
            print(f'WARNING: duplicate UTC time {dt}: using {path}, frame {index}')
        records[dt] = (path, index)
    results = []
    for dt in sorted(records):
        path, index = records[dt]
        earlier = records.get(dt - timedelta(hours=hours), (None, None))
        results.append((path, index, earlier[0], earlier[1]))
    return results


def _precip_2d(nc, name, time_index, optional=False):
    if name not in nc.variables:
        if optional:
            return None
        raise KeyError(f'WRF field {name} is required for precipitation')
    v = nc.variables[name]
    raw = v[time_index, ...] if getattr(v, 'dimensions', ()) and v.dimensions[0] == 'Time' else v[...]
    data = np.ma.filled(np.ma.asarray(raw, dtype=float), np.nan)
    data = np.asarray(data, dtype=float).squeeze()
    if data.ndim != 2:
        raise ValueError(f'{name} should be 2D at one time; got {data.shape}')
    return data


def _precip_total(nc, time_index):
    """WRF cumulative precipitation (mm): RAINC + RAINNC + optional RAINSH."""
    components = []
    for name in ('RAINC', 'RAINNC', 'RAINSH'):
        data = _precip_2d(nc, name, time_index, optional=True)
        if data is not None:
            components.append(data)
    if not components or not any(n in nc.variables for n in ('RAINC', 'RAINNC')):
        raise KeyError('Neither RAINC nor RAINNC exists in WRF output')
    result = np.zeros_like(components[0], dtype=float)
    for component in components:
        if component.shape != result.shape:
            raise ValueError('WRF cumulative rain component shapes disagree')
        result += component
    return result


def _precip_coordinates(nc, time_index):
    latname = 'XLAT' if 'XLAT' in nc.variables else 'XLAT_M'
    lonname = 'XLONG' if 'XLONG' in nc.variables else 'XLONG_M'
    return (_precip_2d(nc, latname, time_index),
            _precip_2d(nc, lonname, time_index))


def _precip_remap_previous(previous_rain, previous_lat, previous_lon,
                           current_lat, current_lon):
    """Interpolate old cumulative precipitation onto CURRENT geographic grid.

    Linear triangles do not extrapolate outside the previous nest. Missing
    geographic overlap remains NaN. Longitude wrapping supports the dateline.
    This is a spatial estimate, NOT conservation of a moving-domain budget.
    """
    if (previous_rain.shape == current_lat.shape == previous_lat.shape and
        np.allclose(previous_lat, current_lat, atol=1.e-5, rtol=0) and
        np.allclose((previous_lon - current_lon + 180) % 360 - 180, 0,
                    atol=1.e-5, rtol=0)):
        return previous_rain, False

    from scipy.interpolate import LinearNDInterpolator
    from scipy.spatial import QhullError
    center_lat = float(np.nanmedian(current_lat))
    angles = np.deg2rad(current_lon[np.isfinite(current_lon)])
    ref_lon = float(np.rad2deg(np.arctan2(np.mean(np.sin(angles)),
                                          np.mean(np.cos(angles)))))
    xscale = max(float(np.cos(np.deg2rad(center_lat))), 0.05)

    def position(lat, lon):
        x = ((lon - ref_lon + 180.0) % 360.0 - 180.0) * xscale
        return np.column_stack((x.ravel(), np.asarray(lat).ravel()))

    source = position(previous_lat, previous_lon)
    target = position(current_lat, current_lon)
    values = previous_rain.ravel()
    good = np.isfinite(values) & np.all(np.isfinite(source), axis=1)
    if np.count_nonzero(good) < 3:
        raise ValueError('Too few previous-grid precipitation locations for interpolation')

    # Limit the triangulation to the previous grid cells around the new grid
    # to reduce work on large, shifted high-resolution WRF nests.
    valid_target = np.all(np.isfinite(target), axis=1)
    if not np.any(valid_target):
        raise ValueError('Current WRF coordinates contain no finite locations')
    low = target[valid_target].min(axis=0)
    high = target[valid_target].max(axis=0)
    span = np.maximum(high - low, 1.e-4)
    margin = np.maximum(0.08 * span, 0.002)
    near = good & np.all((source >= low - margin) &
                         (source <= high + margin), axis=1)
    if np.count_nonzero(near) >= 4:
        good = near

    try:
        interp = LinearNDInterpolator(source[good], values[good], fill_value=np.nan)
        aligned = np.asarray(interp(target), dtype=float).reshape(current_lat.shape)
    except (QhullError, ValueError) as exc:
        raise ValueError(f'Moving-grid interpolation failed: {exc}') from exc
    return aligned, True


def calculate_precip_chart(nc_current, time_index, prior_path, prior_index,
                           period_label, conversion=1.0):
    """Return (plot field, diagnostic, overlap percent); all outputs 2D.

    On a missing baseline or incompatible moving grid, plot the CURRENT
    WRF cumulative field, prominently identified as not the requested period.
    On partial spatial overlap, plot only valid geographic locations, not a
    false accumulation on newly entered areas of the moving nest.
    """
    current = _precip_total(nc_current, time_index)
    snapshot_note = ('WRF cumulative rainfall counter — NOT ' + period_label +
                     ' accumulation; baseline unavailable')
    if prior_path is None or prior_index is None:
        print('NOTICE:', snapshot_note)
        return current * conversion, snapshot_note, 100.0

    try:
        with Dataset(prior_path) as nc_previous:
            older = _precip_total(nc_previous, prior_index)
            clat, clon = _precip_coordinates(nc_current, time_index)
            plat, plon = _precip_coordinates(nc_previous, prior_index)
            if clat.shape != current.shape or plat.shape != older.shape:
                raise ValueError('WRF rain and geographic-coordinate shapes differ')
            old_on_new, moved = _precip_remap_previous(
                older, plat, plon, clat, clon)

        difference = current - old_on_new
        # A positive 0.02-mm tolerance permits tiny interpolation noise;
        # strongly negative values imply a reset or noncomparable history.
        invalid = np.isfinite(difference) & (difference < -0.02)
        difference[invalid] = np.nan
        tiny_negative = np.isfinite(difference) & (difference < 0)
        difference[tiny_negative] = 0.0
        available = np.isfinite(difference)
        fraction = 100.0 * np.count_nonzero(available) / available.size
        if fraction < 1.0:
            raise ValueError('No reliable overlap or precipitation accumulator reset')
        message = period_label + ' precipitation accumulation'
        if moved:
            message += f' | moving nest: {fraction:.1f}% valid geographic overlap'
        if np.any(invalid):
            message += f' | {np.count_nonzero(invalid)} reset/inconsistent cells masked'
        if fraction < 99.95:
            print('NOTICE:', message, '(NaN outside valid overlap)')
        return difference * conversion, message, fraction
    except (ValueError, KeyError, IndexError) as exc:
        note = ('WRF cumulative rainfall counter — NOT ' + period_label +
                f' accumulation; previous-grid comparison unavailable: {exc}')
        print('WARNING:', note)
        return current * conversion, note, 100.0


def mark_precip_diagnostics(ax, lons, lats, plotted, note):
    """Visible note and diagonal hatching for missing moving-nest coverage."""
    missing = ~np.isfinite(np.asarray(plotted, dtype=float))
    if np.any(missing) and not np.all(missing):
        ax.contourf(lons, lats, missing.astype(float), levels=(0.5, 1.5),
                    colors='none', hatches=['////'], transform=crs.PlateCarree(),
                    zorder=8)
    ax.text(0.015, 0.025, note[:180], transform=ax.transAxes,
            ha='left', va='bottom', fontsize=8, zorder=30,
            bbox=dict(facecolor='white', alpha=0.88, edgecolor='gray',
                      boxstyle='round,pad=0.25'))



###############################################################################
# Canonical helper function block (v9 – contiguous, order-locked)
###############################################################################


def add_feature(
    ax, category, scale, facecolor, edgecolor, linewidth, name, zorder=None, alpha=None
):
    feature = cfeature.NaturalEarthFeature(
        category=category,
        scale=scale,
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
        name=name,
        zorder=zorder,
        alpha=alpha,
    )
    ax.add_feature(feature)


def parse_valid_time_from_wrf_name(path: str) -> datetime:
    base = os.path.basename(path)

    match = re.search(
        r"wrfout_.*?_(\d{4}-\d{2}-\d{2})_(\d{2}[:_]\d{2}[:_]\d{2})",
        base,
    )
    if match:
        date_str = match.group(1)
        time_str = match.group(2).replace("_", ":")
        try:
            return datetime.strptime(f"{date_str}_{time_str}", "%Y-%m-%d_%H:%M:%S")
        except Exception:
            pass

    try:
        year = base[11:15]
        month = base[16:18]
        day = base[19:21]
        hour = base[22:24]
        minute = base[25:27]
        second = base[28:30]
        return datetime(
            int(year), int(month), int(day), int(hour), int(minute), int(second)
        )
    except Exception:
        return datetime.utcfromtimestamp(os.path.getmtime(path))


def get_valid_time(ncfile: Dataset, ncfile_path: str, time_index: int) -> datetime:
    try:
        valid = wrf.extract_times(ncfile, timeidx=time_index)

        if isinstance(valid, np.ndarray):
            valid = valid.item()

        if isinstance(valid, np.datetime64):
            valid = valid.astype("datetime64[ms]").tolist()

        if isinstance(valid, datetime):
            return valid
    except Exception:
        pass

    # A multi-time wrfout must use its Times[time_index] record. A filename
    # is only the FIRST valid time in many WRF history layouts.
    try:
        if "Times" in ncfile.variables:
            raw = ncfile.variables["Times"][time_index]
            stamp = b"".join(
                x if isinstance(x, bytes) else str(x).encode("ascii")
                for x in raw
            ).decode("ascii").strip("\x00 ")
            return datetime.strptime(stamp.replace("T", "_"), "%Y-%m-%d_%H:%M:%S")
    except (TypeError, ValueError, IndexError, KeyError, AttributeError):
        pass
    # Explicitly warn when only the file-name time can be recovered.
    print(f"WARNING: using filename timestamp for {ncfile_path}, frame {time_index}")
    return parse_valid_time_from_wrf_name(ncfile_path)


def compute_grid_and_spacing(lats, lons):
    lats_np = to_np(lats)
    lons_np = to_np(lons)

    dx, dy = mpcalc.lat_lon_grid_deltas(lons_np, lats_np)

    dx_km = dx.to(units.kilometer)
    dy_km = dy.to(units.kilometer)

    dx_km_rounded = np.round(dx_km.magnitude, 2)
    dy_km_rounded = np.round(dy_km.magnitude, 2)

    avg_dx_km = round(np.mean(dx_km_rounded), 2)
    avg_dy_km = round(np.mean(dy_km_rounded), 2)

    if avg_dx_km >= 9 or avg_dy_km >= 9:
        extent_adjustment = 0.50
        label_adjustment = 0.35
    elif 3 < avg_dx_km < 9 or 3 < avg_dy_km < 9:
        extent_adjustment = 0.25
        label_adjustment = 0.20
    else:
        extent_adjustment = 0.15
        label_adjustment = 0.15

    return lats_np, lons_np, avg_dx_km, avg_dy_km, extent_adjustment, label_adjustment


def add_latlon_gridlines(ax):
    gl = ax.gridlines(
        crs=crs.PlateCarree(),
        draw_labels=True,
        linestyle="--",
        color="black",
        alpha=0.5,
    )

    gl.xlabels_top = False
    gl.xlabels_bottom = True
    gl.ylabels_right = False
    gl.ylabels_left = True

    gl.xformatter = LONGITUDE_FORMATTER
    gl.yformatter = LATITUDE_FORMATTER

    gl.x_inline = False
    gl.top_labels = False
    gl.right_labels = False

    return gl


def plot_cities(ax, lons_np, lats_np, avg_dx_km, avg_dy_km):
    plot_extent = [
        lons_np.min(),
        lons_np.max(),
        lats_np.min(),
        lats_np.max(),
    ]

    cities_within_extent = cities.cx[
        plot_extent[0] : plot_extent[1],
        plot_extent[2] : plot_extent[3],
    ]

    sorted_cities = cities_within_extent.sort_values(
        by="POP_MAX", ascending=False
    ).head(150)

    if sorted_cities.empty:
        return

    if avg_dx_km >= 9 or avg_dy_km >= 9:
        min_distance = 1.0
    elif 3 < avg_dx_km < 9 or 3 < avg_dy_km < 9:
        min_distance = 0.75
    else:
        min_distance = 0.40

    gdf_sorted = gpd.GeoDataFrame(
        sorted_cities,
        geometry=gpd.points_from_xy(
            sorted_cities.LONGITUDE,
            sorted_cities.LATITUDE,
        ),
    )

    selected_rows = []
    selected_geoms = []

    for row in gdf_sorted.itertuples():
        geom = row.geometry
        if not selected_geoms:
            selected_geoms.append(geom)
            selected_rows.append(row)
        else:
            distances = [g.distance(geom) for g in selected_geoms]
            if min(distances) >= min_distance:
                selected_geoms.append(geom)
                selected_rows.append(row)

    if not selected_rows:
        return

    filtered_cities = gpd.GeoDataFrame(selected_rows).set_geometry("geometry")

    for city_name, loc in zip(filtered_cities.NAME, filtered_cities.geometry):
        ax.plot(
            loc.x,
            loc.y,
            marker="o",
            markersize=6,
            color="r",
            transform=crs.PlateCarree(),
            clip_on=True,
        )
        ax.text(
            loc.x,
            loc.y,
            city_name,
            transform=crs.PlateCarree(),
            ha="center",
            va="bottom",
            fontsize=11,
            color="black",
            bbox=dict(
                boxstyle="round,pad=0.08",
                facecolor="white",
                alpha=0.4,
            ),
            clip_on=True,
        )


def handle_domain_continuity_and_polar_mask(lats_np, lons_np, *fields):
    """
    Detect and correct dateline continuity and polar masking for WRF domains.

    Ensures proper handling of longitude wrapping across the 180° meridian
    and masking for domains including polar caps.

    This function is field-agnostic: pass any number of fields (or none).
    All provided fields are reordered/masked consistently with lats/lons.
    """
    lats_min = np.nanmin(lats_np)
    lats_max = np.nanmax(lats_np)
    lons_min = np.nanmin(lons_np)
    lons_max = np.nanmax(lons_np)

    lon_span = lons_max - lons_min
    dateline_crossing = lon_span > 180.0
    polar_domain = (abs(lats_min) > 70.0) or (abs(lats_max) > 70.0)

    fields_out = list(fields)

    if dateline_crossing:
        lons_wrapped = np.where(lons_np < 0.0, lons_np + 360.0, lons_np)
        sort_idx = np.argsort(lons_wrapped[0, :])

        lons_np = lons_wrapped[..., sort_idx]
        lats_np = lats_np[..., sort_idx]
        fields_out = [(f[..., sort_idx] if f is not None else None) for f in fields_out]

    if polar_domain and dateline_crossing:
        polar_cap_lat = 88.0
        polar_mask = (lats_np >= polar_cap_lat) | (lats_np <= -polar_cap_lat)

        fields_out = [
            (np.ma.masked_where(polar_mask, f) if f is not None else None)
            for f in fields_out
        ]

    return (lats_np, lons_np, *fields_out)


###############################################################################
# Natural Earth features (script-defined; keep commented-out options intact)
###############################################################################
# List of Natural Earth features to add (keep commented-out options intact)
features = [
    ("physical", "10m", cfeature.COLORS["land"], "black", 0.50, "minor_islands"),
    ("physical", "10m", "none", "black", 0.50, "coastline"),
    ("physical", "10m", cfeature.COLORS["water"], None, None, "ocean_scale_rank", -1),
    ("physical", "10m", cfeature.COLORS["water"], "lightgrey", 0.75, "lakes", 0),
    ("cultural", "10m", "none", "grey", 1.00, "admin_1_states_provinces", 2),
    ("cultural", "10m", "none", "black", 1.50, "admin_0_countries", 2),
    ("cultural", "10m", "none", "black", 0.60, "admin_2_counties", 2, 0.6),
    # ("physical", "10m", "none", cfeature.COLORS["water"], None, "rivers_lake_centerlines"),
    # ("physical", "10m", "none", cfeature.COLORS["water"], None, "rivers_north_america", None), 0.75),
    # ("physical", "10m", "none", cfeature.COLORS["water"], None, "rivers_australia", None), 0.75),
    # ("physical", "10m", "none", cfeature.COLORS["water"], None, "rivers_europe", None), 0.75),
    # ("physical", "10m", cfeature.COLORS["water"], cfeature.COLORS["water"], None,
    #  "lakes_north_america", None), 0.75),
    # ("physical", "10m", cfeature.COLORS["water"], cfeature.COLORS["water"], None,
    #  "lakes_australia", None), 0.75),
    # ("physical", "10m", cfeature.COLORS["water"], cfeature.COLORS["water"], None,
    #  "lakes_europe", None), 0.75),
]

###############################################################################
# Cities (module scope)
###############################################################################
cities = gpd.read_file(
    "https://naciscdn.org/naturalearth/10m/cultural/ne_10m_populated_places.zip"
)


###############################################################################
# Frame processing: one daily accumulation (current 00Z relative to previous 00Z)
###############################################################################
def process_frame(args):
    """
    Process a single daily frame.

    args:
        ncfile_path      : path to current 00Z WRF file
        time_index       : time index for current 00Z in ncfile_path
        prev_ncfile_path : path to previous 00Z WRF file
        prev_time_index  : time index for previous 00Z in prev_ncfile_path
        domain           : WRF domain string (e.g., 'd01')
        path_figures     : base path for output

    Physics:
        * daily_rain_00z = (rainc + rainnc + rainsh)_current - (same)_previous
          converted from mm to inches with factor 0.0393701.
        * SLP smoothed with Gaussian sigma=5.0.
        * SLP contour levels: 870–1090 hPa, step 2 hPa.
        * Same precip levels and colormap as original script.
    """
    (
        ncfile_path,
        time_index,
        prev_ncfile_path,
        prev_time_index,
        domain,
        path_figures,
    ) = args

    # Open current and previous WRF files (worker-local; no shared handles)
    with Dataset(ncfile_path) as ncfile:

        # Valid times for title / bookkeeping
        valid_dt = get_valid_time(ncfile, ncfile_path, time_index)

        print(f"Plotting data: {valid_dt:%H:%M:%SZ %Y-%m-%d}")

        earliest_datetime = valid_dt - timedelta(hours=24)
        latest_datetime = valid_dt

        # -------------------------------------------------------------------------
        # Extract variables (current 00Z)
        # -------------------------------------------------------------------------
        slp = wrf.getvar(ncfile, "slp", timeidx=time_index)

        # Exact 24-hour UTC accumulation, source: RAINC+RAINNC(+RAINSH).
        daily_rain_np, _precip_note, _overlap_percent = calculate_precip_chart(
            ncfile, time_index, prev_ncfile_path, prev_time_index,
            'daily 00Z-00Z (24-hour)', conversion=0.03937007874015748)
        slp_np = to_np(slp)
        smooth_slp = gaussian_filter(slp_np, sigma=5.0)
        earliest_datetime = valid_dt - timedelta(hours=24)
        latest_datetime = valid_dt


        # -------------------------------------------------------------------------
        # Geometry: lat/lon, projection, grid spacing (moving-nest safe)
        # -------------------------------------------------------------------------
        lats, lons = wrf.latlon_coords(slp)
        cart_proj = wrf.get_cartopy(slp)

        (
            lats_np,
            lons_np,
            avg_dx_km,
            avg_dy_km,
            extent_adjustment,
            label_adjustment,
        ) = compute_grid_and_spacing(lats, lons)

        # -------------------------------------------------------------------------
        # Dateline continuity and polar masking (v9 canonical helper)
        # -------------------------------------------------------------------------
        (
            lats_np,
            lons_np,
            smooth_slp,
            daily_rain_np,
        ) = handle_domain_continuity_and_polar_mask(
            lats_np,
            lons_np,
            smooth_slp,
            daily_rain_np,
        )

        # -------------------------------------------------------------------------
        # Create figure and map
        # -------------------------------------------------------------------------
        dpi = plt.rcParams.get("figure.dpi", 400)
        fig = plt.figure(figsize=(3840 / dpi, 2160 / dpi), dpi=dpi)
        ax = fig.add_subplot(1, 1, 1, projection=cart_proj)

        # Set extent with resolution-based padding (do this before gridlines)
        ax.set_extent(
            [
                lons_np.min() - extent_adjustment,
                lons_np.max() + extent_adjustment,
                lats_np.min() - extent_adjustment,
                lats_np.max() + extent_adjustment,
            ],
            crs=crs.PlateCarree(),
        )

        # Land + features
        ax.add_feature(cfeature.LAND, facecolor=cfeature.COLORS["land"])
        for feature in features:
            add_feature(ax, *feature)

        # Cities & gridlines
        plot_cities(ax, lons_np, lats_np, avg_dx_km, avg_dy_km)
        add_latlon_gridlines(ax)

        ax.tick_params(labelsize=12, width=2)

        # -------------------------------------------------------------------------
        # SLP contours (hPa) with fixed range and interval
        # -------------------------------------------------------------------------
        contour_interval = 2
        SLP_start = 870
        SLP_end = 1090
        SLP_levels = np.arange(SLP_start, SLP_end, contour_interval)

        SLP_contours = ax.contour(
            lons_np,
            lats_np,
            smooth_slp,
            levels=SLP_levels,
            colors="k",
            linewidths=1.0,
            transform=crs.PlateCarree(),
        )
        ax.clabel(SLP_contours, inline=1, fontsize=10, fmt="%1.0f")

        # -------------------------------------------------------------------------
        # High / low markers
        # -------------------------------------------------------------------------
        slp_min_loc = np.unravel_index(np.argmin(smooth_slp), smooth_slp.shape)
        slp_max_loc = np.unravel_index(np.argmax(smooth_slp), smooth_slp.shape)

        min_pressure = smooth_slp[slp_min_loc]
        max_pressure = smooth_slp[slp_max_loc]

        min_lat, min_lon = lats_np[slp_min_loc], lons_np[slp_min_loc]
        max_lat, max_lon = lats_np[slp_max_loc], lons_np[slp_max_loc]

        ax.text(
            min_lon,
            min_lat,
            "L",
            color="red",
            fontsize=18,
            ha="center",
            va="center",
            transform=crs.PlateCarree(),
        )
        ax.text(
            max_lon,
            max_lat,
            "H",
            color="blue",
            fontsize=18,
            ha="center",
            va="center",
            transform=crs.PlateCarree(),
        )

        ax.text(
            min_lon,
            min_lat - label_adjustment,
            f"{min_pressure:.0f}",
            color="black",
            fontsize=12,
            ha="center",
            va="center",
            transform=crs.PlateCarree(),
        )
        ax.text(
            max_lon,
            max_lat - label_adjustment,
            f"{max_pressure:.0f}",
            color="black",
            fontsize=12,
            ha="center",
            va="center",
            transform=crs.PlateCarree(),
        )

        # -------------------------------------------------------------------------
        # Daily precip (inches) filled contours: levels & colormap preserved
        # -------------------------------------------------------------------------
        precip_levels = np.array(
            [
                0.05,
                0.10,
                0.25,
                0.50,
                0.75,
                1.00,
                1.50,
                2.00,
                3.00,
                4.00,
                6.00,
                8.00,
                12.00,
                15.00,
            ]
        )

        color_map_rgb = (
            np.array(
                [
                    [199, 233, 192],
                    [161, 217, 155],
                    [116, 196, 118],
                    [49, 163, 83],
                    [0, 109, 44],
                    [255, 250, 138],
                    [255, 204, 79],
                    [254, 141, 60],
                    [252, 78, 42],
                    [214, 26, 28],
                    [173, 0, 38],
                    [112, 0, 38],
                    [59, 0, 48],
                    [76, 0, 115],
                    [255, 219, 255],
                ],
                np.float32,
            )
            / 255.0
        )
        rain_map = plt.matplotlib.colors.ListedColormap(color_map_rgb[:-1])
        rain_map.set_over(color_map_rgb[-1])
        rain_norm = plt.matplotlib.colors.BoundaryNorm(
            precip_levels, rain_map.N, clip=False
        )

        precip_cf = ax.contourf(
            lons_np,
            lats_np,
            daily_rain_np,
            levels=precip_levels,
            cmap=rain_map,
            norm=rain_norm,
            extend="max",
            transform=crs.PlateCarree(),
        )

        cbar = fig.colorbar(
            precip_cf,
            ax=ax,
            orientation="vertical",
            shrink=0.8,
            pad=0.05,
            ticks=precip_levels,
        )
        cbar.set_label("Daily Total Precipitation (in)", fontsize=14)
        cbar.ax.set_yticklabels([f"{level:.2f}" for level in precip_levels])

        # -------------------------------------------------------------------------
        # Titles
        # -------------------------------------------------------------------------
        # Label snapshot products clearly and hatch regions where the prior
        # moving nest did not cover the current grid.
        mark_precip_diagnostics(ax, lons_np, lats_np, daily_rain_np, _precip_note)

        plt.title(
            "Weather Research and Forecasting Model\n"
            f"Average Grid Spacing:{avg_dx_km}x{avg_dy_km}km\n"
            "SLP (hPa)\n"
            "Daily Total Precipitation (Inch)",
            loc="left",
            fontsize=13,
        )
        plt.title(
            f"Valid: {earliest_datetime:%H:%M:%SZ %Y-%m-%d}\n"
            f"{latest_datetime:%H:%M:%SZ %Y-%m-%d}",
            loc="right",
            fontsize=13,
        )

        # -------------------------------------------------------------------------
        # Save PNG with timestamp from valid_dt for GIF sorting
        # -------------------------------------------------------------------------
        fname_time = latest_datetime.strftime("%Y%m%d%H%M%S")
        file_out = f"wrf_{domain}_SLP_Daily_Precip_0deg_{fname_time}.png"

        image_folder = os.path.join(path_figures, "Images")
        plt.savefig(os.path.join(image_folder, file_out), bbox_inches="tight", dpi=250)

        plt.close(fig)


###############################################################################
# Frame discovery: handle multi-file and multi-time setups (v9 canonical)
###############################################################################
def discover_frames(ncfile_paths):
    frames = []

    for path in ncfile_paths:
        with Dataset(path) as nc:
            if "Time" in nc.dimensions:
                n_times = len(nc.dimensions["Time"])
            elif "Times" in nc.variables:
                n_times = nc.variables["Times"].shape[0]
            else:
                n_times = 1

        for t in range(n_times):
            frames.append((path, t))

    return frames


###############################################################################
# Frame discovery: find all 00Z times and pair consecutive days
###############################################################################
def discover_00z_frames(ncfile_paths):
    """
    Discover all 00Z (file, time_index, valid_time) combinations and sort them.

    Supports:
        * Many wrfout_<domain>* files with one or more Time steps.
        * A single wrfout file with multiple Time steps.

    Returns
    -------
    frames_00z : list of tuples
        Each tuple is (ncfile_path, time_index, valid_dt), sorted by valid_dt.
    """
    frames_00z = []

    for path in ncfile_paths:
        with Dataset(path) as nc:
            # Determine number of times in this file
            if "Time" in nc.dimensions:
                n_times = len(nc.dimensions["Time"])
            elif "Times" in nc.variables:
                n_times = nc.variables["Times"].shape[0]
            else:
                n_times = 1

            for t in range(n_times):
                valid_dt = get_valid_time(nc, path, t)
                if valid_dt.hour == 0 and valid_dt.minute == 0 and valid_dt.second == 0:
                    frames_00z.append((path, t, valid_dt))

    # Sort chronologically by valid time
    frames_00z.sort(key=lambda x: x[2])

    return frames_00z


###############################################################################
# Main entry point
###############################################################################
if __name__ == "__main__":
    # -------------------------------------------------------------------------
    # CLI arguments
    # -------------------------------------------------------------------------
    if len(sys.argv) != 3:
        print(
            "\nEnter the two required arguments: path_wrf and domain\n"
            "For example: SFC_Daily_Precip_Inch_SLP_multicore_v3.py "
            "/home/WRF/test/em_real d01\n"
        )
        sys.exit(1)

    path_wrf = sys.argv[1]
    domain = sys.argv[2]

    # -------------------------------------------------------------------------
    # Output directories (Images + Animation)
    # -------------------------------------------------------------------------
    path_figures = "wrf_SFC_DailyPrecip_Inch_figures"
    image_folder = os.path.join(path_figures, "Images")
    animation_folder = os.path.join(path_figures, "Animation")

    for folder in (path_figures, image_folder, animation_folder):
        if not os.path.isdir(folder):
            os.mkdir(folder)

    # -------------------------------------------------------------------------
    # Find all WRF output files for this domain
    # -------------------------------------------------------------------------
    ncfile_paths = sorted(glob.glob(os.path.join(path_wrf, f"wrfout_{domain}*")))
    if not ncfile_paths:
        print(f"No wrfout files found in {path_wrf} matching wrfout_{domain}*")
        sys.exit(0)

    # -------------------------------------------------------------------------
    # Discover 00Z frames and pair consecutive days
    # -------------------------------------------------------------------------
    frames_00z = discover_00z_frames(ncfile_paths)
    if not frames_00z:
        print("No 00Z timesteps found in provided WRF files.")
        sys.exit(0)

    # Build argument list: each current 00Z paired with previous 00Z
    # Match elapsed UTC time, never frame count.
    args_list = [
        (p, k, pp, pk, domain, path_figures)
        for p, k, pp, pk in precip_time_pairs(frames_00z, hours=24)
    ]
    if not args_list:
        print("No complete 24-hour accumulation windows; no graphics produced.")
        sys.exit(0)

    max_workers = min(4, len(args_list)) if args_list else 1

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        for _ in executor.map(process_frame, args_list):
            pass

    print("SFC daily precip + SLP plot generation complete.")

    # -------------------------------------------------------------------------
    # Build animated GIF from sorted PNG files (timestamped filenames)
    # -------------------------------------------------------------------------
    png_files = [f for f in os.listdir(image_folder) if f.endswith(".png")]

    if not png_files:
        print("No PNG files found for GIF generation. Skipping GIF step.")
        sys.exit(0)

    # Filenames contain YYYYMMDDHHMMSS → simple sort is chronological
    png_files_sorted = sorted(png_files)

    print("Creating .gif file from sorted .png files")

    images = [
        Image.open(os.path.join(image_folder, filename))
        for filename in png_files_sorted
    ]
    if not images:
        print("No images loaded for GIF creation. Skipping GIF step.")
        sys.exit(0)

    gif_file_out = f"wrf_{domain}_Daily_Total_Precip_Inch_SLP_Isotherm.gif"
    gif_path = os.path.join(animation_folder, gif_file_out)

    images[0].save(
        gif_path,
        save_all=True,
        append_images=images[1:],
        duration=500,
        loop=0,
    )

    print(f"GIF generation complete: {gif_path}")
