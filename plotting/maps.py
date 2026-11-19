from __future__ import annotations

from dataclasses import dataclass

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cartopy.io.shapereader as shpreader
import numpy as np
import shapely
from shapely.geometry import Point
from shapely.ops import unary_union


@dataclass(frozen=True)
class MapRegion:
    name: str
    lon_min: float
    lon_max: float
    lat_min: float
    lat_max: float
    projection: str = "lambert"
    central_longitude: float | None = None
    central_latitude: float | None = None

    @property
    def extent(self) -> tuple[float, float, float, float]:
        # Cartopy and matplotlib need a monotonically increasing x axis.  A
        # west/east pair such as 170, -170 denotes a region crossing the date
        # line, so represent its eastern edge in the adjacent longitude world.
        lon_max = self.lon_max
        if lon_max < self.lon_min:
            lon_max += 360.0
        return self.lon_min, lon_max, self.lat_min, self.lat_max

    def contains_longitudes(self, longitudes) -> np.ndarray:
        """Return whether longitudes lie in this region, including wrapped ones."""
        longitudes = np.asarray(longitudes, dtype=np.float64)
        lon_min, lon_max, _, _ = self.extent
        unwrapped = np.mod(longitudes - lon_min, 360.0) + lon_min
        return (unwrapped >= lon_min) & (unwrapped <= lon_max)

    def cartopy_projection(self) -> ccrs.Projection:
        lon = self.central_longitude
        if lon is None:
            lon_min, lon_max, _, _ = self.extent
            lon = (lon_min + lon_max) / 2.0
        lat = self.central_latitude
        if lat is None:
            lat = (self.lat_min + self.lat_max) / 2.0
        if self.projection == "plate_carree":
            return ccrs.PlateCarree(central_longitude=lon)
        if self.projection == "mercator":
            return ccrs.Mercator(central_longitude=lon)
        if self.projection == "albers":
            return ccrs.AlbersEqualArea(central_longitude=lon, central_latitude=lat)
        if self.projection == "lambert":
            return ccrs.LambertConformal(central_longitude=lon, central_latitude=lat)
        raise ValueError(f"unknown projection {self.projection!r}")


def regular_grid(region: MapRegion, resolution_deg: float) -> tuple[np.ndarray, np.ndarray]:
    if resolution_deg <= 0.0:
        raise ValueError("resolution_deg must be positive")
    lon_min, lon_max, _, _ = region.extent
    lons = np.arange(lon_min, lon_max + resolution_deg * 0.5, resolution_deg)
    lats = np.arange(region.lat_min, region.lat_max + resolution_deg * 0.5, resolution_deg)
    return np.meshgrid(lons, lats)


def natural_earth_geometry(
    *,
    name: str,
    admin_level: int = 0,
    resolution: str = "110m",
    exclude_names: tuple[str, ...] = (),
):
    if admin_level == 0:
        dataset = "admin_0_countries"
        candidate_columns = ("ADMIN", "NAME", "admin", "name")
    elif admin_level == 1:
        dataset = "admin_1_states_provinces_lakes"
        candidate_columns = ("admin", "geonunit", "name")
    else:
        raise ValueError("admin_level must be 0 or 1")

    path = shpreader.natural_earth(resolution=resolution, category="cultural", name=dataset)
    geometries = []
    for record in shpreader.Reader(path).records():
        attrs = record.attributes
        if not any(str(attrs.get(column, "")) == name for column in candidate_columns):
            continue
        feature_name = str(attrs.get("name", attrs.get("NAME", "")))
        if feature_name not in exclude_names:
            geometries.append(record.geometry)
    if not geometries:
        raise ValueError(f"Natural Earth contains no {dataset} geometry matching {name!r}")
    return unary_union(geometries)


def geometry_mask(lon_grid: np.ndarray, lat_grid: np.ndarray, geometry) -> np.ndarray:
    if lon_grid.shape != lat_grid.shape:
        raise ValueError("longitude and latitude grids must have the same shape")
    # Natural Earth geometries use [-180, 180], while a continuous plotting
    # grid crossing the date line uses values above 180 on its eastern side.
    geometry_lons = np.mod(lon_grid + 180.0, 360.0) - 180.0
    if hasattr(shapely, "contains_xy"):
        return np.asarray(shapely.contains_xy(geometry, geometry_lons, lat_grid), dtype=bool)
    flat = [
        geometry.contains(Point(lon, lat))
        for lon, lat in zip(geometry_lons.ravel(), lat_grid.ravel())
    ]
    return np.asarray(flat, dtype=bool).reshape(lon_grid.shape)


def decorate_map(ax, region: MapRegion, *, geometry=None, states: bool = True) -> None:
    ax.set_extent(region.extent, crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.LAND, facecolor="#f5f3ed", zorder=0)
    ax.add_feature(cfeature.OCEAN, facecolor="#e8f1f7", zorder=0)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.6, edgecolor="#303030")
    ax.add_feature(cfeature.BORDERS, linewidth=0.5, linestyle=":", edgecolor="#505050")
    if states:
        ax.add_feature(cfeature.STATES, linewidth=0.35, edgecolor="#666666")
    if geometry is not None:
        ax.add_geometries(
            [geometry],
            ccrs.PlateCarree(),
            facecolor="none",
            edgecolor="#151515",
            linewidth=0.8,
            zorder=4,
        )
    ax.spines["geo"].set_visible(False)
