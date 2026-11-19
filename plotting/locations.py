from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class Location:
    name: str
    latitude: float
    longitude: float
    radius_km: float = 100.0
    depth_m: float = 0.0


_CUSTOM_LOCATION = re.compile(
    r"^(?P<name>.*?)\s+"
    r"(?P<latitude>-?\d+(?:\.\d+)?)\s+"
    r"(?P<longitude>-?\d+(?:\.\d+)?)\s+"
    r"(?P<radius>\d+(?:\.\d+)?)\s*(?:km)?\s*$",
    re.IGNORECASE,
)


def _validate(location: Location) -> Location:
    if not -90.0 <= location.latitude <= 90.0:
        raise ValueError(f"{location.name}: latitude must be in [-90, 90]")
    if not -180.0 <= location.longitude <= 180.0:
        raise ValueError(f"{location.name}: longitude must be in [-180, 180]")
    if location.radius_km <= 0.0:
        raise ValueError(f"{location.name}: radius_km must be positive")
    return location


def load_locations(path: str | Path) -> list[Location]:
    """Load locations from CSV or ``name latitude longitude radius_km`` text."""
    path = Path(path)
    try:
        frame = pd.read_csv(path)
    except Exception:
        frame = None

    locations: list[Location] = []
    if frame is not None:
        aliases = {
            "latitude": ("latitude", "lat"),
            "longitude": ("longitude", "lon", "lng"),
            "radius_km": ("radius_km", "radius"),
            "depth_m": ("depth_m", "depth"),
        }
        columns = {column.lower(): column for column in frame.columns}

        def find(name: str, required: bool = True) -> str | None:
            for alias in aliases[name]:
                if alias in columns:
                    return columns[alias]
            if required:
                raise ValueError(f"{path}: missing {name} column")
            return None

        try:
            lat_col = find("latitude")
            lon_col = find("longitude")
            radius_col = find("radius_km", required=False)
            depth_col = find("depth_m", required=False)
        except ValueError:
            frame = None
        else:
            name_col = columns.get("name")
            for index, row in frame.iterrows():
                locations.append(
                    _validate(
                        Location(
                            name=str(row[name_col]) if name_col else f"Location {index + 1}",
                            latitude=float(row[lat_col]),
                            longitude=float(row[lon_col]),
                            radius_km=float(row[radius_col]) if radius_col else 100.0,
                            depth_m=float(row[depth_col]) if depth_col else 0.0,
                        )
                    )
                )

    if frame is None:
        for line_number, raw_line in enumerate(path.read_text().splitlines(), start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            match = _CUSTOM_LOCATION.match(line)
            if match is None:
                raise ValueError(f"{path}:{line_number}: cannot parse location")
            locations.append(
                _validate(
                    Location(
                        name=match.group("name").strip() or f"Location {line_number}",
                        latitude=float(match.group("latitude")),
                        longitude=float(match.group("longitude")),
                        radius_km=float(match.group("radius")),
                    )
                )
            )

    if not locations:
        raise ValueError(f"{path}: no locations found")
    return locations
