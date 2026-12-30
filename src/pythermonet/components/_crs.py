"""Pure-Python CRS classification and local ellipsoidal AEQD projection.

Replaces ``pyproj`` for `localize_borefield_coordinates` so coordinate
localization works without loading ``libproj`` — avoiding crashes when
pythermonet runs on background threads inside host applications that link
their own PROJ library (such as QGIS Processing tasks in QThermonet).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class CRSInfo:
    """Minimal CRS metadata needed by `localize_borefield_coordinates`.

    Parameters
    ----------
    is_geographic : bool
        True for angular-unit geographic CRSs (longitude/latitude in
        degrees), False for projected linear-unit CRSs.
    unit_name : str
        Horizontal axis unit name (e.g. ``"metre"``, ``"degree"``,
        ``"US survey foot"``).
    semi_major_metre : float
        Ellipsoid semi-major axis [m], used when `is_geographic` is True.
    inverse_flattening : float
        Ellipsoid inverse flattening ``1 / f`` (``0.0`` for a sphere).

    """

    is_geographic: bool
    unit_name: str = "metre"
    semi_major_metre: float = 6378137.0
    inverse_flattening: float = 298.257223563


# ---------------------------------------------------------------------------
# Standard reference ellipsoids: (semi_major_metre, inverse_flattening)
# ---------------------------------------------------------------------------
_WGS84 = (6378137.0, 298.257223563)
_GRS80 = (6378137.0, 298.257222101)
_INTL24 = (6378388.0, 297.0)
_BESSEL = (6377397.155, 299.1528128)
_AIRY = (6377563.396, 299.3249646)
_CLARKE66 = (6378206.4, 294.978698213898)
_CLARKE80_IGN = (6378249.2, 293.4660212936269)
_KRASSOWSKY = (6378245.0, 298.3)
_WGS72 = (6378135.0, 298.26)
_SPHERE = (6370997.0, 0.0)

_PROJ_ELLIPSOIDS: dict[str, tuple[float, float]] = {
    "WGS84": _WGS84,
    "GRS80": _GRS80,
    "ETRS89": _GRS80,
    "NAD83": _GRS80,
    "INTL": _INTL24,
    "BESSEL": _BESSEL,
    "AIRY": _AIRY,
    "OSGB36": _AIRY,
    "CLRK66": _CLARKE66,
    "NAD27": _CLARKE66,
    "CLRK80IGN": _CLARKE80_IGN,
    "KRASS": _KRASSOWSKY,
    "WGS72": _WGS72,
    "SPHERE": _SPHERE,
}

# ---------------------------------------------------------------------------
# EPSG & ESRI tables
# ---------------------------------------------------------------------------
_EPSG_GEOGRAPHIC: dict[int, tuple[float, float]] = {
    # WGS 84 / WGS 72
    4326: _WGS84,
    4979: _WGS84,
    9755: _WGS84,
    4322: _WGS72,
    4985: _WGS72,
    # GRS 1980 (ETRS89, NAD83, SWEREF99, RGF93, CHTRS95, GDA, NZGD, JGD, SIRGAS, CGCS)
    4258: _GRS80,
    4937: _GRS80,
    4269: _GRS80,
    4617: _GRS80,
    6318: _GRS80,
    4151: _GRS80,
    4171: _GRS80,
    4619: _GRS80,
    4283: _GRS80,
    7844: _GRS80,
    4167: _GRS80,
    4612: _GRS80,
    6668: _GRS80,
    4674: _GRS80,
    4490: _GRS80,
    4742: _GRS80,
    4659: _GRS80,
    5324: _GRS80,
    8086: _GRS80,
    # Classic European & North American datums
    4230: _INTL24,  # ED50
    4265: _INTL24,  # Monte Mario
    4313: _INTL24,  # Belge 1972
    4314: _BESSEL,  # DHDN
    4149: _BESSEL,  # CH1903
    4150: _BESSEL,  # CH1903+
    4289: _BESSEL,  # Amersfoort
    4312: _BESSEL,  # MGI
    4301: _BESSEL,  # Tokyo
    4277: _AIRY,  # OSGB36
    4267: _CLARKE66,  # NAD27
    4275: _CLARKE80_IGN,  # NTF
    4284: _KRASSOWSKY,  # Pulkovo 1942
}

# Inclusive (start, end) ranges of EPSG projected (and projected-horizontal
# compound) CRSs whose horizontal axes are in metres.
_EPSG_PROJECTED_METRE_RANGES: tuple[tuple[int, int], ...] = (
    # Denmark & pan-European ETRS89
    (25828, 25838),  # ETRS89 / UTM zone 28N..38N (25832, 25833 = Denmark)
    (4093, 4096),  # ETRS89 / DKTM1..DKTM4 (Denmark)
    (7416, 7417),  # ETRS89 / UTM zone 32N & 33N + DVR90 height (Denmark)
    (3034, 3035),  # ETRS89-extended / LCC Europe & LAEA Europe
    (3038, 3051),  # ETRS89 / TM26..TM39 (3044, 3045 = UTM 32N/33N N-E)
    # Nordics
    (3006, 3018),  # SWEREF99 TM & local zones (Sweden)
    (3021, 3021),  # RT90 2.5 gon V (Sweden)
    (5105, 5130),  # ETRS89 / NTM zone 5..30 (Norway)
    (5945, 5966),  # ETRS89 / NTM zone 5..26 + NN2000 height (Norway)
    (5971, 5976),  # ETRS89 / UTM zone 31N..36N + NN2000 height (Norway)
    (3067, 3067),  # ETRS89 / TM35FIN(E,N) (Finland)
    (3873, 3885),  # ETRS89 / GK19FIN..GK31FIN (Finland)
    (3057, 3057),  # ISN93 / Lambert 1993 (Iceland)
    (5325, 5325),  # ISN2004 / Lambert 2004 (Iceland)
    (8088, 8088),  # ISN2016 / Lambert 2016 (Iceland)
    # Global WGS 84 UTM, UPS, Mercator, Polar, Equal Earth
    (32601, 32661),  # WGS 84 / UTM zone 1N..60N & UPS North
    (32701, 32761),  # WGS 84 / UTM zone 1S..60S & UPS South
    (3857, 3857),  # WGS 84 / Pseudo-Mercator
    (3395, 3395),  # WGS 84 / World Mercator
    (3031, 3031),  # Antarctic Polar Stereographic
    (3413, 3413),  # WGS 84 / NSIDC Sea Ice Polar Stereographic North
    (3995, 3995),  # WGS 84 / Arctic Polar Stereographic
    (6933, 6933),  # WGS 84 / NSIDC EASE-Grid 2.0 Global
    (8857, 8859),  # WGS 84 / Equal Earth
    # European national metre grids
    (2154, 2154),  # RGF93 v1 / Lambert-93 (France)
    (3942, 3950),  # RGF93 v1 / CC42..CC50 (France)
    (27571, 27574),  # NTF (Paris) / Lambert zone I..IV (France)
    (27700, 27700),  # OSGB36 / British National Grid (UK)
    (2157, 2157),  # IRENET95 / Irish Transverse Mercator
    (29902, 29903),  # TM65 / TM75 Irish Grid
    (28992, 28992),  # Amersfoort / RD New (Netherlands)
    (7415, 7415),  # Amersfoort / RD New + NAP height (Netherlands)
    (31370, 31370),  # Belge 1972 / Belgian Lambert 72
    (3812, 3812),  # ETRS89 / Belgian Lambert 2008
    (2169, 2169),  # LUREF / Luxembourg TM
    (2056, 2056),  # CH1903+ / LV95 (Switzerland)
    (21781, 21781),  # CH1903 / LV03 (Switzerland)
    (31466, 31469),  # DHDN / 3-degree Gauss-Kruger zone 2..5 (Germany)
    (4647, 4647),  # ETRS89 / UTM zone 32N (zE-N) (Germany)
    (5554, 5556),  # ETRS89 / UTM zone 31N..33N + DHHN92 height (Germany)
    (5650, 5653),  # ETRS89 / UTM zone 33N (zE-N) & GK (Germany)
    (31254, 31259),  # MGI / Austria GK
    (31284, 31287),  # MGI / Austria M28..M34
    (3416, 3416),  # ETRS89 / Austria Lambert
    (2176, 2180),  # ETRF2000-PL / CS2000 & CS92 (Poland)
    (5514, 5514),  # S-JTSK / Krovak East North (Czechia/Slovakia)
    (23700, 23700),  # HD72 / EOV (Hungary)
    (3763, 3763),  # ETRS89 / Portugal TM06
    (23028, 23038),  # ED50 / UTM zone 28N..38N
    (3003, 3004),  # Monte Mario / Italy zone 1 & 2
    (7791, 7794),  # RDN2008 / UTM zone 32N..34N & Italy Zone (Italy)
    (2100, 2100),  # GGRS87 / Greek Grid
    (3794, 3794),  # D96 / TM (Slovenia)
    (3765, 3765),  # HTRS96 / Croatia TM
    (3844, 3844),  # Pulkovo 1942(58) / Stereo70 (Romania)
    (3301, 3301),  # Estonian Coordinate System of 1997
    (3059, 3059),  # LKS-92 / Latvia TM
    (3346, 3346),  # LKS94 / Lithuania TM
    # Americas & Asia-Pacific metre grids
    (26901, 26923),  # NAD83 / UTM zone 1N..23N
    (26701, 26722),  # NAD27 / UTM zone 1N..22N
    (2955, 2962),  # NAD83(CSRS) / UTM zones (Canada)
    (3154, 3159),  # NAD83(CSRS) / UTM zones (Canada)
    (3978, 3979),  # NAD83 / Canada Atlas Lambert
    (6330, 6352),  # NAD83(2011) / UTM zones
    (31978, 31985),  # SIRGAS 2000 / UTM zone 18S..25S
    (28348, 28358),  # GDA94 / MGA zone 48..58 (Australia)
    (7848, 7858),  # GDA2020 / MGA zone 48..58 (Australia)
    (2193, 2193),  # NZGD2000 / New Zealand Transverse Mercator 2000
    (6669, 6687),  # JGD2011 / Japan Plane Rectangular CS I..XIX
    (5179, 5179),  # Korea 2000 / Unified CS
    (5186, 5186),  # Korea 2000 / Central Belt 2010
    (4513, 4554),  # CGCS2000 / 3-degree Gauss-Kruger (China)
)

# Inclusive (start, end, unit_name) ranges of well-known non-metre projected
# EPSG CRSs (State Plane feet / US survey feet) so callers receive a specific
# unit-mismatch error.
_EPSG_PROJECTED_NON_METRE_RANGES: tuple[tuple[int, int, str], ...] = (
    (2222, 2224, "foot"),
    (2225, 2230, "US survey foot"),
    (2231, 2233, "foot"),
    (2234, 2241, "US survey foot"),
    (2242, 2242, "foot"),
    (2243, 2256, "US survey foot"),
    (2257, 2259, "foot"),
    (2260, 2264, "US survey foot"),
    (2267, 2270, "foot"),
    (2271, 2284, "US survey foot"),
    (2913, 2914, "foot"),
    (2992, 2992, "foot"),
    (3435, 3436, "US survey foot"),
    (6539, 6539, "US survey foot"),
    (26729, 26799, "US survey foot"),
    (32001, 32058, "US survey foot"),
)

_ESRI_PROJECTED_METRE_CODES: frozenset[int] = frozenset(
    {
        102001,  # Canada Albers Equal Area Conic
        102003,  # USA Contiguous Albers Equal Area Conic
        102008,  # North America Albers Equal Area Conic
        102013,  # Europe Albers Equal Area Conic
        102014,  # Europe Lambert Conformal Conic
        54009,  # World Mollweide
        54030,  # World Robinson
    }
)

_OGC_WGS84_NAMES: frozenset[str] = frozenset(
    {
        "WGS84",
        "WGS 84",
        "CRS84",
        "CRS:84",
        "OGC:CRS84",
        "URN:OGC:DEF:CRS:OGC:1.3:CRS84",
        "URN:OGC:DEF:CRS:OGC:2:84",
    }
)

_KNOWN_PROJ_NAMES: frozenset[str] = frozenset(
    {
        "longlat",
        "latlong",
        "lonlat",
        "latlon",
        "utm",
        "tmerc",
        "etmerc",
        "merc",
        "webmerc",
        "lcc",
        "aea",
        "laea",
        "aeqd",
        "stere",
        "sterea",
        "ups",
        "somerc",
        "omerc",
        "krovak",
        "cass",
        "poly",
        "eqc",
        "cea",
        "sinu",
        "moll",
        "robin",
        "eqearth",
        "nzmg",
        "gstmerc",
    }
)

_PROJ_LINEAR_UNITS: dict[str, str] = {
    "m": "metre",
    "meter": "metre",
    "meters": "metre",
    "metre": "metre",
    "metres": "metre",
    "us-ft": "US survey foot",
    "ft": "foot",
    "km": "kilometre",
    "yd": "yard",
    "us-yd": "US survey yard",
    "mi": "statute mile",
    "us-mi": "US survey mile",
    "link": "Clarke's link",
    "ch": "chain",
    "dm": "decimetre",
    "cm": "centimetre",
    "mm": "millimetre",
    "in": "inch",
    "us-in": "US survey inch",
    "ind-ft": "Indian foot",
    "ind-yd": "Indian yard",
    "cla-ft": "Clarke's foot",
    "ger-m": "German legal metre",
}

_AUTH_CODE_RE = re.compile(r"^([A-Za-z]+)\s*:\s*(\d+)$")
_URN_CODE_RE = re.compile(r"^urn:ogc:def:crs:([A-Za-z]+):[^:]*:(\d+)$", re.IGNORECASE)
_URI_CODE_RE = re.compile(
    r"^https?://www\.opengis\.net/def/crs/([A-Za-z]+)/[^/]+/(\d+)$",
    re.IGNORECASE,
)
_WKT_ELLIPSOID_RE = re.compile(
    r'(?:SPHEROID|ELLIPSOID)\s*\[\s*"[^"]*"\s*,\s*([0-9.eE+-]+)\s*,\s*([0-9.eE+-]+)',
    re.IGNORECASE,
)
_WKT_LENGTHUNIT_RE = re.compile(
    r'LENGTHUNIT\s*\[\s*"([^"]+)"\s*,\s*([0-9.eE+-]+)',
    re.IGNORECASE,
)
_WKT_UNIT_RE = re.compile(
    r'UNIT\s*\[\s*"([^"]+)"\s*,\s*([0-9.eE+-]+)',
    re.IGNORECASE,
)
_WKT_ANGLEUNIT_RE = re.compile(
    r'(?:ANGLEUNIT|UNIT)\s*\[\s*"([^"]+)"',
    re.IGNORECASE,
)


def _in_ranges(code: int, ranges: tuple[tuple[int, int], ...]) -> bool:
    return any(start <= code <= end for start, end in ranges)


def _classify_authority_code(authority: str, code: int, raw: str) -> CRSInfo:
    if authority == "EPSG":
        if code in _EPSG_GEOGRAPHIC:
            a, rf = _EPSG_GEOGRAPHIC[code]
            return CRSInfo(
                is_geographic=True,
                unit_name="degree",
                semi_major_metre=a,
                inverse_flattening=rf,
            )
        if _in_ranges(code, _EPSG_PROJECTED_METRE_RANGES):
            return CRSInfo(is_geographic=False, unit_name="metre")
        for start, end, unit_name in _EPSG_PROJECTED_NON_METRE_RANGES:
            if start <= code <= end:
                return CRSInfo(is_geographic=False, unit_name=unit_name)
        raise ValueError(f"Unknown or unsupported EPSG CRS: {raw!r}")

    if authority == "ESRI":
        if code in _ESRI_PROJECTED_METRE_CODES:
            return CRSInfo(is_geographic=False, unit_name="metre")
        raise ValueError(f"Unknown or unsupported ESRI CRS: {raw!r}")

    raise ValueError(f"Unknown or unsupported CRS authority in {raw!r}")


def _parse_proj_string(raw: str) -> CRSInfo:
    params: dict[str, str] = {}
    for token in raw.split():
        if not token.startswith("+"):
            continue
        key, sep, val = token[1:].partition("=")
        params[key.lower()] = val if sep else ""

    proj_name = params.get("proj", "").lower()
    if not proj_name or proj_name not in _KNOWN_PROJ_NAMES:
        raise ValueError(f"Unknown or invalid PROJ CRS string: {raw!r}")

    if proj_name in {"longlat", "latlong", "lonlat", "latlon"}:
        a, rf = _WGS84
        if "datum" in params:
            datum_key = params["datum"].upper()
            if datum_key not in _PROJ_ELLIPSOIDS:
                raise ValueError(
                    f"Unknown PROJ datum '{params['datum']}' in CRS: {raw!r}"
                )
            a, rf = _PROJ_ELLIPSOIDS[datum_key]
        if "ellps" in params:
            ellps_key = params["ellps"].upper()
            if ellps_key not in _PROJ_ELLIPSOIDS:
                raise ValueError(
                    f"Unknown PROJ ellipsoid '{params['ellps']}' in CRS: {raw!r}"
                )
            a, rf = _PROJ_ELLIPSOIDS[ellps_key]
        if "r" in params and params["r"]:
            a, rf = float(params["r"]), 0.0
        if "a" in params and params["a"]:
            a = float(params["a"])
            if "rf" in params and params["rf"]:
                rf = float(params["rf"])
            elif "f" in params and params["f"]:
                f_val = float(params["f"])
                rf = 0.0 if f_val == 0.0 else 1.0 / f_val
            elif "b" in params and params["b"]:
                b_val = float(params["b"])
                f_val = (a - b_val) / a
                rf = 0.0 if f_val == 0.0 else 1.0 / f_val
            else:
                rf = 0.0
        return CRSInfo(
            is_geographic=True,
            unit_name="degree",
            semi_major_metre=a,
            inverse_flattening=rf,
        )

    if "units" in params:
        units_key = params["units"].lower()
        if units_key not in _PROJ_LINEAR_UNITS:
            raise ValueError(
                f"Unknown PROJ linear unit '{params['units']}' in CRS: {raw!r}"
            )
        return CRSInfo(is_geographic=False, unit_name=_PROJ_LINEAR_UNITS[units_key])

    if "to_meter" in params and params["to_meter"]:
        factor = float(params["to_meter"])
        if abs(factor - 1.0) <= 1e-12:
            return CRSInfo(is_geographic=False, unit_name="metre")
        if abs(factor - 1200.0 / 3937.0) <= 1e-9:
            return CRSInfo(is_geographic=False, unit_name="US survey foot")
        if abs(factor - 0.3048) <= 1e-9:
            return CRSInfo(is_geographic=False, unit_name="foot")
        if abs(factor - 1000.0) <= 1e-9:
            return CRSInfo(is_geographic=False, unit_name="kilometre")
        return CRSInfo(
            is_geographic=False, unit_name=f"custom ({params['to_meter']} m)"
        )

    return CRSInfo(is_geographic=False, unit_name="metre")


def _strip_nested_geog_blocks(wkt: str) -> str:
    """Remove nested GEOGCS/GEOGCRS/BASEGEOGCRS blocks from a PROJCS/PROJCRS WKT."""
    pattern = re.compile(
        r"(?:BASEGEOGCRS|BASEGEODCRS|GEOGCRS|GEODCRS|GEOGCS)\s*\[",
        re.IGNORECASE,
    )
    out: list[str] = []
    pos = 0
    while pos < len(wkt):
        match = pattern.search(wkt, pos)
        if match is None:
            out.append(wkt[pos:])
            break
        out.append(wkt[pos : match.start()])
        depth = 1
        idx = match.end()
        while idx < len(wkt) and depth > 0:
            if wkt[idx] == "[":
                depth += 1
            elif wkt[idx] == "]":
                depth -= 1
            idx += 1
        pos = idx
    return "".join(out)


def _extract_first_block(wkt: str, prefixes: tuple[str, ...]) -> str | None:
    pattern = re.compile(
        r"(?:" + "|".join(prefixes) + r")\s*\[",
        re.IGNORECASE,
    )
    match = pattern.search(wkt)
    if match is None:
        return None
    depth = 1
    idx = match.end()
    while idx < len(wkt) and depth > 0:
        if wkt[idx] == "[":
            depth += 1
        elif wkt[idx] == "]":
            depth -= 1
        idx += 1
    if depth != 0:
        return None
    return wkt[match.start() : idx]


def _parse_wkt_crs(raw: str) -> CRSInfo:
    if raw.count("[") == 0 or raw.count("[") != raw.count("]"):
        raise ValueError(f"Malformed WKT CRS string: {raw!r}")

    upper = raw.upper()
    if upper.startswith(("COMPD_CS[", "COMPOUNDCRS[")):
        horiz = _extract_first_block(
            raw, ("PROJCRS", "PROJCS", "GEOGCRS", "GEODCRS", "GEOGCS")
        )
        if horiz is None:
            raise ValueError(f"Compound WKT CRS contains no horizontal CRS: {raw!r}")
        return _parse_wkt_crs(horiz)

    if upper.startswith(("GEOGCS[", "GEOGCRS[", "GEODCRS[")):
        ellipsoid_match = _WKT_ELLIPSOID_RE.search(raw)
        if ellipsoid_match is None:
            raise ValueError(
                f"Geographic WKT CRS is missing SPHEROID/ELLIPSOID: {raw!r}"
            )
        a = float(ellipsoid_match.group(1))
        rf = float(ellipsoid_match.group(2))
        stripped = re.sub(
            r"(?:SPHEROID|ELLIPSOID|PRIMEM|MERIDIAN)\s*\[[^\]]*\]",
            "",
            raw,
            flags=re.IGNORECASE,
        )
        unit_matches = _WKT_ANGLEUNIT_RE.findall(stripped)
        if unit_matches:
            angle_unit = unit_matches[-1].strip().lower()
            if angle_unit not in {"degree", "degrees", "deg"}:
                raise ValueError(
                    f"Geographic WKT CRS uses unsupported angular unit "
                    f"'{unit_matches[-1]}': {raw!r}"
                )
        return CRSInfo(
            is_geographic=True,
            unit_name="degree",
            semi_major_metre=a,
            inverse_flattening=rf,
        )

    if upper.startswith(("PROJCS[", "PROJCRS[")):
        length_match = _WKT_LENGTHUNIT_RE.search(raw)
        if length_match is not None:
            unit_name = length_match.group(1).strip()
            factor = float(length_match.group(2))
        else:
            outer = _strip_nested_geog_blocks(raw)
            outer_units = list(_WKT_UNIT_RE.finditer(outer))
            if not outer_units:
                raise ValueError(f"Projected WKT CRS is missing linear UNIT: {raw!r}")
            unit_name = outer_units[-1].group(1).strip()
            factor = float(outer_units[-1].group(2))

        if (
            unit_name.lower()
            in {
                "metre",
                "meter",
                "m",
                "metres",
                "meters",
            }
            or abs(factor - 1.0) <= 1e-12
        ):
            return CRSInfo(is_geographic=False, unit_name="metre")
        return CRSInfo(is_geographic=False, unit_name=unit_name)

    raise ValueError(f"Unsupported WKT CRS string: {raw!r}")


def classify_crs(crs_input: str) -> CRSInfo:
    """Classify a CRS identifier, URN/URI, PROJ string, or WKT CRS string.

    Parameters
    ----------
    crs_input : str
        CRS string such as ``"EPSG:25832"``, ``"EPSG:4326"``, ``"CRS84"``,
        an OGC URN/URI, a PROJ ``+proj=...`` string, or a WKT1/WKT2 CRS
        definition.

    Returns
    -------
    CRSInfo
        Whether the CRS is geographic or projected, its horizontal unit,
        and (for geographic CRSs) its reference ellipsoid parameters.

    Raises
    ------
    ValueError
        If `crs_input` is empty, malformed, or not a recognized CRS.

    """
    if not isinstance(crs_input, str) or not crs_input.strip():
        raise ValueError(f"Invalid or empty CRS: {crs_input!r}")

    raw = crs_input.strip()
    upper = raw.upper()

    if upper in _OGC_WGS84_NAMES:
        return CRSInfo(
            is_geographic=True,
            unit_name="degree",
            semi_major_metre=_WGS84[0],
            inverse_flattening=_WGS84[1],
        )

    if raw.startswith("+"):
        return _parse_proj_string(raw)

    if upper.startswith(
        (
            "PROJCS[",
            "PROJCRS[",
            "GEOGCS[",
            "GEOGCRS[",
            "GEODCRS[",
            "COMPD_CS[",
            "COMPOUNDCRS[",
        )
    ):
        return _parse_wkt_crs(raw)

    for pattern in (_AUTH_CODE_RE, _URN_CODE_RE, _URI_CODE_RE):
        match = pattern.match(raw)
        if match is not None:
            authority = match.group(1).upper()
            code = int(match.group(2))
            return _classify_authority_code(authority, code, raw)

    raise ValueError(f"Unknown or unsupported CRS: {crs_input!r}")


def _aeqd_point(
    lon0_deg: float,
    lat0_deg: float,
    lon_deg: float,
    lat_deg: float,
    semi_major_metre: float,
    inverse_flattening: float,
) -> tuple[float, float]:
    """Project one (lon, lat) [deg] onto the local ellipsoidal AEQD plane [m]."""
    f = 1.0 / inverse_flattening if inverse_flattening > 0.0 else 0.0
    b = semi_major_metre * (1.0 - f)

    phi1 = math.radians(lat0_deg)
    phi2 = math.radians(lat_deg)
    dlon = (math.radians(lon_deg - lon0_deg) + math.pi) % (2.0 * math.pi) - math.pi

    if phi1 == phi2 and dlon == 0.0:
        return 0.0, 0.0

    half_pi = 0.5 * math.pi
    u1 = (
        math.copysign(half_pi, phi1)
        if abs(phi1) >= half_pi
        else math.atan((1.0 - f) * math.tan(phi1))
    )
    u2 = (
        math.copysign(half_pi, phi2)
        if abs(phi2) >= half_pi
        else math.atan((1.0 - f) * math.tan(phi2))
    )
    sin_u1, cos_u1 = math.sin(u1), math.cos(u1)
    sin_u2, cos_u2 = math.sin(u2), math.cos(u2)

    lam = dlon
    converged = False
    sin_sig = cos_sig = sig = cos2_alpha = cos_2sigm = t1 = t2 = 0.0

    for _ in range(200):
        sin_lam, cos_lam = math.sin(lam), math.cos(lam)
        t1 = cos_u2 * sin_lam
        t2 = cos_u1 * sin_u2 - sin_u1 * cos_u2 * cos_lam
        sin_sig = math.hypot(t1, t2)
        if sin_sig == 0.0:
            return 0.0, 0.0
        cos_sig = sin_u1 * sin_u2 + cos_u1 * cos_u2 * cos_lam
        sig = math.atan2(sin_sig, cos_sig)
        sin_alpha = cos_u1 * cos_u2 * sin_lam / sin_sig
        cos2_alpha = 1.0 - sin_alpha * sin_alpha
        cos_2sigm = (
            0.0 if cos2_alpha == 0.0 else cos_sig - 2.0 * sin_u1 * sin_u2 / cos2_alpha
        )
        c = (f / 16.0) * cos2_alpha * (4.0 + f * (4.0 - 3.0 * cos2_alpha))
        lam_prev = lam
        lam = dlon + (1.0 - c) * f * sin_alpha * (
            sig
            + c
            * sin_sig
            * (cos_2sigm + c * cos_sig * (-1.0 + 2.0 * cos_2sigm * cos_2sigm))
        )
        if abs(lam - lam_prev) <= 1e-14:
            converged = True
            break

    if not converged:
        # Nearly antipodal fallback using the IUGG mean radius.
        sin_dlon, cos_dlon = math.sin(dlon), math.cos(dlon)
        t1 = math.cos(phi2) * sin_dlon
        t2 = (
            math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * cos_dlon
        )
        sig = math.atan2(
            math.hypot(t1, t2),
            math.sin(phi1) * math.sin(phi2)
            + math.cos(phi1) * math.cos(phi2) * cos_dlon,
        )
        mean_radius = (2.0 * semi_major_metre + b) / 3.0
        s12 = mean_radius * sig
        azi1 = math.atan2(t1, t2)
        return s12 * math.sin(azi1), s12 * math.cos(azi1)

    u2_sq = cos2_alpha * (semi_major_metre * semi_major_metre - b * b) / (b * b)
    sqrt_1_u2 = math.sqrt(1.0 + u2_sq)
    k1 = (sqrt_1_u2 - 1.0) / (sqrt_1_u2 + 1.0)
    big_a = (1.0 + 0.25 * k1 * k1) / (1.0 - k1)
    big_b = k1 * (1.0 - 0.375 * k1 * k1)
    dsig = (
        big_b
        * sin_sig
        * (
            cos_2sigm
            + 0.25
            * big_b
            * (
                cos_sig * (-1.0 + 2.0 * cos_2sigm * cos_2sigm)
                - (1.0 / 6.0)
                * big_b
                * cos_2sigm
                * (-3.0 + 4.0 * sin_sig * sin_sig)
                * (-3.0 + 4.0 * cos_2sigm * cos_2sigm)
            )
        )
    )
    s12 = b * big_a * (sig - dsig)
    azi1 = math.atan2(t1, t2)
    return s12 * math.sin(azi1), s12 * math.cos(azi1)


def aeqd_forward(
    lon_deg: list[float],
    lat_deg: list[float],
    origin_lon_deg: float,
    origin_lat_deg: float,
    semi_major_metre: float,
    inverse_flattening: float,
) -> tuple[list[float], list[float]]:
    """Project geographic (lon, lat) coordinates onto a local AEQD plane [m].

    Matches PROJ's ellipsoidal oblique azimuthal-equidistant projection
    (``+proj=aeqd +lat_0=... +lon_0=... +a=... +rf=... +units=m``): each
    point is placed at its ellipsoidal geodesic distance and forward
    azimuth from `(origin_lon_deg, origin_lat_deg)`.

    Parameters
    ----------
    lon_deg : list of float
        Longitudes [deg].
    lat_deg : list of float
        Latitudes [deg].
    origin_lon_deg : float
        Origin longitude [deg].
    origin_lat_deg : float
        Origin latitude [deg].
    semi_major_metre : float
        Ellipsoid semi-major axis [m].
    inverse_flattening : float
        Ellipsoid inverse flattening ``1 / f`` (``0.0`` for a sphere).

    Returns
    -------
    tuple of (list of float, list of float)
        Local `(x, y)` coordinates in meters (East, North).

    """
    local_x: list[float] = []
    local_y: list[float] = []
    for lon, lat in zip(lon_deg, lat_deg):
        x_m, y_m = _aeqd_point(
            lon0_deg=origin_lon_deg,
            lat0_deg=origin_lat_deg,
            lon_deg=lon,
            lat_deg=lat,
            semi_major_metre=semi_major_metre,
            inverse_flattening=inverse_flattening,
        )
        local_x.append(x_m)
        local_y.append(y_m)
    return local_x, local_y
