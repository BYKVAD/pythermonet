"""
test_localize_borefield_coordinates.py
--------------------------------------
Unit and integration tests for `localize_borefield_coordinates` without
``pyproj``.

Covers:
  - Projected metre-based CRSs (EPSG, compound EPSG, ESRI, OGC URN, PROJ, WKT)
  - 2D and 3D (`z`) borehole coordinates, custom `origin`, and single borehole
  - Real Silkeborg EWKT `.dat` integration via `read_borefield_coordinates_tsv`
  - Geographic CRSs (EPSG:4326, EPSG:4258, CRS84, PROJ, WKT) against exact
    ellipsoidal geodesic AEQD reference values
  - Rejection of non-metre projected CRSs, unknown/malformed CRSs, and invalid
    coordinate shapes
  - Repeated multi-threaded execution with `sys.modules["pyproj"] = None`,
    proving zero `pyproj` imports on background threads (QGIS / QThermonet)

Run with:
    python -m pytest tests/test_localize_borefield_coordinates.py -v
"""

from __future__ import annotations

import math
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from conftest import EXAMPLES_DIR

from pythermonet.components import (
    BorefieldCoordinatesInput,
    localize_borefield_coordinates,
)
from pythermonet.components._crs import (
    _EPSG_GEOGRAPHIC,
    _EPSG_PROJECTED_METRE_RANGES,
    _EPSG_PROJECTED_NON_METRE_RANGES,
)
from pythermonet.input import read_borefield_coordinates_tsv


class TestProjectedMetreCRS:
    """Metre-based projected CRSs localize by exact origin subtraction."""

    def test_epsg_25832_default_origin(self) -> None:
        bf = BorefieldCoordinatesInput(
            ids=["BH0", "BH1", "BH2"],
            x=np.array([556987.02, 557002.02, 556987.02]),
            y=np.array([6200998.37, 6200998.37, 6200983.37]),
            z=None,
            crs="EPSG:25832",
        )
        coords = localize_borefield_coordinates(bf)
        assert coords == [
            [0.0, 0.0],
            pytest.approx([15.0, 0.0], abs=1e-12),
            pytest.approx([0.0, -15.0], abs=1e-12),
        ]

    def test_epsg_25832_with_z_preserves_z(self) -> None:
        bf = BorefieldCoordinatesInput(
            ids=["BH0", "BH1"],
            x=np.array([556987.02, 557002.02]),
            y=np.array([6200998.37, 6200998.37]),
            z=np.array([-1.0, -2.5]),
            crs="EPSG:25832",
        )
        coords = localize_borefield_coordinates(bf)
        assert len(coords) == 2
        assert coords[0] == pytest.approx([0.0, 0.0, -1.0], abs=1e-12)
        assert coords[1] == pytest.approx([15.0, 0.0, -2.5], abs=1e-12)

    def test_custom_origin_projected(self) -> None:
        bf = BorefieldCoordinatesInput(
            ids=["BH0", "BH1"],
            x=np.array([532100.0, 532115.0]),
            y=np.array([6228000.0, 6228020.0]),
            z=None,
            crs="EPSG:25832",
        )
        coords = localize_borefield_coordinates(bf, origin=(532090.0, 6227990.0))
        assert coords == [[10.0, 10.0], [25.0, 30.0]]

    def test_single_borehole_default_origin(self) -> None:
        bf = BorefieldCoordinatesInput(
            ids=["BH0"],
            x=np.array([532105.1076]),
            y=np.array([6228011.8249]),
            z=None,
            crs="EPSG:25832",
        )
        assert localize_borefield_coordinates(bf) == [[0.0, 0.0]]

    @pytest.mark.parametrize(
        "crs",
        [
            "EPSG:25832",
            "epsg:25833",
            "EPSG:4093",
            "EPSG:7416",
            "EPSG:5972",
            "EPSG:32632",
            "EPSG:32755",
            "EPSG:3857",
            "EPSG:2154",
            "EPSG:27700",
            "EPSG:28992",
            "EPSG:2056",
            "EPSG:3006",
            "ESRI:102001",
            "urn:ogc:def:crs:EPSG::25832",
            "http://www.opengis.net/def/crs/EPSG/0/25832",
            "+proj=utm +zone=32 +ellps=GRS80 +units=m +no_defs",
            (
                'PROJCS["ETRS89 / UTM zone 32N",'
                'GEOGCS["ETRS89",DATUM["European_Terrestrial_Reference_System_1989",'
                'SPHEROID["GRS 1980",6378137,298.257222101]],'
                'PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],'
                'PROJECTION["Transverse_Mercator"],'
                'UNIT["metre",1.0]]'
            ),
            (
                'PROJCRS["ETRS89 / UTM zone 32N",'
                'BASEGEOGCRS["ETRS89",'
                'DATUM["European Terrestrial Reference System 1989",'
                'ELLIPSOID["GRS 1980",6378137,298.257222101,LENGTHUNIT["metre",1]]]],'
                'CS[Cartesian,2],LENGTHUNIT["metre",1]]'
            ),
        ],
    )
    def test_various_metre_crs_representations(self, crs: str) -> None:
        bf = BorefieldCoordinatesInput(
            ids=["1", "2"],
            x=np.array([1000.0, 1012.5]),
            y=np.array([2000.0, 1995.0]),
            z=None,
            crs=crs,
        )
        assert localize_borefield_coordinates(bf) == [[0.0, 0.0], [12.5, -5.0]]

    def test_silkeborg_borefield_dat_integration(self) -> None:
        dat_path = (
            EXAMPLES_DIR
            / "silkeborg_bhe_full_dimensioning_heat_settings_from_json"
            / "data"
            / "silkeborg_borefield_coordinates.dat"
        )
        bf = read_borefield_coordinates_tsv(dat_path)
        coords = localize_borefield_coordinates(bf)

        assert len(coords) == 6
        assert coords[0] == [0.0, 0.0, 0.0]
        for idx in range(1, len(coords)):
            dx = coords[idx][0] - coords[idx - 1][0]
            dy = coords[idx][1] - coords[idx - 1][1]
            assert math.hypot(dx, dy) == pytest.approx(15.0, abs=1e-3)
            assert coords[idx][2] == 0.0


class TestGeographicCRS:
    """Geographic CRSs project onto a local ellipsoidal AEQD frame in metres."""

    def test_epsg_4326_qthermonet_reference_points(self) -> None:
        # Matches QThermonet's tests/headless/test_localize_borefield.py case.
        bf = BorefieldCoordinatesInput(
            ids=["BH0", "BH1", "BH2"],
            x=np.array([9.9128, 9.9131, 9.9128]),
            y=np.array([55.9509, 55.9509, 55.9508]),
            z=None,
            crs="EPSG:4326",
        )
        coords = localize_borefield_coordinates(bf)

        assert coords[0] == [0.0, 0.0]
        # Analytical WGS84 geodesic values at lat=55.9509 deg, lon=9.9128 deg:
        # BH1 (dlon=+0.0003 deg, dlat=0): x = 18.7415553 m, y = +0.0000406 m
        # BH2 (dlon=0, dlat=-0.0001 deg): x = 0.0 m, y = -11.1340935 m
        assert coords[1][0] == pytest.approx(18.7415553, abs=1e-6)
        assert coords[1][1] == pytest.approx(0.0000406, abs=1e-6)
        assert coords[2][0] == pytest.approx(0.0, abs=1e-9)
        assert coords[2][1] == pytest.approx(-11.1340935, abs=1e-6)

    def test_geographic_with_z_and_custom_origin(self) -> None:
        bf = BorefieldCoordinatesInput(
            ids=["BH0", "BH1"],
            x=np.array([9.9128, 9.9131]),
            y=np.array([55.9509, 55.9509]),
            z=np.array([1.5, 2.0]),
            crs="EPSG:4258",
        )
        coords = localize_borefield_coordinates(bf, origin=(9.9128, 55.9509))
        assert coords[0] == [0.0, 0.0, 1.5]
        assert coords[1][0] == pytest.approx(18.7415553, abs=1e-6)
        assert coords[1][2] == 2.0

    @pytest.mark.parametrize(
        "crs",
        [
            "CRS84",
            "OGC:CRS84",
            "urn:ogc:def:crs:OGC:1.3:CRS84",
            "urn:ogc:def:crs:EPSG::4326",
            "+proj=longlat +datum=WGS84 +no_defs",
            (
                'GEOGCS["WGS 84",DATUM["WGS_1984",'
                'SPHEROID["WGS 84",6378137,298.257223563]],'
                'PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]]'
            ),
        ],
    )
    def test_geographic_crs_aliases_match_epsg_4326(self, crs: str) -> None:
        lons = np.array([9.9128, 9.9131, 9.9128])
        lats = np.array([55.9509, 55.9509, 55.9508])
        ref = localize_borefield_coordinates(
            BorefieldCoordinatesInput(["0", "1", "2"], lons, lats, None, "EPSG:4326")
        )
        got = localize_borefield_coordinates(
            BorefieldCoordinatesInput(["0", "1", "2"], lons, lats, None, crs)
        )
        np.testing.assert_allclose(got, ref, rtol=0.0, atol=1e-12)


class TestValidationAndErrors:
    """Invalid CRSs, non-metre projected CRSs, and malformed arrays raise ValueError."""

    @pytest.mark.parametrize(
        "crs,expected_unit",
        [
            ("EPSG:2263", "US survey foot"),
            ("EPSG:2913", "foot"),
            (
                "+proj=tmerc +lat_0=40 +lon_0=-74 +units=us-ft +no_defs",
                "US survey foot",
            ),
            ("+proj=utm +zone=32 +ellps=GRS80 +units=km +no_defs", "kilometre"),
            (
                'PROJCS["NAD83 / New York Long Island (ftUS)",'
                'GEOGCS["NAD83",DATUM["North_American_Datum_1983",'
                'SPHEROID["GRS 1980",6378137,298.257222101]],'
                'UNIT["degree",0.0174532925199433]],'
                'UNIT["US survey foot",0.3048006096012192]]',
                "US survey foot",
            ),
        ],
    )
    def test_non_metre_projected_crs_raises(self, crs: str, expected_unit: str) -> None:
        bf = BorefieldCoordinatesInput(
            ids=["BH0", "BH1"],
            x=np.array([1000.0, 1050.0]),
            y=np.array([2000.0, 2000.0]),
            z=None,
            crs=crs,
        )
        with pytest.raises(ValueError, match="not meters — cannot localize") as exc:
            localize_borefield_coordinates(bf)
        assert expected_unit in str(exc.value)

    @pytest.mark.parametrize(
        "bad_crs",
        [
            "",
            "   ",
            "not-a-crs",
            "EPSG:999999",
            "EPSG:abc",
            "FOO:25832",
            "+proj=not_a_real_projection",
            'PROJCS["broken"',
        ],
    )
    def test_unknown_or_malformed_crs_raises(self, bad_crs: str) -> None:
        bf = BorefieldCoordinatesInput(
            ids=["BH0"],
            x=np.array([0.0]),
            y=np.array([0.0]),
            z=None,
            crs=bad_crs,
        )
        with pytest.raises(ValueError):
            localize_borefield_coordinates(bf)

    def test_empty_coordinates_without_origin_raises(self) -> None:
        bf = BorefieldCoordinatesInput(
            ids=[],
            x=np.array([], dtype=float),
            y=np.array([], dtype=float),
            z=None,
            crs="EPSG:25832",
        )
        with pytest.raises(ValueError, match="at least one borehole"):
            localize_borefield_coordinates(bf)

    def test_mismatched_xy_or_z_lengths_raise(self) -> None:
        bf_xy = BorefieldCoordinatesInput(
            ids=["1", "2"],
            x=np.array([0.0, 1.0]),
            y=np.array([0.0]),
            z=None,
            crs="EPSG:25832",
        )
        with pytest.raises(ValueError, match="same 1D length"):
            localize_borefield_coordinates(bf_xy)

        bf_z = BorefieldCoordinatesInput(
            ids=["1", "2"],
            x=np.array([0.0, 1.0]),
            y=np.array([0.0, 1.0]),
            z=np.array([0.0]),
            crs="EPSG:25832",
        )
        with pytest.raises(ValueError, match="same 1D length"):
            localize_borefield_coordinates(bf_z)


class TestPyprojFreeAndThreadSafety:
    """Proves zero `pyproj` usage even across concurrent background threads."""

    def test_epsg_tables_are_pairwise_disjoint(self) -> None:
        geo = set(_EPSG_GEOGRAPHIC)
        metre: set[int] = set()
        for start, end in _EPSG_PROJECTED_METRE_RANGES:
            assert start <= end
            metre.update(range(start, end + 1))
        non_metre: set[int] = set()
        for start, end, _ in _EPSG_PROJECTED_NON_METRE_RANGES:
            assert start <= end
            non_metre.update(range(start, end + 1))

        assert geo.isdisjoint(metre)
        assert geo.isdisjoint(non_metre)
        assert metre.isdisjoint(non_metre)

    def test_works_on_background_threads_with_pyproj_blocked(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Setting sys.modules["pyproj"] = None makes Python raise
        # ModuleNotFoundError immediately on any `import pyproj` attempt.
        monkeypatch.setitem(sys.modules, "pyproj", None)

        projected = BorefieldCoordinatesInput(
            ids=["BH0", "BH1", "BH2"],
            x=np.array([556987.02, 557002.02, 556987.02]),
            y=np.array([6200998.37, 6200998.37, 6200983.37]),
            z=None,
            crs="EPSG:25832",
        )
        geographic = BorefieldCoordinatesInput(
            ids=["BH0", "BH1", "BH2"],
            x=np.array([9.9128, 9.9131, 9.9128]),
            y=np.array([55.9509, 55.9509, 55.9508]),
            z=None,
            crs="EPSG:4326",
        )

        def worker(i: int) -> tuple[list[list[float]], list[list[float]]]:
            return (
                localize_borefield_coordinates(projected),
                localize_borefield_coordinates(geographic),
            )

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(worker, range(16)))

        assert len(results) == 16
        for proj_coords, geo_coords in results:
            assert proj_coords[1] == pytest.approx([15.0, 0.0], abs=1e-12)
            assert proj_coords[2] == pytest.approx([0.0, -15.0], abs=1e-12)
            assert geo_coords[1][0] == pytest.approx(18.7415553, abs=1e-6)
            assert geo_coords[2][1] == pytest.approx(-11.1340935, abs=1e-6)
