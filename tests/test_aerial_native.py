"""Resampling onto the tile grid, access keys and source definitions of natix_reality/aerial. CPU only."""
import numpy as np
import pytest

from natix_reality.aerial import native, sources
from natix_reality.aerial.tiles import TILE_PX, WORLD_M


def test_resample_recovers_a_web_mercator_raster():
    """A raster given in web mercator itself must come back unchanged (identity resampling)."""
    z, x, y = 18, 140000, 91000
    west, south, east, north = native.tile_bounds(z, x, y)
    rng = np.random.default_rng(0)
    image = rng.integers(0, 255, size=(TILE_PX, TILE_PX, 3), dtype=np.uint8)
    out = native.resample_to_tile(image, (west, north), ((east - west) / TILE_PX, (north - south) / TILE_PX),
                                  "EPSG:3857", z, x, y)
    assert np.abs(out.astype(int) - image.astype(int)).max() <= 1


def test_resample_in_utm_places_a_marker_where_it_belongs():
    """A bright spot at a known UTM position lands at the matching pixel of the tile."""
    from pyproj import Transformer
    z = 18
    n = 2 ** z
    lon, lat = 11.0, 45.5                                   # Veneto, UTM zone 32N
    x = int((lon + 180) / 360 * n)
    y = int((1 - np.arcsinh(np.tan(np.radians(lat))) / np.pi) / 2 * n)
    minx, miny, maxx, maxy = native.native_bounds("EPSG:32632", z, x, y)
    res = 0.25
    width, height = int((maxx - minx) / res) + 1, int((maxy - miny) / res) + 1
    image = np.zeros((height, width, 3), np.uint8)
    west, south, east, north = native.tile_bounds(z, x, y)
    mx, my = (west + east) / 2, (south + north) / 2         # centre of the tile in web mercator
    ex, ey = Transformer.from_crs("EPSG:3857", "EPSG:32632", always_xy=True).transform(mx, my)
    row, col = int((maxy - ey) / res), int((ex - minx) / res)
    image[row - 8:row + 9, col - 8:col + 9] = 255
    out = native.resample_to_tile(image, (minx, maxy), (res, res), "EPSG:32632", z, x, y)
    ys, xs = np.nonzero(out[:, :, 0] > 128)
    assert abs(xs.mean() - TILE_PX / 2) < 2 and abs(ys.mean() - TILE_PX / 2) < 2


def test_wms_url_templates():
    url = sources.SOURCES["it_trento_pat2015"]["url"]
    assert "SRS=EPSG:3857" in url and "{bbox}" in url and "WIDTH=256&HEIGHT=256" in url
    veneto = sources.SOURCES["it_veneto_agea2024"]["url"]
    assert "SRS=EPSG:32632" in veneto and "{width}" in veneto and "{height}" in veneto


def test_personal_key_is_taken_from_the_environment(monkeypatch):
    cfg = sources.SOURCES["hr_dgu2024"]
    monkeypatch.delenv("DGU_AUTHKEY", raising=False)
    assert not sources.is_available(cfg)
    monkeypatch.setenv("DGU_AUTHKEY", "secret")
    assert sources.is_available(cfg)
    assert "authKey=secret" in sources.tile_url("hr_dgu2024", 18, 140000, 91000)
    assert sources.is_available(sources.SOURCES["swisstopo"])


def test_liechtenstein_is_served_by_swisstopo():
    assert sources.sources_of("Liechtenstein") == ["swisstopo"]
    assert "li_swisstopo" not in sources.SOURCES


def test_every_source_has_a_known_kind_and_what_it_needs():
    for name, cfg in sources.SOURCES.items():
        assert cfg["kind"] in ("xyz", "wms", "sheets", "cog", "arcgis", "geotiffs"), name
        if cfg["kind"] in ("xyz", "wms", "arcgis"):
            assert "url" in cfg, name
        if cfg["kind"] == "arcgis":
            assert {"crs", "level", "tile_px", "origin", "resolution"} <= set(cfg), name
        if cfg["kind"] == "geotiffs":
            assert cfg["crs"] == "EPSG:31700" and cfg["downloads"], name
    assert WORLD_M > 0


def test_failed_request_does_not_leak_the_personal_key(monkeypatch):
    import requests

    from natix_reality.aerial import fetch

    class Failing:
        def get(self, url, timeout):
            raise requests.RequestException("down")

    monkeypatch.setattr(fetch.time, "sleep", lambda s: None)
    with pytest.raises(RuntimeError) as error:
        fetch.get_tile(Failing(), fetch.Limiter(1000), "https://host/wms?a=1&authKey=SECRET123&b=2", tries=2)
    assert "SECRET123" not in str(error.value) and "authKey=***" in str(error.value)


def test_geotiff_zips_are_downloaded_and_unpacked_once(tmp_path):
    import functools
    import http.server
    import threading
    import zipfile

    import requests

    from natix_reality.aerial import geotiffs

    served = tmp_path / "www"
    served.mkdir()
    with zipfile.ZipFile(served / "part1.zip", "w") as zf:
        zf.writestr("sub/a.tif", b"tiff 1")
    with zipfile.ZipFile(served / "part2.zip", "w") as zf:
        zf.writestr("b.tif", b"tiff 2")
    requests_seen = []

    class Handler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args):
            requests_seen.append(self.path)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Handler, directory=str(served)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}"
        cfg = {"downloads": [f"{base}/part1.zip", f"{base}/part2.zip"]}
        cache = tmp_path / "cache"
        geotiffs.ensure_downloaded(cache, "ro", cfg, requests.Session())
        directory = cache / "_sheets" / "ro"
        assert (directory / "sub" / "a.tif").read_bytes() == b"tiff 1" and (directory / "b.tif").exists()
        assert not (directory / "part1.zip").exists() and not list(directory.glob("*.part"))   # zips are removed
        before = len(requests_seen)
        geotiffs.ensure_downloaded(cache, "ro", cfg, requests.Session())
        assert len(requests_seen) == before                        # nothing is downloaded a second time
    finally:
        server.shutdown()


def test_declared_coordinate_system_of_geotiffs_can_be_overridden(tmp_path):
    """Files that declare a wrong coordinate system are placed correctly with the override (Romania)."""
    rasterio = pytest.importorskip("rasterio")
    from pyproj import Transformer
    from rasterio.transform import from_origin

    from natix_reality.aerial import cog

    z = 18
    lon, lat = 26.1, 44.43                                          # Bucharest
    x31700, y31700 = Transformer.from_crs("EPSG:4326", "EPSG:31700", always_xy=True).transform(lon, lat)
    size = 400                                                      # 1.5 m pixels, a 600 m square around the point
    path = tmp_path / "ro.tif"
    with rasterio.open(path, "w", driver="GTiff", height=size, width=size, count=3, dtype="uint8",
                       crs="EPSG:4326", transform=from_origin(x31700 - 300, y31700 + 300, 1.5, 1.5)) as dst:
        dst.write(np.full((3, size, size), 200, np.uint8))         # declared as degrees: wrong on purpose
    n = 2 ** z
    x = int((lon + 180) / 360 * n)
    y = int((1 - np.arcsinh(np.tan(np.radians(lat))) / np.pi) / 2 * n)
    assert cog.paint_tiles(z, [(x, y)], [path])[(x, y)] is None   # without the override there is no imagery here
    assert cog.paint_tiles(z, [(x, y)], [path], src_crs="EPSG:31700")[(x, y)] is not None
