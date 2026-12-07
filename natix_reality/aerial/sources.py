"""Open orthophoto sources and the region each one serves.

The aerial image of a segment is cut from national and regional open-data orthophotos. This module lists the sources by
region, with their licence and credit line (see LICENSES.md). Resolution and acquisition date differ between sources;
the tiles of every source are cached at web-mercator zoom ZOOM = 18 (0.60 m/px at the equator, about 0.4 m/px in
Switzerland), next to the 0.5 m/px of the crops.

Source kinds (`kind`):
  "xyz"      plain {z}/{x}/{y} tile URL (a WMTS KVP URL with {z}/{x}/{y} placeholders works too)
  "wms"      WMS GetMap of the tile's web-mercator bounding box, 256 px
  "sheets"   bulk GeoTIFF sheets listed in a WFS index, downloaded once (sheets.py)
  "cog"      cloud-optimised GeoTIFFs found through a STAC API, read with rasterio (cog.py)
  "arcgis"   ArcGIS tile cache with its own grid and coordinate system, resampled onto the web-mercator grid (native.py)
  "geotiffs" bulk GeoTIFFs that the user downloads once into <cache>/_sheets/<source>/ (geotiffs.py)

Optional fields:
  `poly`       Geofabrik path of the area a source serves, e.g. one German state
  `bbox`       (west, south, east, north) of the area a partial source (one city or province) serves
  `crop_left`  (wms only) the service burns a text strip into the left edge of every image; the tile is requested with
               that many extra columns on the left, which are cut off again
  `crs`        (wms) the service is asked in this coordinate system instead of web mercator and the answer is
               resampled onto the tile grid (native.py); (geotiffs) the coordinate system of the files, overriding
               the one they declare
  `key_env`    (wms) name of the environment variable that holds the personal access key of the service; the URL
               has an {authkey} placeholder. Without the variable the source is skipped
  `year`, `gsd_m`, `note`  acquisition year, effective resolution and remarks

A region lists its sources in priority order (the order of SOURCES). A source without `poly` and `bbox` is tried for
every tile of its region; a tile comes from the first source that has it.
"""
import os
import urllib.request
from pathlib import Path

import numpy as np

from natix_reality.aerial.tiles import WORLD_M

ZOOM = 18
GEOFABRIK = "https://download.geofabrik.de"


def wms(base, layer, fmt="image/jpeg", ver="1.3.0", pad=0, crs="EPSG:3857", extra=""):
    """GetMap URL template for a 256 px tile; pad > 0 asks for `pad` extra columns on the left (see `crop_left`).

    tile_url (or native.py, for a native `crs`) fills in {bbox}, the request size {width} x {height} and {authkey}."""
    crs_param = "CRS" if ver == "1.3.0" else "SRS"
    size = "WIDTH={width}&HEIGHT={height}" if crs != "EPSG:3857" else f"WIDTH={256 + pad}&HEIGHT=256"
    return (f"{base}?SERVICE=WMS&VERSION={ver}&REQUEST=GetMap&LAYERS={layer}&STYLES=&{crs_param}={crs}&BBOX={{bbox}}"
            f"&{size}&FORMAT={fmt}{extra}")


SOURCES = {
    "swisstopo": dict(
        kind="xyz", regions=["Switzerland", "Liechtenstein"], license="swisstopo OGD",
        url="https://wmts.geo.admin.ch/1.0.0/ch.swisstopo.swissimage/default/current/3857/{z}/{x}/{y}.jpeg"),
    "basemap_at": dict(
        kind="xyz", regions=["Austria"], license="CC BY 4.0",
        url="https://mapsneu.wien.gv.at/basemap/bmaporthofoto30cm/normal/google3857/{z}/{y}/{x}.jpeg"),
    "gsi": dict(
        kind="xyz", regions=["Japan"], license="Public Data License 1.0 (GSI)",
        url="https://cyberjapandata.gsi.go.jp/xyz/seamlessphoto/{z}/{x}/{y}.jpg"),
    "naip": dict(
        kind="cog", regions=["Puerto Rico"], prefixes=["United States_"], license="public domain",
        stac="https://planetarycomputer.microsoft.com/api/stac/v1/search", collection="naip", sas=True),
    "pdok_nl": dict(
        kind="xyz", regions=["Netherlands"], license="CC BY 4.0",
        url="https://service.pdok.nl/hwh/luchtfotorgb/wmts/v1_0/Actueel_orthoHR/EPSG:3857/{z}/{x}/{y}.jpeg"),
    "ign_fr": dict(
        kind="xyz", regions=["France"], license="Licence Ouverte 2.0",
        url="https://data.geopf.fr/wmts?SERVICE=WMTS&REQUEST=GetTile&VERSION=1.0.0&LAYER=ORTHOIMAGERY.ORTHOPHOTOS"
            "&STYLE=normal&TILEMATRIXSET=PM&TILEMATRIX={z}&TILEROW={y}&TILECOL={x}&FORMAT=image/jpeg"),
    "pnoa_es": dict(
        kind="xyz", regions=["Spain"], license="CC BY 4.0",
        url="https://www.ign.es/wmts/pnoa-ma?service=WMTS&request=GetTile&version=1.0.0&layer=OI.OrthoimageCoverage"
            "&style=default&tilematrixset=GoogleMapsCompatible&tilematrix={z}&tilerow={y}&tilecol={x}"
            "&format=image/jpeg"),
    "flanders": dict(
        kind="xyz", regions=["Belgium"], license="Flemish open-data licence (Modellicentie gratis hergebruik), "
                                                 "attribution required",
        url="https://geo.api.vlaanderen.be/OMW/wmts?SERVICE=WMTS&REQUEST=GetTile&VERSION=1.0.0&LAYER=omwrgb25vl&STYLE="
            "&TILEMATRIXSET=GoogleMapsVL&TILEMATRIX={z}&TILEROW={y}&TILECOL={x}&FORMAT=image/png"),
    "cuzk_cz": dict(
        kind="wms", regions=["Czech Republic"], license="CC BY 4.0",
        url=wms("https://ags.cuzk.gov.cz/arcgis1/services/ORTOFOTO/MapServer/WMSServer", "0")),
    "gurs_si": dict(
        kind="wms", regions=["Slovenia"], license="CC BY 4.0",
        url=wms("https://storitve.eprostor.gov.si/ows-pub-wms/SI.GURS.ZPDZ/ows", "DOF5")),
    "gugik_pl": dict(
        kind="sheets", regions=["Poland"],
        license="GUGiK: free for any purpose (no named licence), attribution required; WMS/WMTS forbid harvesting"),
    "dgt_pt": dict(
        kind="wms", regions=["Portugal"], license="CC BY 4.0",
        url=wms("https://cartografia.dgterritorio.gov.pt/wms/ortos2025", "Ortos2025-RGB")),
    "ontario": dict(
        kind="xyz", regions=["Canada"], poly="north-america/canada/ontario", license="OGL-Ontario",
        url="https://ws.lioservices.lrc.gov.on.ca/arcgis2/rest/services/LIO_Imagery/Ontario_Imagery_Web_Map_Service/"
            "MapServer/tile/{z}/{y}/{x}"),
    "quebec": dict(
        kind="wms", regions=["Canada"], poly="north-america/canada/quebec",
        license="CC BY 4.0 (partner imagery excluded)",
        url=wms("https://servicesmatriciels.mern.gouv.qc.ca/erdas-iws/ogc/wms/"
                "Imagerie_Aeroportee_Forestiere_Historique",
                "Inventaire_Ecoforestier_2018_2018_Inv_Ecofor_20cm_RVB")),
    # Germany: one WMS per federal state (the national service of the BKG is not reachable for automated access)
    "de_he": dict(
        kind="wms", regions=["Germany"], poly="europe/germany/hessen", license="dl-de/zero-2-0",
        url=wms("https://inspire-hessen.de/raster/dop20/ows", "he_dop20", "image/png")),
    "de_nw": dict(
        kind="wms", regions=["Germany"], poly="europe/germany/nordrhein-westfalen", license="dl-de/zero-2-0",
        url=wms("https://www.wms.nrw.de/geobasis/wms_nw_dop", "nw_dop_rgb")),
    "de_by": dict(
        kind="wms", regions=["Germany"], poly="europe/germany/bayern", license="CC BY 4.0",
        url=wms("https://geoservices.bayern.de/od/wms/dop/v1/dop20", "by_dop20c")),
    "de_be": dict(
        kind="wms", regions=["Germany"], poly="europe/germany/berlin", license="dl-de/zero-2-0",
        url=wms("https://gdi.berlin.de/services/wms/dop_2025_fruehjahr", "dop_2025")),
    "de_bb": dict(
        kind="wms", regions=["Germany"], poly="europe/germany/brandenburg", license="dl-de/by-2-0",
        url=wms("https://isk.geobasis-bb.de/mapproxy/dop20c/service/wms", "bebb_dop20c")),
    "de_st": dict(
        kind="wms", regions=["Germany"], poly="europe/germany/sachsen-anhalt", license="dl-de/by-2-0",
        url=wms("https://www.geodatenportal.sachsen-anhalt.de/wss/service/ST_LVermGeo_DOP_WMS_OpenData/guest",
                "lsa_lvermgeo_dop20_2")),
    "de_sn": dict(
        kind="wms", regions=["Germany"], poly="europe/germany/sachsen", license="Sachsen terms (free)",
        url=wms("https://geodienste.sachsen.de/wms_geosn_dop-rgb/guest", "sn_dop_020")),
    "de_th": dict(
        kind="wms", regions=["Germany"], poly="europe/germany/thueringen", license="CC BY 4.0",
        url=wms("https://www.geoproxy.geoportal-th.de/geoproxy/services/DOP20", "th_dop")),
    "de_mv": dict(
        kind="wms", regions=["Germany"], poly="europe/germany/mecklenburg-vorpommern",
        license="open, credit GeoBasis-DE/M-V",
        url=wms("https://www.geodaten-mv.de/dienste/adv_dop", "mv_dop")),
    "de_sh": dict(
        kind="wms", regions=["Germany"], poly="europe/germany/schleswig-holstein", license="CC BY 4.0",
        url=wms("https://dienste.gdi-sh.de/WMS_SH_DOP20col_OpenGBD", "sh_dop20_rgb")),
    "de_sl": dict(
        kind="wms", regions=["Germany"], poly="europe/germany/saarland", license="no limitations (check)",
        url=wms("https://geoportal.saarland.de/freewms/dop2023", "sl_dop20_rgb")),
    # Bremen lies inside Geofabrik's Niedersachsen polygon: de_hb comes before de_ni
    "de_hb": dict(
        kind="wms", regions=["Germany"], poly="europe/germany/bremen", license="CC BY",
        url=wms("https://geodienste.bremen.de/wms_dop20_2023", "DOP20_2023_HB")),
    "de_ni": dict(
        kind="cog", regions=["Germany"], poly="europe/germany/niedersachsen", license="CC BY 4.0 (credit LGLN)",
        method="GET", stac="https://dop.stac.lgln.niedersachsen.de/search", collection="DOP", asset="dop20_rgb"),
    "de_bw": dict(
        kind="xyz", regions=["Germany"], poly="europe/germany/baden-wuerttemberg", license="dl-de/by-2-0",
        url="https://owsproxy.lgl-bw.de/owsproxy/ows/WMTS_LGL-BW_ATKIS_DOP_20_C?SERVICE=WMTS&REQUEST=GetTile"
            "&VERSION=1.0.0&LAYER=DOP_20_C&STYLE=default&TILEMATRIXSET=GoogleMapsCompatible&TILEMATRIX=GoogleMapsCompatible:{z}"
            "&TILEROW={y}&TILECOL={x}&FORMAT=image/jpeg"),
    "de_rp": dict(
        kind="wms", regions=["Germany"], poly="europe/germany/rheinland-pfalz",
        license="dl-de/by-2-0 (confirm: DOP20 was paid until recently)",
        url=wms("https://geo4.service24.rlp.de/wms/rp_dop20.fcgi", "rp_dop20")),
    # partial sources: a city / province only
    "hsy_fi": dict(
        kind="wms", regions=["Finland"], bbox=(24.5, 60.05, 25.35, 60.5),
        license="CC BY 4.0 (credit municipalities/HSY/HSL/Finnish Defence Forces)",
        url=wms("https://kartta.hsy.fi/geoserver/wms", "taustakartat_ja_aluejaot:Ortoilmakuva_2023", ver="1.1.1")),
    # national NLS orthophotos through a keyless mirror (the official WMTS needs an API key); listed after HSY so
    # that the Helsinki region keeps the 25 cm layer
    "nls_fi": dict(
        kind="wms", regions=["Finland"],
        license="CC BY 4.0 (NLS open data; the mirror states no terms of its own)",
        url=wms("https://tiles.kartat.kapsi.fi/ortokuva", "ortokuva")),
    "bolzano": dict(
        kind="wms", regions=["Italy"], bbox=(10.35, 46.2, 12.5, 47.1), license="CC BY 4.0",
        url=wms("https://geoservices.buergernetz.bz.it/mapproxy/p_bz-Orthoimagery/ows", "Aerial-2020-RGB")),
    "toscana": dict(
        kind="wms", regions=["Italy"], bbox=(9.7, 42.3, 12.4, 44.5), crop_left=24, license="CC BY 4.0 (RNDT record)",
        url=wms("https://www502.regione.toscana.it/ows_ofc/com.rt.wms.RTmap/wms?map=owsofc_rt&", "rt_ofc.5k23.32bit",
                pad=24)),
    # Italy: further regional flights (AGEA flights 2022-2024 are CC BY 4.0); `bbox` limits the requests to the region
    "it_trento_pat2015": dict(
        kind="wms", regions=["Italy"], bbox=(10.4, 45.65, 11.95, 46.55), year=2015, gsd_m=0.20,
        license="CC BY 4.0 (PAT metadata record)",
        url=wms("https://siat.provincia.tn.it/geoserver/stem/ecw-rgb-2015/wms", "ecw-rgb-2015", ver="1.1.1")),
    "it_veneto_agea2024": dict(
        kind="wms", regions=["Italy"], bbox=(10.6, 44.75, 13.15, 46.7), year=2024, gsd_m=0.20,
        license="AGEA CC BY 4.0 (regional WMS copy)", crs="EPSG:32632",
        url=wms("https://idt2-geoserver.regione.veneto.it/geoserver/ows", "rv:ortofoto_agea_2024", ver="1.1.1",
                crs="EPSG:32632")),
    "it_emiliaromagna_agea2023": dict(
        kind="wms", regions=["Italy"], bbox=(9.15, 43.7, 12.85, 45.15), year=2023, gsd_m=0.20,
        license="AGEA CC BY 4.0 (regional WMS copy)",
        url=wms("https://servizigis.regione.emilia-romagna.it/wms/agea2023_rgb", "Agea2023_RGB", ver="1.1.1")),
    "it_lazio_agea2023": dict(
        kind="wms", regions=["Italy"], bbox=(11.4, 40.75, 14.05, 42.85), year=2023, gsd_m=0.20,
        license="AGEA CC BY 4.0 (regional WMS copy)",
        url=wms("https://geoportale.regione.lazio.it/geoserver/ows", "geonode:2023_AGEA_25833_COG", ver="1.1.1")),
    # Croatia: the DGU services need a personal key (free registration at geoportal.dgu.hr); 2024 covers part of the
    # country, 2023 fills the rest
    "hr_dgu2024": dict(
        kind="wms", regions=["Croatia"], year=2024, gsd_m=0.50, key_env="DGU_AUTHKEY",
        license="Otvorena dozvola (DGU registered WMS)",
        url=wms("https://geoportal.dgu.hr/services/auth/inspire/orthophoto_2024/wms", "OI.OrthoimageCoverage",
                ver="1.1.1", extra="&authKey={authkey}")),
    "hr_dgu2023": dict(
        kind="wms", regions=["Croatia"], year=2023, gsd_m=0.50, key_env="DGU_AUTHKEY",
        license="Otvorena dozvola (DGU registered WMS)",
        url=wms("https://geoportal.dgu.hr/services/auth/inspire/orthophoto_2023/wms", "OI.OrthoimageCoverage",
                ver="1.1.1", extra="&authKey={authkey}")),
    # Latvia: the open cache stops at cycle 3 (2007-2008): 1.32 m/px, 512 px tiles in LKS-92 (EPSG:3059), so the crops
    # (0.5 m/px) are upsampled and blurry
    "lv_lgia": dict(
        kind="arcgis", regions=["Latvia"], year="cycle 3", gsd_m=1.32, license="CC BY 4.0 (LGIA open data)",
        url="https://wms.lgia.gov.lv/open/rest/services/OPEN_DATA/Ortofoto3_rgb/MapServer/tile/{level}/{row}/{col}",
        crs="EPSG:3059", level=9, tile_px=512, origin=(-5120900.0, 3998100.0), resolution=1.3229193125052918),
    # Romania: bulk GeoTIFFs (10 x 10 km cells, 1.5 m/px, EPSG:31700) from data.gov.ro, to be downloaded by hand
    # (two zips, 10.9 GB and 9.0 GB) and unpacked into <tile cache>/_sheets/ro_mapn2020/. The files declare the
    # outdated datum EPSG:4317, which is about 120 m off, hence the override of their coordinate system
    "ro_mapn2020": dict(
        kind="geotiffs", regions=["Romania"], year="2017-2020", gsd_m=1.5, crs="EPSG:31700",
        license="CC BY 4.0 (data.gov.ro record, MApN / AIGA)",
        downloads=["https://data.gov.ro/dataset/57bdbd9b-ad5f-419c-bdb1-63f3bf7687ac/resource/"
                   "d8c0aed4-dfeb-416d-9b2e-be2551a31822/download/ortofoto_part1-13_52-50_70.zip",
                   "https://data.gov.ro/dataset/57bdbd9b-ad5f-419c-bdb1-63f3bf7687ac/resource/"
                   "8ead172b-08c1-40bf-8fea-44d81f957cb4/download/ortofoto_part2-51_25-87_43.zip"],
        note="data.gov.ro 'Ortoimagini scara 1:5000 pentru teritoriul Romaniei'; native 1.5 m, so the 0.5 m/px "
             "crops are ~3x upsampled (blurry)"),
}


# credit line per source, for the attribution of the released images (the index of every image lists its sources)
ATTRIBUTION = {
    "swisstopo": "(c) swisstopo",
    "basemap_at": "basemap.at",
    "gsi": "Source: GSI website (Geospatial Information Authority of Japan); edited",
    "naip": "USDA NAIP",
    "pdok_nl": "PDOK / Kadaster / Beeldmateriaal NL",
    "ign_fr": "IGN",
    "pnoa_es": "PNOA (c) Instituto Geografico Nacional de Espana, CC BY 4.0 scne.es",
    "flanders": "Digitaal Vlaanderen",
    "cuzk_cz": "CUZK",
    "gurs_si": "GURS (Geodetska uprava Republike Slovenije)",
    "gugik_pl": "GUGiK",
    "dgt_pt": "DGT (Direcao-Geral do Territorio)",
    "ontario": "Ontario Ministry of Natural Resources / LIO (OGL-Ontario)",
    "quebec": "Gouvernement du Quebec (MRNF)",
    "de_he": "HVBG",
    "de_nw": "Geobasis NRW",
    "de_by": "Bayerische Vermessungsverwaltung",
    "de_be": "Geoportal Berlin",
    "de_bb": "GeoBasis-DE/LGB",
    "de_st": "GeoBasis-DE/LVermGeo ST",
    "de_sn": "GeoSN",
    "de_th": "GDI-Th",
    "de_mv": "GeoBasis-DE/M-V",
    "de_sh": "GeoBasis-DE/LVermGeo SH (GDI-SH)",
    "de_sl": "LVGL Saarland",
    "de_hb": "GeoInformation Bremen",
    "de_ni": "Quelle: LGLN",
    "de_bw": "LGL-BW, dl-de/by-2-0",
    "de_rp": "GeoBasis-DE / LVermGeoRP, dl-de/by-2-0",
    "hsy_fi": "Municipalities of the area, HSY, HSL, Finnish Defence Forces 2023",
    "nls_fi": "Contains data from the National Land Survey of Finland Orthophotos, CC BY 4.0",
    "bolzano": "Provincia Autonoma di Bolzano - Alto Adige",
    "toscana": "Regione Toscana",
    "it_trento_pat2015": "Provincia autonoma di Trento",
    "it_veneto_agea2024": "AGEA / Regione del Veneto",
    "it_emiliaromagna_agea2023": "AGEA / Regione Emilia-Romagna",
    "it_lazio_agea2023": "AGEA / Regione Lazio",
    "hr_dgu2024": "Drzavna geodetska uprava (DGU)",
    "hr_dgu2023": "Drzavna geodetska uprava (DGU)",
    "lv_lgia": "LGIA (Latvijas Geotelpiskas informacijas agentura)",
    "ro_mapn2020": "Ministerul Apararii Nationale / Agentia de Informatii Geospatiale a Apararii (AIGA), data.gov.ro, "
                   "CC BY 4.0",
}


def sources_of(region: str) -> list[str]:
    """Names of the sources of a region, in priority order."""
    return [n for n, s in SOURCES.items()
            if region in s["regions"] or any(region.startswith(p) for p in s.get("prefixes", ()))]


def access_key(cfg: dict) -> str:
    """The personal access key of a source (`key_env`), or "" if the source needs none."""
    return os.environ[cfg["key_env"]] if cfg.get("key_env") else ""


def is_available(cfg: dict) -> bool:
    """False if the source needs a personal access key that is not set in the environment."""
    return not cfg.get("key_env") or bool(os.environ.get(cfg["key_env"]))


def tile_url(source: str, z: int, x: int, y: int) -> str:
    """Request URL of tile (x, y) at zoom z of an "xyz" or "wms" source in web mercator."""
    s = SOURCES[source]
    assert s["kind"] in ("xyz", "wms") and not s.get("crs"), f"{source}: no per-tile url"
    if s["kind"] == "xyz":
        return s["url"].format(z=z, x=x, y=y)
    side = WORLD_M / 2 ** z
    x0, y1 = -WORLD_M / 2 + x * side, WORLD_M / 2 - y * side
    x0 -= s.get("crop_left", 0) * side / 256                # extra columns on the left
    return s["url"].format(bbox=f"{x0},{y1 - side},{x0 + side},{y1}", authkey=access_key(s))


def _parse_poly(txt):
    """Shapely geometry of a Geofabrik .poly file (outer rings minus the holes marked with '!')."""
    import shapely
    lines, outers, holes, i = [ln.strip() for ln in txt.splitlines()], [], [], 1
    while i < len(lines):
        head, i, ring = lines[i], i + 1, []
        if not head or head == "END":
            continue
        while i < len(lines) and lines[i] != "END":
            if lines[i]:
                ring.append(tuple(float(v) for v in lines[i].split()[:2]))
            i += 1
        i += 1
        if len(ring) >= 4:
            (holes if head.startswith("!") else outers).append(shapely.Polygon(ring))
    geom = shapely.unary_union(outers)
    return geom.difference(shapely.unary_union(holes)) if holes else geom


def load_poly(cache, path):
    """Geofabrik boundary of `path`, downloaded once into <cache>/_poly/."""
    import shapely
    f = Path(cache) / "_poly" / (path.replace("/", "__") + ".wkt")
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        txt = urllib.request.urlopen(f"{GEOFABRIK}/{path}.poly", timeout=120).read().decode()
        f.write_text(shapely.simplify(_parse_poly(txt), 0.001).wkt)
    return shapely.from_wkt(f.read_text())


def tiles_in_source(cache, source, lon, lat):
    """Boolean mask: which points (tile centres) the source may serve (inside its `bbox` and `poly`, if it has them)."""
    import shapely
    cfg = SOURCES[source]
    m = np.ones(len(lon), bool)
    if "bbox" in cfg:
        w, s, e, n = cfg["bbox"]
        m &= (lon >= w) & (lon <= e) & (lat >= s) & (lat <= n)
    if cfg.get("poly"):
        m &= shapely.contains_xy(load_poly(cache, cfg["poly"]), lon, lat)
    return m
