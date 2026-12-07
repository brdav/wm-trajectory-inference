# Aerial imagery: sources and licences (NOT legally reviewed)

The aerial image of a segment is cut from national and regional open-data orthophotos. This note lists the sources by
country or region with their licences. Resolution and acquisition date differ between sources (see the notes column and
`year` / `gsd_m` in `sources.py`). A segment gets no aerial image where its region has no open source; each image
records the sources that contributed pixels, so that the credit lines can be attached.

Licence names below come from service capabilities, catalogue pages and web searches, **not** from the official licence
texts, and were not checked by a lawyer; re-check each source before relying on it. Commercial and TOS-restricted imagery
(Google, Bing, Mapbox, Esri World Imagery) is deliberately not used. The crops are derived from the imagery (resampled,
rotated), so the attribution and share-alike terms of each source probably still apply to them. The dataset is for
non-commercial research use; that is compatible with all the CC BY / CC0 / OGL / dl-de sources below. Sources with terms
that are unnamed (Poland, Flanders, Sachsen) are used with attribution. GDPR: the high-resolution crops can show
identifiable people and vehicles, which is a separate question from the copyright licence.

Code: `sources.py` (region -> source), `fetch.py` (download into the tile cache; `native.py` for services in another
coordinate system, `geotiffs.py` for the bulk download), `render.py` and `run.py` (crops and the image zips).

## Used (listed in sources.py)

| Region | Source | Licence (as found) | Attribution | Notes |
|---|---|---|---|---|
| Switzerland | swisstopo SWISSIMAGE (WMTS) | swisstopo open government data | "(c) swisstopo" | 10 cm |
| Austria | basemap.at orthophoto 30 cm | CC BY 4.0 | basemap.at | |
| Japan | GSI seamless photo | Public Data License 1.0 (GSI terms of use) | "Source: GSI website (URL)"; for edited content add a statement that it was edited, and do not suggest GSI made it | |
| USA, Puerto Rico | USDA NAIP via Microsoft Planetary Computer | public domain (data.gov record, USGS EROS); a USDA credit is requested, not required | USDA NAIP (FPAC Business Center, Geospatial Enterprise Operations; formerly FSA) | 0.3-1 m; read as COGs; NAIP is a USDA product, not USGS |
| Netherlands | PDOK Luchtfoto Actueel_orthoHR | CC BY 4.0 (Kadaster record on data.overheid.nl; not CC0) | PDOK / Kadaster / Beeldmateriaal NL | 8 cm |
| France | IGN Geoplateforme ORTHOIMAGERY.ORTHOPHOTOS | Licence Ouverte 2.0 (IGN terms) | IGN | capabilities only link to cartes.gouv.fr CGU |
| Spain | PNOA-ma, IGN/CNIG | CC BY 4.0 "scne.es" | required | 25-50 cm |
| Belgium (Flanders) | Digitaal Vlaanderen OMW omwrgb25vl | Flemish open-data licence ("Modellicentie voor gratis hergebruik" / "Open Data License Vlaanderen" in the metadata records; the version, e.g. v1.2, is not stated there) | "Bron: Digitaal Vlaanderen" (some vintages: "Bron: Luchtopnamen Digitaal Vlaanderen") | |
| Czech Republic | CUZK Ortofoto CR (WMS) | CC BY 4.0 since 2023-07-01 (aerial survey images and archive material excluded) | required | |
| Slovenia | GURS DOF5 (WMS) | CC BY 4.0 per eprostor metadata | required | |
| Germany (other states) | per-Bundesland WMS, see sources.py `de_*` | Hessen, NRW: dl-de/zero-2-0; Bayern, Thueringen, Schleswig-Holstein: CC BY 4.0; Brandenburg: dl-de/by-2-0; Sachsen, MV, Saarland, Bremen: free / open with credit (not read in detail) | per state | states without a verified open endpoint are not covered |
| Niedersachsen | LGLN DOP20 RGB, STAC of COGs (`de_ni`) | CC-BY-4.0 declared in the STAC collection; credit "Quelle: LGLN" + year | per terms | 20 cm |
| Baden-Wuerttemberg | LGL-BW ATKIS DOP 20 WMTS (`de_bw`) | dl-de/by-2-0 ("Open Data Lizenz") | LGL-BW (year), dl-de/by-2-0 | 20 cm |
| Rheinland-Pfalz | LVermGeoRP DOP20 WMS (`de_rp`) | dl-de/by-2-0 per capabilities/Geoshop; a 2024 news page still called DOP20 paid, so confirm with LVermGeoRP | GeoBasis-DE / LVermGeoRP (year) | 20 cm |
| Finland (Helsinki region only) | HSY Ortoilmakuva 2023 WMS (`hsy_fi`) | CC-BY-4.0 (hri.fi); credit "Municipalities of the area, HSY, HSL, Finnish Defence Forces 2023" | required | 25 cm open version |
| Finland (rest) | NLS orthophotos via Kapsi's keyless WMS mirror `tiles.kartat.kapsi.fi/ortokuva` (`nls_fi`) | CC BY 4.0 (NLS open data); the Kapsi mirror states no terms of its own (`AccessConstraints: none`) | "Contains data from the National Land Survey of Finland Orthophotos, CC BY 4.0" | 0.25-0.5 m; community-run server, fetched at a low rate. The official NLS WMTS needs a free API key |
| Italy (South Tyrol only) | Provincia di Bolzano orthophoto 2020 WMS (`bolzano`) | CC BY 4.0 (INSPIRE/geoportal records) | required | 20 cm |
| Italy (Toscana) | Regione Toscana GEOscopio OFC Ortofoto 2023 WMS (`toscana`) | CC BY 4.0 per the RNDT record; the service page itself names no licence | required | 20 cm; the service burns a text strip into each image's left edge, cropped off by requesting extra columns |
| Latvia | LGIA orthophoto cycle 3 (2007-2008), open ArcGIS tile cache (`lv_lgia`) | CC BY 4.0 (LGIA open-data licence; "LGIA open data" is not a separate licence) | LGIA, name the licence | the product is 0.5 m/px (the service has levels down to 0.53 and 0.26 m/px); the cache level used is 1.32 m/px, resampled onto the tile grid, so the crops are blurry |
| Croatia | DGU orthophoto 2023 and 2024, registered WMS (`hr_dgu2024`, `hr_dgu2023`); needs a personal key from a free account at the DGU geoportal, set as `DGU_AUTHKEY` | Otvorena dozvola (Croatian open licence) | Drzavna geodetska uprava (DGU) | 50 cm; the key is personal and must not be shared; 2024 covers part of the country, 2023 fills the rest; without the key the public endpoint has a burned-in watermark |
| Romania | MApN / AIGA "Ortoimagini scara 1:5000 pentru teritoriul Romaniei" (data.gov.ro, bulk download; `ro_mapn2020`) | CC BY 4.0 (`license_id` CC-BY-4.0 in the data.gov.ro CKAN record; flagged as an EU high value dataset) | Ministerul Apararii Nationale / AIGA, data.gov.ro | captured 2017-2020, **native 1.5 m/px** (10x10 km GeoTIFF tiles, EPSG:31700), so the 0.5 m/px crops are ~3x upsampled and blurry; `gsd_m` in `sources.py` records the effective resolution |
| Portugal | DGT Ortofotos 25 cm 2025 (WMS `ortos2025`) | CC BY 4.0 (dados.gov.pt record "Ortofotos 25 cm - Portugal Continental - 2025", publisher DGT) | credit DGT as owner | flown 2025-03-29 to 2025-07-26; other DGT vintages show "notspecified": not used; Madeira/Azores not covered |
| Poland | GUGiK Geoportal ortofotomapa, bulk GeoTIFF sheets (25 cm RGB; `sheets.py`) | "free of charge, any purpose" (no named licence) | state the source (GUGiK) | the WMS/WMTS metadata excludes automated harvesting, so only the bulk download is used |
| Berlin | FIS-Broker / gdi.berlin.de DOP 2025 | dl-de/zero-2-0 | | 20 cm, leaf-off |
| Sachsen-Anhalt | LVermGeo DOP20 OpenData WMS | dl-de/by-2-0 | GeoBasis-DE/LVermGeo ST | |
| Canada (Quebec) | MRNF Imagerie aeroportee forestiere historique, layer Inventaire_Ecoforestier_2018 20 cm | CC BY 4.0 per Donnees Quebec; partnership imagery excluded | required | 2018 layer covers Monteregie/Montreal/Estrie/Laurentides only |
| Canada (Ontario) | Ontario Imagery Web Map Service (LIO) | OGL-Ontario (the collections used are OGL-Ontario; in general only collections where Ontario owns the IP are open, and some, e.g. SCOOP 2013 before its release, are not) | per OGL | |
| Italy (AGEA 2023-24: Veneto, Emilia-Romagna, Lazio) | `it_veneto_agea2024`, `it_emiliaromagna_agea2023`, `it_lazio_agea2023` (regional WMS) | CC BY 4.0. Basis: AGEA's GeoPortal adopted CC BY 4.0 for data and services (reported by trade press; see <https://geoportale.agea.gov.it/legal-notes>). The regional pages (Emilia-Romagna "restricted use", Veneto "all rights reserved") may still carry the older wording | AGEA / Regione, name the licence | 20 cm |
| Italy (Trento) | `it_trento_pat2015`, PAT orthophoto 2015 (WMS) | CC BY 4.0 per the geodati.gov.it metadata record (which also lists "Copyright" as a use constraint; the provincial "licenza d'uso" PDF was not read) | Provincia autonoma di Trento | 20 cm |

## Found but NOT used

| Region | Source | Why not |
|---|---|---|
| Sweden | Lantmaeteriet Ortofoto Nedladdning (STAC, CC-BY-4.0) | Downloads need free Geotorget credentials. Lantmaeteriet treats its orthophotos as personal data. |
| Finland | NLS official WMTS | Needs a free API key; the Kapsi mirror (see Used) is used instead. |
| Italy | PCN/MASE AGEA 2012 WMS (50 cm) | No licence stated; reportedly excluded from the open licence. Regional open data only for parts of Toscana (on request), Emilia-Romagna flood layers, Marche (B/W). Lombardia/Veneto/Piemonte are AGEA-derived and restricted. AGEA national portal: licence unclear, per-request download. |
| Canada (Vancouver, Winnipeg) | Data for Canada PMTiles of the cities' open orthophotos (7.5 cm; community repackager, v0.1.0-beta), Metro Vancouver 2025 MrSID zips | City open-data licences (OGL-Vancouver, Winnipeg Open Data Licence), repackaging terms and exact licence unverified; would need a PMTiles reader or a MrSID decoder |
| Italy (Lombardia, Veneto, Emilia-Romagna AGEA 2020) | regional WMS of AGEA orthophotos | Not open. Lombardia: "copyright AGEA, licence of use granted to Regione Lombardia" (RNDT), institutional use; Veneto: terms forbid any reproduction ("solo per la visualizzazione"); Emilia-Romagna AGEA 2020: "utilizzo ristretto". Not used. With AGEA's GeoPortal under CC BY 4.0, the AGEA flights could be fetched from the GeoPortal directly. |
| Italy (Lazio) | Geoportale Lazio Ortofoto AGEA 2023 WMS | not used directly; Lazio AGEA 2023 comes through `it_lazio_agea2023` (see Used) |
| Italy (Emilia-Romagna 2022) | RER 2022 WMS, CC BY 4.0 | covers only a patch around Imola; not added |
| Italy (national, AGEA) | GeoPortale AGEA, ~20 cm RGB GeoTIFF | The portal's own legal notes (i18n file) say the downloadable RGB GeoTIFFs are available under CC BY 4.0, citing EU 2023/138; this contradicts the regional documents above, and the regional WMS copies are not covered. Downloads: hCaptcha + email OTP, max 20 tiles of ~1 GB per request, per-email/IP/daily caps; not automated. A bulk route would need written agreement from AGEA (sian@agea.gov.it), which would cover Lombardia/Veneto 2024. |
| Sweden (Goeteborg) | Goeteborg open WMS, CC0 25 cm | no segments lie in the city, so not used |
| Liechtenstein | LLV WMS | The WMS says "free for non-commercial use"; the OGD GeoTIFF download (CC BY) would be the way. 7.5 km2, not done. LLV's own open data is CC BY 4.0 with a mandatory source reference (opendata.li). swisstopo SWISSIMAGE (`li_swisstopo`) is used for Liechtenstein instead; swisstopo's OGD terms do not mention Liechtenstein, so whether they cover it is open. |
| Croatia | DGU WMS | Anonymous WMS images carry a large "GEOPORTAL" watermark. |
| Ireland, Greece, Hungary | national mapping agencies | No open licence or open access at the needed resolution found. |
| Bosnia and Herzegovina | | Nothing found (not searched in depth). |
| Iceland | LMI mapcache | Only EPSG:3057, unverified blank image, licence reported CC BY 4.0. |
| Puerto Rico | USACE San Juan 2013 S3 tiles, USGSImageryOnly | partial area / z16 only; NAIP covers PR instead. |

Segments whose region (or part of a region) has no open imagery get no aerial image.

## Not covered

Regions without a usable open source (Italy outside South Tyrol, Toscana, Trento and the AGEA regions, Sweden, Ireland,
Greece, Hungary, Iceland, Hamburg, Wallonia and Brussels, parts of Canada) get no aerial image. Not used because their
terms restrict use: Liechtenstein WMS (non-commercial), Wallonia, Italy PCN, Croatia's public WMS (watermark; the registered service is used, see above),
Lombardia/Veneto/Emilia-Romagna AGEA 2020 (see above).
