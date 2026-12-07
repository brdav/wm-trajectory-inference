# Aerial imagery: sources and licences

The aerial image of a segment is cut from the open-data orthophotos below (the same list as the table in the paper). A
segment gets no aerial image where its region has no source (Greece, Hungary, Iceland, Ireland, Sweden) or where the
crop is mostly outside the covered area. The index of every image lists the sources that contributed pixels, so that
the credit lines can be attached. `sources.py` defines the sources and the region each one serves.

The licences are those stated by the providers (service capabilities, catalogue records); they were not checked by a
lawyer, so check each one before redistributing images. The crops are derived from the imagery (resampled, rotated), so
the attribution terms of each source apply to them.

| Region | Source id | Provider and product | Licence | Credit line |
|---|---|---|---|---|
| Austria | `basemap_at` | basemap.at orthophoto, 30 cm | CC BY 4.0 | basemap.at |
| Belgium (Flanders) | `flanders` | Digitaal Vlaanderen, Orthofotomozaiek Vlaanderen (OMW) | Flemish open-data licence (free reuse) | Digitaal Vlaanderen |
| Canada (Ontario) | `ontario` | Land Information Ontario (LIO) imagery | OGL-Ontario | Ontario Ministry of Natural Resources / LIO (OGL-Ontario) |
| Canada (Quebec) | `quebec` | MRNF forest inventory imagery 2018, 20 cm | CC BY 4.0 (without partner imagery) | Gouvernement du Quebec (MRNF) |
| Croatia | `hr_dgu2024`, `hr_dgu2023` | DGU orthophotos 2024 and 2023, registered WMS | Otvorena dozvola (Croatian open licence) | Drzavna geodetska uprava (DGU) |
| Czechia | `cuzk_cz` | CUZK Ortofoto CR | CC BY 4.0 | CUZK |
| Finland (Helsinki region) | `hsy_fi` | HSY orthophoto 2023 | CC BY 4.0 | Municipalities of the area, HSY, HSL, Finnish Defence Forces 2023 |
| Finland | `nls_fi` | NLS orthophotos | CC BY 4.0 | Contains data from the National Land Survey of Finland Orthophotos, CC BY 4.0 |
| France | `ign_fr` | IGN, ORTHOIMAGERY.ORTHOPHOTOS | Licence Ouverte 2.0 | IGN |
| Germany: Baden-Wuerttemberg | `de_bw` | LGL-BW DOP20 | dl-de/by-2-0 | LGL-BW, dl-de/by-2-0 |
| Germany: Bayern | `de_by` | Bayerische Vermessungsverwaltung DOP20 | CC BY 4.0 | Bayerische Vermessungsverwaltung |
| Germany: Berlin | `de_be` | Geoportal Berlin DOP20 | dl-de/zero-2-0 | Geoportal Berlin |
| Germany: Brandenburg | `de_bb` | LGB DOP20 | dl-de/by-2-0 | GeoBasis-DE/LGB |
| Germany: Hessen | `de_he` | HVBG DOP20 | dl-de/zero-2-0 | HVBG |
| Germany: Niedersachsen | `de_ni` | LGLN DOP20 | CC BY 4.0 | Quelle: LGLN |
| Germany: Nordrhein-Westfalen | `de_nw` | Geobasis NRW DOP20 | dl-de/zero-2-0 | Geobasis NRW |
| Germany: Rheinland-Pfalz | `de_rp` | LVermGeoRP DOP20 | dl-de/by-2-0 | GeoBasis-DE / LVermGeoRP, dl-de/by-2-0 |
| Italy (South Tyrol) | `bolzano` | Provincia di Bolzano 2020 | CC BY 4.0 | Provincia Autonoma di Bolzano - Alto Adige |
| Italy (Toscana) | `toscana` | Regione Toscana 2023 | CC BY 4.0 | Regione Toscana |
| Italy (Trento) | `it_trento_pat2015` | Provincia di Trento 2015 | CC BY 4.0 | Provincia autonoma di Trento |
| Italy (Veneto) | `it_veneto_agea2024` | AGEA 2024 | CC BY 4.0 | AGEA / Regione del Veneto |
| Italy (Emilia-Romagna) | `it_emiliaromagna_agea2023` | AGEA 2023 | CC BY 4.0 | AGEA / Regione Emilia-Romagna |
| Italy (Lazio) | `it_lazio_agea2023` | AGEA 2023 | CC BY 4.0 | AGEA / Regione Lazio |
| Japan | `gsi` | GSI seamless photo | Public Data License 1.0 | Source: GSI website (Geospatial Information Authority of Japan); edited |
| Latvia | `lv_lgia` | LGIA orthophoto, cycle 3 (2007-2008) | CC BY 4.0 | LGIA (Latvijas Geotelpiskas informacijas agentura) |
| Netherlands | `pdok_nl` | PDOK, Luchtfoto Actueel_orthoHR | CC BY 4.0 | PDOK / Kadaster / Beeldmateriaal NL |
| Poland | `gugik_pl` | GUGiK orthophoto, 25 cm | Free for any purpose | GUGiK |
| Portugal | `dgt_pt` | DGT orthophotos 2025, 25 cm | CC BY 4.0 | DGT (Direcao-Geral do Territorio) |
| Romania | `ro_mapn2020` | MApN / AIGA orthophotos 2017-2020, 1.5 m | CC BY 4.0 | Ministerul Apararii Nationale / Agentia de Informatii Geospatiale a Apararii (AIGA), data.gov.ro, CC BY 4.0 |
| Slovenia | `gurs_si` | GURS, DOF5 | CC BY 4.0 | GURS (Geodetska uprava Republike Slovenije) |
| Spain | `pnoa_es` | PNOA-ma, IGN / CNIG, 25-50 cm | CC BY 4.0 | PNOA (c) Instituto Geografico Nacional de Espana, CC BY 4.0 scne.es |
| Switzerland, Liechtenstein | `swisstopo` | swisstopo SWISSIMAGE, 10 cm | swisstopo OGD | (c) swisstopo |
| United States, Puerto Rico | `naip` | USDA NAIP, 0.3-1 m, via the Microsoft Planetary Computer | Public domain | USDA NAIP |

## Notes

- **Resolution.** The crops have 0.5 m per pixel. The Romanian orthophotos (1.5 m) and the Latvian tile cache (1.32 m; the
  open cache stops at cycle 3) are coarser, so their crops are upsampled and blurry. `gsd_m` in `sources.py` records the
  effective resolution of such sources.
- **Croatia.** The services need a personal key from a free account at the DGU geoportal (`DGU_AUTHKEY`). The key is
  personal and must not be shared. Without it the public endpoint adds a burned-in watermark, which is not used. The 2024
  flight covers part of the country and 2023 fills the rest.
- **Romania.** The GeoTIFFs declare an outdated datum (EPSG:4317) that puts them about 120 m off; the code replaces it by
  EPSG:31700. The files are a bulk download from data.gov.ro, fetched once by `fetch.py`.
- **Poland.** GUGiK permits any use but forbids harvesting its WMS and WMTS, so the bulk sheets are used.
- **Toscana.** The service burns a text strip into the left edge of each image; the code requests extra columns and
  cuts them off.
- **GDPR.** The high-resolution crops can show identifiable people and vehicles, which is a separate question from the
  copyright licence.
