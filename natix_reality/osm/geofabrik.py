"""Catalogue of the OSM region extracts the dataset needs, on Geofabrik (https://download.geofabrik.de).

Region keys are the dataset's country folder names, or "United States/<State>". Used by
natix_reality/osm/download_extracts.py (downloads them) and natix_reality/map_images/renderer.py (boundaries).
"""

BASE = "https://download.geofabrik.de"

# Country folder name -> Geofabrik path (relative to BASE, without -latest.osm.pbf). Geofabrik has no
# Republic-of-Ireland-only extract; "ireland-and-northern-ireland" is the closest. Czech Republic and
# Liechtenstein are no dataset folders but neighbors where mislabeled recordings are located.
EUROPE_COUNTRIES = {
    "Austria": "austria", "Belgium": "belgium", "Croatia": "croatia",
    "Czech Republic": "czech-republic", "Finland": "finland", "France": "france",
    "Germany": "germany", "Greece": "greece", "Hungary": "hungary", "Iceland": "iceland",
    "Ireland": "ireland-and-northern-ireland", "Italy": "italy",
    "Liechtenstein": "liechtenstein", "Latvia": "latvia", "Netherlands": "netherlands",
    "Poland": "poland", "Portugal": "portugal", "Romania": "romania", "Slovenia": "slovenia",
    "Spain": "spain", "Sweden": "sweden", "Switzerland": "switzerland",
    "United Kingdom": "united-kingdom",
}
EUROPE_PREFIX = "europe"

OTHER_REGIONS = {
    "Canada": "north-america/canada",
    "Puerto Rico": "north-america/us/puerto-rico",
    "Japan": "asia/japan",
    # not a dataset country folder: a fallback region for recordings filed under Austria
    "Bosnia and Herzegovina": "europe/bosnia-herzegovina",
}

# US recordings are nested one level deeper (United States/<State>/...). Every state and DC is listed, not only
# those with a dataset folder, because recordings are sometimes filed under the wrong state and the region is
# chosen by GPS position (natix_reality/osm/regions.py).
US_STATE_SLUGS = {
    "Alabama": "alabama", "Alaska": "alaska", "Arizona": "arizona", "Arkansas": "arkansas",
    "California": "california", "Colorado": "colorado", "Connecticut": "connecticut",
    "Delaware": "delaware", "District of Columbia": "district-of-columbia", "Florida": "florida",
    "Georgia": "georgia", "Hawaii": "hawaii", "Idaho": "idaho", "Illinois": "illinois",
    "Indiana": "indiana", "Iowa": "iowa", "Kansas": "kansas", "Kentucky": "kentucky",
    "Louisiana": "louisiana", "Maine": "maine", "Maryland": "maryland",
    "Massachusetts": "massachusetts", "Michigan": "michigan", "Minnesota": "minnesota",
    "Mississippi": "mississippi", "Missouri": "missouri", "Montana": "montana",
    "Nebraska": "nebraska", "Nevada": "nevada", "New Hampshire": "new-hampshire",
    "New Jersey": "new-jersey", "New Mexico": "new-mexico", "New York": "new-york",
    "North Carolina": "north-carolina", "North Dakota": "north-dakota", "Ohio": "ohio",
    "Oklahoma": "oklahoma", "Oregon": "oregon", "Pennsylvania": "pennsylvania",
    "Rhode Island": "rhode-island", "South Carolina": "south-carolina",
    "South Dakota": "south-dakota", "Tennessee": "tennessee", "Texas": "texas", "Utah": "utah",
    "Vermont": "vermont", "Virginia": "virginia", "Washington": "washington",
    "West Virginia": "west-virginia", "Wisconsin": "wisconsin", "Wyoming": "wyoming",
}


def all_targets():
    """Yields (region_key, geofabrik_path) for every extract this dataset needs."""
    for name, slug in EUROPE_COUNTRIES.items():
        yield name, f"{EUROPE_PREFIX}/{slug}"
    for name, path in OTHER_REGIONS.items():
        yield name, path
    for state, slug in US_STATE_SLUGS.items():
        yield f"United States/{state}", f"north-america/us/{slug}"
