"""Approximate centroids (lat, lon) of the non-US countries and regions of the dataset.

Used by natix_reality/osm/regions.py to order OSM region candidates by distance from a recording's GPS fixes.
Precision is irrelevant: the centroids only set the order in which candidates are tried, and each candidate is
verified against the road network.
"""

COUNTRY_CENTROIDS = {
    "Austria": (47.5, 14.5), "Belgium": (50.6, 4.7),
    "Bosnia and Herzegovina": (44.2, 17.8), "Canada": (56.0, -106.0),
    "Croatia": (45.3, 16.0), "Czech Republic": (49.8, 15.5), "Finland": (64.0, 26.0),
    "France": (46.6, 2.5), "Germany": (51.2, 10.4), "Greece": (39.0, 22.0),
    "Hungary": (47.0, 19.5), "Iceland": (65.0, -19.0), "Ireland": (53.4, -8.0),
    "Italy": (42.8, 12.8), "Japan": (36.5, 138.0), "Latvia": (56.9, 24.6),
    "Liechtenstein": (47.17, 9.53), "Netherlands": (52.2, 5.5), "Poland": (52.0, 19.5),
    "Portugal": (39.6, -8.0), "Puerto Rico": (18.2, -66.5), "Romania": (45.9, 24.9),
    "Slovenia": (46.1, 14.8), "Spain": (40.0, -4.0), "Sweden": (62.0, 15.0),
    "Switzerland": (46.8, 8.2), "United Kingdom": (54.0, -2.5),
}
