"""Generation parameters: defaults, presets and deep-merge helpers.

Distances are in metres (converted to blocks with the region's local scale).
"""

import copy

SCHEMA = 1

DEFAULTS = {
    "terrain": {
        "dem": "auto",  # auto | gsi | terrarium
        "cliff_slope": 1.4,  # blocks per block; steeper ground shows stone
        "sea_y": -61,
        "outside": "flat",  # flat
        "relief_follows_compression": True,
    },
    "features": {"roads": True, "water": True, "buildings": True, "farmland": True, "forest": True},
    "roads": {  # width in metres, surface, priority
        "motorway": [12, "asphalt", 9], "trunk": [9, "asphalt", 8], "primary": [8, "asphalt", 7],
        "secondary": [7, "asphalt", 6], "tertiary": [6, "asphalt", 5],
        "unclassified": [4, "asphalt", 4], "residential": [4, "asphalt", 4],
        "motorway_link": [6, "asphalt", 8], "trunk_link": [6, "asphalt", 7], "primary_link": [6, "asphalt", 6],
        "secondary_link": [5, "asphalt", 5], "tertiary_link": [5, "asphalt", 5],
        "living_street": [4, "asphalt", 4], "service": [3, "asphalt", 3],
        "track": [3, "dirt", 2], "path": [1, "dirt", 1], "footway": [2, "paving", 1],
        "cycleway": [2, "asphalt", 1], "steps": [2, "paving", 1], "pedestrian": [4, "paving", 3],
    },
    "waterways": {"river": [8, 3], "stream": [2, 1], "canal": [4, 2], "ditch": [1, 1], "drain": [1, 1]},
    "buildings": {
        "default_levels": 2,
        "floor_height_m": 3,
        "small_area_m2": 45,
        "flat_roof_area_m2": 500,
        "window_spacing": 3,
        "walls": ["white_concrete", "white_concrete", "light_gray_concrete", "smooth_sandstone",
                  "birch_planks", "spruce_planks", "white_terracotta", "quartz_block"],
        "roofs": ["deepslate_tiles", "deepslate_tiles", "gray_concrete", "black_concrete", "cyan_terracotta",
                  "brown_terracotta", "deepslate_bricks"],
        "roof_shape": "hip",  # hip | gable | flat (houses whose roof shape OSM does not give)
        "sources": ["osm", "gsi"],  # osm, gsi (国土地理院; used inside Japan only)
        # share of each style where several fit a building (percent; buildings.py)
        "styles": {"house_jp": 55, "house_modern": 45, "apartment": 60, "office": 40, "shop": 50},
        "infer_levels": "auto",  # auto (taller where buildings are dense) | rural | urban
        "eaves": True,  # roof overhang on houses and temples
        "balconies": True,
    },
    "vegetation": {
        "climate": "temperate_jp",
        "species": {"cedar": 60, "birch": 10, "oak": 30},  # forest mix in percent
        "density": 1.0,  # multiplier of tree probability
        "cedar_height": [14, 22],
        "broadleaf_height": [6, 10],
        "plants": 1.0,  # grass / fern multiplier
    },
    "landuse_infer": {"enabled": True, "flat_slope": 0.12, "rel_height": 6, "yard_radius_m": 12},
    "objects": {
        "structures": {"on": True},  # towers, masts, chimneys, water towers (OSM man_made)
        "poles": {"on": True, "spacing_m": 32},
        "towers": {"on": True},
        "street_lights": {"on": False, "spacing_m": 40},
        "guardrails": {"on": False},
        "benches": {"on": False},
        "crops": {"on": True},
        "centre_lines": {"on": True},
        "bridge_rails": {"on": True},
    },
    "world": {"biome_id": 4, "spawn": None},
    "landmap": {"relief": 1.0, "roads": True},
    "landcover": {"aerial": True, "source": "auto", "max_tiles": 1500},
    # paved roads get one width per route, the mean measured on the finest aerial photos (where
    # there are sub-metre ones; roadwidth.py): up to corridor_m wider than OSM on each side
    "pavement": {"aerial": True, "source": "auto", "corridor_m": 6, "max_tiles": 20000},
}

CLIMATES = {
    "temperate_jp": {"species": {"cedar": 60, "birch": 10, "oak": 30}, "ground": "grass_block"},
    "boreal": {"species": {"cedar": 75, "birch": 25, "oak": 0}, "ground": "podzol"},
    "temperate_broadleaf": {"species": {"cedar": 15, "birch": 20, "oak": 65}, "ground": "grass_block"},
    "dry": {"species": {"cedar": 10, "birch": 0, "oak": 30, "acacia": 60}, "ground": "coarse_dirt"},
    "tropical": {"species": {"cedar": 0, "birch": 0, "oak": 30, "jungle": 70}, "ground": "grass_block"},
}

PRESETS = {
    "satoyama": {},  # defaults: Japanese countryside
    "city": {"vegetation": {"density": 0.4}, "objects": {"street_lights": {"on": True}, "guardrails": {"on": True}},
             "landuse_infer": {"flat_slope": 0.08},
             "buildings": {"infer_levels": "urban", "styles": {"house_jp": 30, "house_modern": 70, "apartment": 55,
                                                                "office": 45, "shop": 60}}},
    "terrain_only": {"features": {"roads": False, "buildings": False, "farmland": False},
                     "objects": {k: {"on": False} for k in DEFAULTS["objects"]}},
}


def merge(base, over):
    """Deep merge `over` into a copy of `base` (dicts merged, everything else replaced)."""
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def resolve(params=None, preset=None):
    p = merge(DEFAULTS, PRESETS.get(preset or "satoyama", {}))
    p = merge(p, params or {})
    # a climate brings its own tree mix unless the species were given explicitly
    veg_over = (params or {}).get("vegetation", {})
    climate = p["vegetation"].get("climate")
    if climate in CLIMATES and "species" not in veg_over:
        p["vegetation"]["species"] = dict(CLIMATES[climate]["species"])
    return p


def diff(full, base=None):
    """Only the values that differ from `base` (default: DEFAULTS) - for compact project files."""
    base = DEFAULTS if base is None else base
    out = {}
    for k, v in full.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            d = diff(v, base[k])
            if d:
                out[k] = d
        elif base.get(k) != v:
            out[k] = v
    return out
