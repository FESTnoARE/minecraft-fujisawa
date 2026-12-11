"""Global block palette. Volumes are uint16 arrays of indices into PALETTE."""

# (name, preview RGB). Block states live in bedrock/world.py (STATES).
PALETTE = [
    ("air", (0, 0, 0)),
    ("bedrock", (40, 40, 40)),
    ("stone", (125, 125, 125)),
    ("dirt", (134, 96, 67)),
    ("grass_block", (110, 160, 70)),
    ("podzol", (100, 80, 40)),
    ("coarse_dirt", (120, 85, 60)),
    ("gravel", (135, 128, 125)),
    ("sand", (220, 210, 160)),
    ("water", (50, 90, 200)),
    ("farmland", (120, 80, 50)),
    ("wheat", (210, 190, 90)),
    ("grass_path", (150, 125, 75)),
    ("gray_concrete", (70, 73, 78)),
    ("light_gray_concrete", (150, 150, 145)),
    ("white_concrete", (220, 222, 223)),
    ("yellow_concrete", (240, 175, 20)),
    ("polished_andesite", (130, 135, 130)),
    ("stone_bricks", (120, 118, 118)),
    ("spruce_planks", (115, 85, 50)),
    ("oak_planks", (160, 130, 80)),
    ("glass_pane", (180, 210, 220)),
    ("glass", (190, 220, 230)),
    ("deepslate_tiles", (55, 55, 60)),
    ("deepslate_bricks", (70, 70, 72)),
    ("black_concrete", (25, 27, 32)),
    ("cyan_terracotta", (86, 91, 91)),
    ("brown_terracotta", (77, 51, 36)),
    ("white_terracotta", (210, 178, 161)),
    ("quartz_block", (235, 230, 225)),
    ("smooth_sandstone", (215, 205, 155)),
    ("birch_planks", (195, 180, 125)),
    ("spruce_log", (60, 45, 30)),
    ("spruce_leaves", (45, 80, 50)),
    ("oak_log", (100, 80, 50)),
    ("oak_leaves", (60, 120, 40)),
    ("birch_log", (215, 210, 200)),
    ("birch_leaves", (100, 140, 60)),
    ("short_grass", (100, 150, 60)),
    ("fern", (80, 130, 60)),
    ("andesite_wall", (130, 130, 130)),
    ("iron_bars", (160, 160, 160)),
    ("mud", (60, 55, 60)),
    ("moss_block", (90, 110, 45)),
    ("red_concrete", (140, 32, 32)),
    ("lantern", (230, 170, 80)),
]

NAMES = [p[0] for p in PALETTE]
ID = {n: i for i, n in enumerate(NAMES)}
COLORS = [p[1] for p in PALETTE]

AIR = ID["air"]
# Blocks that don't make a column "solid ground" for placement checks.
NON_SOLID = {ID[n] for n in ("air", "water", "wheat", "short_grass", "fern", "glass_pane", "iron_bars", "lantern")}

# Appended later (keep existing ids stable).
PALETTE += [
    ("acacia_log", (103, 96, 86)),
    ("acacia_leaves", (90, 120, 40)),
    ("jungle_log", (85, 67, 25)),
    ("jungle_leaves", (48, 110, 30)),
]
NAMES = [p[0] for p in PALETTE]
ID = {n: i for i, n in enumerate(NAMES)}
COLORS = [p[1] for p in PALETTE]

# Buildings (2026-10): realistic houses, apartments, offices, towers. Oriented variants are
# "base|variant" (states in bedrock/world.py).
_BUILD = [
    ("brick_block", (150, 75, 60)), ("light_gray_terracotta", (135, 107, 98)), ("red_terracotta", (143, 61, 46)),
    ("smooth_quartz", (236, 230, 223)), ("calcite", (223, 224, 220)), ("tuff_bricks", (98, 103, 95)),
    ("mud_bricks", (137, 103, 79)), ("dark_oak_planks", (66, 43, 20)), ("dark_oak_log", (60, 46, 26)),
    ("stripped_dark_oak_log", (96, 76, 49)), ("polished_blackstone", (53, 48, 56)), ("smooth_stone", (158, 158, 158)),
    ("light_blue_stained_glass", (102, 153, 216)), ("gray_stained_glass", (76, 76, 76)),
    ("cyan_stained_glass", (76, 127, 153)), ("black_stained_glass", (25, 25, 25)), ("white_stained_glass", (230, 230, 230)),
    ("sea_lantern", (172, 199, 190)), ("iron_block", (220, 220, 220)), ("orange_concrete", (224, 97, 1)),
    ("blue_concrete", (45, 47, 143)), ("polished_diorite", (192, 193, 194)), ("cut_copper", (191, 106, 80)),
    ("weathered_cut_copper", (108, 153, 110)), ("bamboo_fence", (190, 170, 80)), ("dark_oak_fence", (60, 45, 25)),
]
_BUILD += [(f"{st}|{d}", c) for st, c in (("dark_oak_stairs", (66, 43, 20)), ("deepslate_tile_stairs", (55, 55, 60)),
                                           ("stone_brick_stairs", (120, 118, 118)), ("smooth_quartz_stairs", (236, 230, 223)),
                                           ("spruce_stairs", (115, 85, 50)), ("brick_stairs", (150, 75, 60)))
           for d in "ewsn"]
_BUILD += [(f"{sl}|{h}", c) for sl, c in (("deepslate_tile_slab", (55, 55, 60)), ("smooth_stone_slab", (158, 158, 158)),
                                          ("dark_oak_slab", (66, 43, 20)))  # stone_brick / smooth_quartz slabs: other names in BDS 1.26
           for h in ("bottom", "top")]
PALETTE += _BUILD
NAMES = [p[0] for p in PALETTE]
ID = {n: i for i, n in enumerate(NAMES)}
COLORS = [p[1] for p in PALETTE]
NON_SOLID |= {ID[n] for n in ("bamboo_fence", "dark_oak_fence")}
