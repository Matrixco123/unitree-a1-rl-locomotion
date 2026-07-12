import numpy as np


def generate_flat(size=5.0):
    return f"""
    <texture name="t_grass" type="2d" builtin="checker"
             rgb1="0.23 0.38 0.13" rgb2="0.30 0.47 0.19"
             mark="edge" markrgb="0.26 0.42 0.16"
             width="512" height="512"/>
    <material name="grass" texture="t_grass" texrepeat="18 18"
              specular="0.15" shininess="0.08" reflectance="0.05"/>
    <geom name="floor" type="plane" size="{size} {size} 0.1"
          pos="0 0 0" material="grass"/>
    """


def generate_slope(angle_deg=4.0, size=5.0):
    """Tilts about the y-axis: downhill runs along x, so the side-view
    camera (azimuth 90) sees the slope across the screen."""
    angle_rad = np.deg2rad(angle_deg)
    rng = np.random.default_rng()
    geoms = [f"""
    <texture name="t_hill" type="2d" builtin="checker"
             rgb1="0.40 0.34 0.24" rgb2="0.48 0.42 0.32"
             mark="edge" markrgb="0.44 0.38 0.28"
             width="512" height="512"/>
    <material name="rock_base" texture="t_hill" texrepeat="12 12"
              specular="0.2" shininess="0.1"/>
    <geom name="floor" type="box"
          size="{size} {size} 0.15"
          pos="0 0 -0.12"
          euler="0 {-angle_rad} 0"
          material="rock_base"
          friction="0.9 0.1 0.1"/>
    """]
    # Half-buried stones and slabs scattered on the hillside.
    # euler=-angle -> uphill along +x, so the robot spawns facing uphill.
    for i in range(14):
        x = rng.uniform(-size * 0.6, size * 0.6)
        y = rng.uniform(-size * 0.6, size * 0.6)
        if abs(y) < 0.5:
            continue  # keep the uphill walking corridor clear
        base  = rng.uniform(0.40, 0.58)
        warm  = rng.uniform(0.0, 0.06)
        rgba  = f"{base + warm:.2f} {base:.2f} {base - warm * 0.5:.2f} 1"
        surf_z = 0.03 + x * np.tan(angle_rad)   # local slope surface height
        if rng.random() < 0.6:
            r = rng.uniform(0.04, 0.10)
            geoms.append(f"""
    <geom name="slope_rock_{i}" type="sphere"
          size="{r:.4f}"
          pos="{x:.3f} {y:.3f} {surf_z + r * 0.35:.4f}"
          rgba="{rgba}"
          friction="0.9 0.1 0.1"/>
        """)
        else:
            rx  = rng.uniform(0.04, 0.09)
            ry  = rx * rng.uniform(0.6, 1.5)
            rz  = rx * rng.uniform(0.35, 0.7)
            yaw = rng.uniform(0.0, 3.14)
            geoms.append(f"""
    <geom name="slope_rock_{i}" type="box"
          size="{rx:.4f} {ry:.4f} {rz:.4f}"
          pos="{x:.3f} {y:.3f} {surf_z + rz * 0.5:.4f}"
          euler="0 0 {yaw:.2f}"
          rgba="{rgba}"
          friction="0.9 0.1 0.1"/>
        """)
    return "\n".join(geoms)


def generate_stairs(n_steps=5, step_h=0.04, step_w=0.60, size=2.0,
                    landing_w=0.90):
    """Step 0 is a 0.9 m landing so the robot fits with slide margin;
    the staircase rises ahead of it."""
    geoms = [f"""
    <texture name="t_concrete" type="2d" builtin="checker"
             rgb1="0.58 0.57 0.55" rgb2="0.66 0.64 0.62"
             mark="edge" markrgb="0.52 0.50 0.48"
             width="512" height="512"/>
    <material name="concrete" texture="t_concrete" texrepeat="8 8"
              specular="0.25" shininess="0.15"/>
    <material name="concrete_edge" rgba="0.46 0.44 0.42 1"
              specular="0.3" shininess="0.2"/>
    <geom name="floor_base" type="plane"
          size="5.0 5.0 0.1"
          pos="0 0 -0.01"
          material="concrete"/>
    """]

    for i in range(n_steps):
        if i == 0:
            # landing extends extra 0.3 m BEHIND the robot so the backward
            # slide during the rise can't drop a rear foot off the edge
            x, half_w = -0.15, landing_w / 2 + 0.15
        else:
            x = landing_w / 2 + (i - 1) * step_w + step_w / 2
            half_w = step_w / 2
        z          = i * step_h
        height_box = (z + step_h) / 2.0
        mat        = "concrete_edge" if i % 2 == 0 else "concrete"
        geoms.append(f"""
    <geom name="stair_{i}" type="box"
          size="{half_w} {size} {height_box}"
          pos="{x} 0 {z / 2}"
          material="{mat}"
          friction="0.8 0.1 0.1"/>
        """)
    return "\n".join(geoms)


def generate_rough(size=5.0, n_rocks=35):
    """Genuinely rough ground, three tiers:
    - broad low mounds the robot can stand on
    - a dense pebble carpet allowed right up near the spawn
    - bigger rocks and slabs further out
    """
    geoms = [f"""
    <texture name="t_dirt" type="2d" builtin="checker"
             rgb1="0.38 0.29 0.18" rgb2="0.46 0.36 0.24"
             mark="edge" markrgb="0.42 0.32 0.21"
             width="512" height="512"/>
    <material name="dirt" texture="t_dirt" texrepeat="16 16"
              specular="0.1" shininess="0.05"/>
    <geom name="floor" type="plane" size="{size} {size} 0.1"
          pos="0 0 0" material="dirt"/>
    """]
    rng = np.random.default_rng()

    def rock_rgba():
        base = rng.uniform(0.34, 0.55)
        warm = rng.uniform(0.0, 0.08)
        return f"{base + warm:.2f} {base:.2f} {base - warm * 0.5:.2f} 1"

    # Blanket of overlapping low mounds across the WHOLE field --
    # the ground itself is rolling. Gentler near the spawn so the
    # sit-to-stand start stays fair; taller further out.
    i = 0
    grid = np.arange(-size * 0.85, size * 0.85, 0.85)
    for gx in grid:
        for gy in grid:
            x = gx + rng.uniform(-0.25, 0.25)
            y = gy + rng.uniform(-0.25, 0.25)
            rx = rng.uniform(0.45, 0.85)
            ry = rng.uniform(0.45, 0.85)
            near_spawn = np.sqrt(x ** 2 + y ** 2) < 0.9
            rz = (rng.uniform(0.006, 0.015) if near_spawn
                  else rng.uniform(0.030, 0.090))
            shade = rng.uniform(0.40, 0.50)
            rgba = f"{shade:.2f} {shade * 0.78:.2f} {shade * 0.52:.2f} 1"
            geoms.append(f"""
    <geom name="mound_{i}" type="ellipsoid"
          size="{rx:.3f} {ry:.3f} {rz:.4f}"
          pos="{x:.3f} {y:.3f} 0" rgba="{rgba}"
          solref="0.01 1"
          friction="0.65 0.1 0.1"/>
        """)
            i += 1

    # A few rocks popping out of the rolling ground
    placed, attempts = 0, 0
    while placed < n_rocks and attempts < n_rocks * 6:
        attempts += 1
        x = rng.uniform(-size * 0.7, size * 0.7)
        y = rng.uniform(-size * 0.7, size * 0.7)
        if np.sqrt(x ** 2 + y ** 2) < 0.5:
            continue
        if rng.random() < 0.6:
            r = rng.uniform(0.040, 0.090)
            z = r * rng.uniform(0.40, 0.60)
            geoms.append(f"""
    <geom name="rock_{placed}" type="sphere" size="{r:.4f}"
          pos="{x:.3f} {y:.3f} {z:.4f}" rgba="{rock_rgba()}"
          friction="0.65 0.1 0.1"/>
        """)
        else:
            rx  = rng.uniform(0.040, 0.080)
            ry  = rx * rng.uniform(0.6, 1.5)
            rz  = rx * rng.uniform(0.40, 0.75)
            yaw = rng.uniform(0.0, 3.14)
            geoms.append(f"""
    <geom name="rock_{placed}" type="box"
          size="{rx:.4f} {ry:.4f} {rz:.4f}"
          pos="{x:.3f} {y:.3f} {rz * 0.6:.4f}" euler="0 0 {yaw:.2f}"
          rgba="{rock_rgba()}"
          friction="0.65 0.1 0.1"/>
        """)
        placed += 1
    return "\n".join(geoms)


TERRAIN_GENERATORS = {
    "flat":   lambda: generate_flat(),
    "slope": lambda: generate_slope(np.random.uniform(3.0, 9.0)),
    "stairs": lambda: generate_stairs(
        n_steps=np.random.randint(4, 7),
        step_h=np.random.uniform(0.03, 0.05),
    ),
    "rough":  lambda: generate_rough(n_rocks=np.random.randint(10, 18)),
}


def sample_terrain():
    name = np.random.choice(list(TERRAIN_GENERATORS.keys()))
    return name, TERRAIN_GENERATORS[name]()
