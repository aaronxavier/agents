"""3-D Boids swarm simulation — reads robots and obstacles from config.yaml.

Coordinate system is centred:
  Arena     : x[-10,10]  y[-5,5]   z[0,5]
  Boid zone : x[-8, 8]   y[-4,4]   z[1,3]  (inner fence)

Robots    (green cubes)      → 3-D boids constrained to inner fence
Paths     (yellow lines)     → trail per robot
Adversary (red cylinder 2 m) → wanders on the floor in 2-D; boids avoid it
Floor markings:
  Orange rectangle → inner guard zone boundary (boid fence)
  Red    rectangle → arena outer limits
"""

import os
import math
import random
import yaml
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from collections import deque

# ---------------------------------------------------------------------------
# World geometry
# ---------------------------------------------------------------------------

# Arena (outer boundary)
ARENA_X = (-10.0, 10.0)
ARENA_Y = ( -5.0,  5.0)
ARENA_Z = (  0.0,  5.0)

# Inner fence (boid flight volume)
FENCE_X = (-8.0, 8.0)
FENCE_Y = (-4.0, 4.0)
FENCE_Z = ( 1.5, 2.0)

# Adversary cylinder geometry
CYL_RADIUS = 0.35   # m
CYL_HEIGHT = 2.0    # m

# Simulation
DT        = 0.05
TRAIL_LEN = 60

# Boid parameters
MAX_SPEED    = 1.5
MAX_FORCE    = 0.8
SEP_RADIUS   = 1.8
ALI_RADIUS   = 2.0
COH_RADIUS   = 2.5
AVOID_RADIUS = 2.5   # horizontal XY repulsion radius around adversary

W_SEP   = 1.8
W_ALI   = 1.0
W_COH   = 0.8
W_WAND  = 0.5
W_AVOID = 3.5
W_BOUND = 2.5        # fence repulsion weight

ADVERS_SPEED = 3.0
ADVERS_TURN  = 0.06  # max heading drift per step (rad)

CUBE_S = 0.10        # robot cube half-side

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_config(path=None):
    if path is None:
        path = os.path.join(os.path.dirname(__file__), "config.yaml")
    with open(path) as f:
        return yaml.safe_load(f)


def _norm(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v


def _limit(v, mag):
    n = np.linalg.norm(v)
    return v * (mag / n) if n > mag else v


def _rand_unit3():
    v = np.array([random.gauss(0, 1), random.gauss(0, 1), random.gauss(0, 1)])
    return _norm(v)


def _cube_faces(centre, half):
    cx, cy, cz = centre
    h = half
    c = np.array([
        [cx-h, cy-h, cz-h], [cx+h, cy-h, cz-h],
        [cx+h, cy+h, cz-h], [cx-h, cy+h, cz-h],
        [cx-h, cy-h, cz+h], [cx+h, cy-h, cz+h],
        [cx+h, cy+h, cz+h], [cx-h, cy+h, cz+h],
    ])
    return [
        [c[0],c[1],c[2],c[3]],
        [c[4],c[5],c[6],c[7]],
        [c[0],c[1],c[5],c[4]],
        [c[2],c[3],c[7],c[6]],
        [c[0],c[3],c[7],c[4]],
        [c[1],c[2],c[6],c[5]],
    ]

# ---------------------------------------------------------------------------
# Adversary — 2-D floor wander, rendered as a cylinder
# ---------------------------------------------------------------------------

class Adversary:
    def __init__(self, name, x, y):
        self.name = name
        # Only x, y — z is always 0 (floor)
        self.pos2 = np.array([x, y], dtype=float)
        self.heading = random.uniform(0, 2 * math.pi)

    @property
    def pos(self):
        """3-D position of cylinder base centre."""
        return np.array([self.pos2[0], self.pos2[1], 0.0])

    def update(self, _boids):
        self.heading += random.uniform(-ADVERS_TURN, ADVERS_TURN)
        vel = ADVERS_SPEED * np.array([math.cos(self.heading),
                                        math.sin(self.heading)])
        self.pos2 += vel * DT

        # Bounce inside arena XY
        lo = np.array([ARENA_X[0] + CYL_RADIUS, ARENA_Y[0] + CYL_RADIUS])
        hi = np.array([ARENA_X[1] - CYL_RADIUS, ARENA_Y[1] - CYL_RADIUS])
        for i in range(2):
            if self.pos2[i] < lo[i]:
                self.pos2[i] = lo[i]
                self.heading = math.pi - self.heading if i == 0 else -self.heading
            elif self.pos2[i] > hi[i]:
                self.pos2[i] = hi[i]
                self.heading = math.pi - self.heading if i == 0 else -self.heading

# ---------------------------------------------------------------------------
# Boid — 3-D, constrained to inner fence
# ---------------------------------------------------------------------------

class Boid:
    def __init__(self, name, x, y, z):
        self.name = name
        self.pos = np.array([x, y, z], dtype=float)
        self.vel = MAX_SPEED * 0.4 * _rand_unit3()
        self._wander_dir = _rand_unit3()
        self.trail = deque(maxlen=TRAIL_LEN)

    # --- steering forces --------------------------------------------------

    def _separation(self, others):
        steer = np.zeros(3)
        count = 0
        for o in others:
            d = np.linalg.norm(self.pos - o.pos)
            if 0 < d < SEP_RADIUS:
                steer += _norm(self.pos - o.pos) / d
                count += 1
        if count:
            steer /= count
        return _limit(steer, MAX_FORCE)

    def _alignment(self, others):
        avg = np.zeros(3)
        count = 0
        for o in others:
            if np.linalg.norm(self.pos - o.pos) < ALI_RADIUS:
                avg += o.vel
                count += 1
        if count:
            avg /= count
            return _limit(avg - self.vel, MAX_FORCE)
        return np.zeros(3)

    def _cohesion(self, others):
        center = np.zeros(3)
        count = 0
        for o in others:
            if np.linalg.norm(self.pos - o.pos) < COH_RADIUS:
                center += o.pos
                count += 1
        if count:
            center /= count
            desired = _norm(center - self.pos) * MAX_SPEED
            return _limit(desired - self.vel, MAX_FORCE)
        return np.zeros(3)

    def _wander(self):
        JITTER = 0.25
        DIST   = 1.5
        RADIUS = 0.8
        self._wander_dir += JITTER * _rand_unit3()
        self._wander_dir = _norm(self._wander_dir)
        fwd = _norm(self.vel) if np.linalg.norm(self.vel) > 1e-9 \
              else np.array([1.0, 0.0, 0.0])
        target = fwd * DIST + self._wander_dir * RADIUS
        return _limit(target, MAX_FORCE)

    def _avoid_adversary(self, adversaries):
        """Avoid the cylinder: repel from XY axis, also push upward."""
        steer = np.zeros(3)
        for adv in adversaries:
            # Horizontal distance to cylinder axis
            diff_xy = self.pos[:2] - adv.pos2
            d_xy = np.linalg.norm(diff_xy)
            # Only relevant if boid is at z < CYL_HEIGHT + margin
            if d_xy < AVOID_RADIUS and self.pos[2] < CYL_HEIGHT + 1.0:
                strength = (AVOID_RADIUS - d_xy) / AVOID_RADIUS
                # Push away horizontally
                if d_xy > 1e-9:
                    steer[:2] += (diff_xy / d_xy) * strength
                # Also push upward to fly over cylinder
                steer[2] += strength * 0.6
        return _limit(steer, MAX_FORCE)

    def _fence_repulsion(self):
        """Soft repulsion from the inner fence walls."""
        margin = 0.8
        steer = np.zeros(3)
        lo = np.array([FENCE_X[0], FENCE_Y[0], FENCE_Z[0]])
        hi = np.array([FENCE_X[1], FENCE_Y[1], FENCE_Z[1]])
        for i in range(3):
            under = self.pos[i] - lo[i]
            over  = hi[i] - self.pos[i]
            if under < margin:
                steer[i] += (margin - under) / margin
            if over < margin:
                steer[i] -= (margin - over) / margin
        return _limit(steer, MAX_FORCE)

    # --- update -----------------------------------------------------------

    def update(self, others, adversaries):
        self.trail.append(self.pos.copy())

        acc  = W_SEP   * self._separation(others)
        acc += W_ALI   * self._alignment(others)
        acc += W_COH   * self._cohesion(others)
        acc += W_WAND  * self._wander()
        acc += W_AVOID * self._avoid_adversary(adversaries)
        acc += W_BOUND * self._fence_repulsion()

        self.vel = _limit(self.vel + acc * DT, MAX_SPEED)
        self.pos += self.vel * DT
        # Hard clamp to fence
        self.pos = np.clip(self.pos,
                           [FENCE_X[0]+0.05, FENCE_Y[0]+0.05, FENCE_Z[0]+0.05],
                           [FENCE_X[1]-0.05, FENCE_Y[1]-0.05, FENCE_Z[1]-0.05])

# ---------------------------------------------------------------------------
# Visualisation helpers
# ---------------------------------------------------------------------------

def _add_cube(ax, centre, half, facecolor, edgecolor="white", alpha=0.85):
    faces = _cube_faces(centre, half)
    poly = Poly3DCollection(faces, facecolor=facecolor, edgecolor=edgecolor,
                            alpha=alpha, linewidth=0.5)
    ax.add_collection3d(poly)
    return poly


def _make_cylinder_polys(cx, cy, radius, height, n=20):
    """Return Poly3DCollection faces for a closed cylinder."""
    theta = np.linspace(0, 2*math.pi, n, endpoint=False)
    xs = cx + radius * np.cos(theta)
    ys = cy + radius * np.sin(theta)

    faces = []
    # Side quads
    for i in range(n):
        j = (i + 1) % n
        face = [
            [xs[i], ys[i], 0.0],
            [xs[j], ys[j], 0.0],
            [xs[j], ys[j], height],
            [xs[i], ys[i], height],
        ]
        faces.append(face)
    # Bottom cap
    bot = [[xs[i], ys[i], 0.0] for i in range(n)]
    faces.append(bot)
    # Top cap
    top = [[xs[i], ys[i], height] for i in range(n)]
    faces.append(top)
    return faces


def _draw_floor_rect(ax, xmin, xmax, ymin, ymax, color, alpha=0.25, lw=2.0):
    """Draw a filled + outlined rectangle on the floor (z=0)."""
    verts = [[xmin,ymin,0],[xmax,ymin,0],[xmax,ymax,0],[xmin,ymax,0]]
    poly = Poly3DCollection([verts], facecolor=color, edgecolor=color,
                            alpha=alpha, linewidth=lw)
    ax.add_collection3d(poly)
    # Solid border line
    xs = [xmin, xmax, xmax, xmin, xmin]
    ys = [ymin, ymin, ymax, ymax, ymin]
    zs = [0,    0,    0,    0,    0   ]
    line, = ax.plot(xs, ys, zs, color=color, linewidth=lw, alpha=0.9)
    return poly, line


def _draw_scene_static(ax):
    """Draw arena wireframe and floor zone rectangles (drawn once)."""
    ax_lo, ax_hi = ARENA_X
    ay_lo, ay_hi = ARENA_Y
    az_lo, az_hi = ARENA_Z
    W = ax_hi - ax_lo
    H = ay_hi - ay_lo
    D = az_hi - az_lo

    # Arena wireframe
    edges = [
        ([ax_lo,ax_hi],[ay_lo,ay_lo],[0,0]), ([ax_lo,ax_hi],[ay_hi,ay_hi],[0,0]),
        ([ax_lo,ax_hi],[ay_lo,ay_lo],[D,D]), ([ax_lo,ax_hi],[ay_hi,ay_hi],[D,D]),
        ([ax_lo,ax_lo],[ay_lo,ay_hi],[0,0]), ([ax_hi,ax_hi],[ay_lo,ay_hi],[0,0]),
        ([ax_lo,ax_lo],[ay_lo,ay_hi],[D,D]), ([ax_hi,ax_hi],[ay_lo,ay_hi],[D,D]),
        ([ax_lo,ax_lo],[ay_lo,ay_lo],[0,D]), ([ax_hi,ax_hi],[ay_lo,ay_lo],[0,D]),
        ([ax_lo,ax_lo],[ay_hi,ay_hi],[0,D]), ([ax_hi,ax_hi],[ay_hi,ay_hi],[0,D]),
    ]
    for xe, ye, ze in edges:
        ax.plot(xe, ye, ze, color="#334455", linewidth=0.7, alpha=0.45)

    # Red floor rectangle — arena outer boundary
    _draw_floor_rect(ax, ARENA_X[0], ARENA_X[1], ARENA_Y[0], ARENA_Y[1],
                     color="#dd2222", alpha=0.10, lw=1.8)

    # Orange floor rectangle — inner guard / boid fence
    _draw_floor_rect(ax, FENCE_X[0], FENCE_X[1], FENCE_Y[0], FENCE_Y[1],
                     color="#ff8800", alpha=0.14, lw=1.8)

    # Fence vertical pillars at corners (faint orange lines)
    fz_lo, fz_hi = FENCE_Z
    for fx in FENCE_X:
        for fy in FENCE_Y:
            ax.plot([fx, fx], [fy, fy], [fz_lo, fz_hi],
                    color="#ff8800", linewidth=0.8, alpha=0.35, linestyle="--")

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run():
    cfg = load_config()
    robot_names    = cfg.get("robots", [])
    obstacle_names = cfg.get("obstacles", [])

    if not robot_names:
        print("No robots found in config.yaml")
        return

    rng = random.Random(42)

    # Spawn boids inside the inner fence
    boids = []
    for name in robot_names:
        x = rng.uniform(FENCE_X[0] + 1.0, FENCE_X[1] - 1.0)
        y = rng.uniform(FENCE_Y[0] + 0.5, FENCE_Y[1] - 0.5)
        z = rng.uniform(FENCE_Z[0] + 0.2, FENCE_Z[1] - 0.2)
        boids.append(Boid(name, x, y, z))

    # Spawn adversaries on the floor, spread across the arena
    adversaries = []
    start_positions = [(-7.0, -3.0), (7.0, 3.0), (-7.0, 3.0), (7.0, -3.0)]
    for i, name in enumerate(obstacle_names):
        sx, sy = start_positions[i % len(start_positions)]
        adversaries.append(Adversary(name, sx, sy))

    # -----------------------------------------------------------------------
    # Figure setup
    # -----------------------------------------------------------------------
    fig = plt.figure(figsize=(13, 8), facecolor="#1a1a2e")
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor("#16213e")

    ax.set_xlim(ARENA_X)
    ax.set_ylim(ARENA_Y)
    ax.set_zlim(ARENA_Z)
    ax.set_box_aspect([1, 0.5, 0.5])
    ax.set_xlabel("x (m)", color="#aaaaaa", labelpad=6)
    ax.set_ylabel("y (m)", color="#aaaaaa", labelpad=6)
    ax.set_zlabel("z (m)", color="#aaaaaa", labelpad=6)
    ax.tick_params(colors="#666688", labelsize=7)
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.xaxis.pane.set_edgecolor("#1e2a3a")
    ax.yaxis.pane.set_edgecolor("#1e2a3a")
    ax.zaxis.pane.set_edgecolor("#1e2a3a")
    ax.set_title("Boids Swarm — 3-D", color="white", fontsize=13, pad=12)
    ax.view_init(elev=28, azim=-60)

    # Static scene elements
    _draw_scene_static(ax)

    # Persistent trail lines
    trail_lines = [
        ax.plot([], [], [], color="#ffdd00", alpha=0.5, linewidth=0.9)[0]
        for _ in boids
    ]

    _dynamic = []  # artists removed every frame

    # Legend
    from matplotlib.lines import Line2D
    import matplotlib.patches as mpatches
    legend_elems = [
        mpatches.Patch(facecolor="#33cc44", edgecolor="white", label="Robot (boid)"),
        Line2D([0],[0], color="#ffdd00", linewidth=1.5, label="Path trail"),
        mpatches.Patch(facecolor="#cc2233", edgecolor="white", label="Adversary (cylinder)"),
        mpatches.Patch(facecolor="#ff8800", edgecolor="#ff8800", alpha=0.5, label="Guard zone (boid fence)"),
        mpatches.Patch(facecolor="#dd2222", edgecolor="#dd2222", alpha=0.5, label="Arena boundary"),
    ]
    ax.legend(handles=legend_elems, loc="upper left",
              facecolor="#1a1a2e", edgecolor="#555577", labelcolor="white",
              fontsize=8)

    time_text = ax.text2D(0.02, 0.96, "", transform=ax.transAxes,
                          color="#aaaaaa", fontsize=8)

    # -----------------------------------------------------------------------
    def animate(frame):
        # Physics step
        for adv in adversaries:
            adv.update(boids)
        for b in boids:
            others = [o for o in boids if o is not b]
            b.update(others, adversaries)

        # Clear dynamic artists
        for artist in _dynamic:
            try:
                artist.remove()
            except Exception:
                pass
        _dynamic.clear()

        # Trails
        for b, tl in zip(boids, trail_lines):
            if len(b.trail) > 1:
                t = np.array(b.trail)
                tl.set_data(t[:, 0], t[:, 1])
                tl.set_3d_properties(t[:, 2])

        # Robot cubes + velocity arrows
        for b in boids:
            poly = _add_cube(ax, b.pos, CUBE_S, "#33cc44", edgecolor="#aaffaa")
            _dynamic.append(poly)
            if np.linalg.norm(b.vel) > 0.05:
                dv = _norm(b.vel) * CUBE_S * 3.0
                arr = ax.quiver(b.pos[0], b.pos[1], b.pos[2],
                                dv[0], dv[1], dv[2],
                                color="#88ffaa", length=1.0, normalize=False,
                                arrow_length_ratio=0.4, linewidth=0.9)
                _dynamic.append(arr)

        # Adversary cylinders
        for adv in adversaries:
            faces = _make_cylinder_polys(adv.pos2[0], adv.pos2[1],
                                         CYL_RADIUS, CYL_HEIGHT)
            cyl = Poly3DCollection(faces, facecolor="#cc2233",
                                   edgecolor="#ff6666", alpha=0.80, linewidth=0.5)
            ax.add_collection3d(cyl)
            _dynamic.append(cyl)

            # Shadow circle on floor
            theta = np.linspace(0, 2*math.pi, 40)
            sx = adv.pos2[0] + AVOID_RADIUS * np.cos(theta)
            sy = adv.pos2[1] + AVOID_RADIUS * np.sin(theta)
            shadow, = ax.plot(sx, sy, np.zeros_like(sx),
                              color="#cc2233", alpha=0.15, linewidth=0.8)
            _dynamic.append(shadow)

            # Name label above cylinder
            lbl = ax.text(adv.pos2[0], adv.pos2[1], CYL_HEIGHT + 0.15,
                          adv.name, color="#ff6677", fontsize=7,
                          ha="center", va="bottom")
            _dynamic.append(lbl)

        time_text.set_text(f"t = {frame*DT:.1f} s  |  boids: {len(boids)}")
        return trail_lines + _dynamic + [time_text]

    ani = animation.FuncAnimation(
        fig, animate,
        interval=int(DT * 1000),
        blit=False,
        cache_frame_data=False,
    )

    plt.tight_layout()
    plt.show()



if __name__ == "__main__":
    run()
