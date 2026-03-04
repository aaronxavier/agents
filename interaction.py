"""interaction.py — Boids simulation with mouse interaction.

Left  click → adversary steers to that floor position (z = 0).
Right click → nearest free boid flies to that floor position, descends to
              0.1 m, hovers for 3 s, climbs back and rejoins the swarm.

Coordinate system (centred):
  Arena     : x[-10,10]  y[-5,5]  z[0,5]
  Boid zone : x[-8, 8]   y[-4,4]  z[1.5, 2.0]
"""

import os
import math
import random
import yaml
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from mpl_toolkits.mplot3d import proj3d
from collections import deque

# ---------------------------------------------------------------------------
# World geometry
# ---------------------------------------------------------------------------
ARENA_X = (-10.0, 10.0)
ARENA_Y = ( -5.0,  5.0)
ARENA_Z = (  0.0,  5.0)

FENCE_X = (-8.0, 8.0)
FENCE_Y = (-4.0, 4.0)
FENCE_Z = ( 1.5, 2.5)

CYL_RADIUS = 0.35
CYL_HEIGHT = 2.0

# ---------------------------------------------------------------------------
# Simulation constants
# ---------------------------------------------------------------------------
DT        = 0.05
TRAIL_LEN = 60

MAX_SPEED    = 1.5
MAX_FORCE    = 0.8
SEP_RADIUS   = 1.8
ALI_RADIUS   = 2.0
COH_RADIUS   = 2.5
AVOID_RADIUS = 2.5

W_SEP   = 1.8
W_ALI   = 1.0
W_COH   = 0.8
W_WAND  = 0.5
W_AVOID = 3.5
W_BOUND = 2.5

ADVERS_SPEED = 1.0
ADVERS_TURN  = 0.06
ADVERS_SEEK  = 3.0   # speed when seeking a clicked target
ADVERS_ARRIVE = 0.5  # arrival radius for adversary

CUBE_S = 0.20

# Mission state machine
S_SWARM    = "swarm"
S_FLYTO    = "flyto"      # cruise toward goal XY at fence altitude
S_DESCEND  = "descend"    # drop to 0.1 m above floor
S_HOVER    = "hover"      # hold position for HOVER_TIME
S_DELIVER  = "deliver"    # fly to deposit zone at cruise altitude
S_DEP_DESC = "dep_desc"   # descend at deposit zone
S_DEP_HOVER= "dep_hover"  # hover at deposit, then climb
S_CLIMB    = "climb"      # ascend back into fence zone

# Formation states
S_FORM_GOTO  = "form_goto"   # fly to assigned corner at cruise altitude
S_FORM_WAIT  = "form_wait"   # hold corner XY, wait until Formation triggers descent
S_FORM_DESC  = "form_desc"   # descend to 0.1 m at corner (sync'd by Formation)
S_FORM_PICK  = "form_pick"   # on ground at corner, waiting for all peers
S_FORM_CARRY = "form_carry"  # fly in formation toward deposit
S_FORM_DEP   = "form_dep"    # deposit and release

HOVER_TIME  = 3.0   # seconds
DROP_TIME   = 2.0   # seconds at deposit zone
ARRIVE_XY   = 0.5   # m — close enough in XY
ARRIVE_Z    = 0.12  # m — close enough in Z for hover/land

DEPOSIT_XY = (8.0,  0.0)   # centre of deposit / drop zone
DEPOSIT_S  = 0.8            # half-size of drop zone rectangle (m)

# Adversary mode
A_WANDER = "wander"
A_GOTO   = "goto"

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


def click_to_floor(event, ax, z_floor=0.0):
    """
    Project a screen click onto the world-space z = z_floor plane.

    Matplotlib 3D rescales the proj3d NDC output to fill the axes frame
    using its internal 2D transData.  We invert that transform first to
    recover the true NDC coords (xd, yd), then solve the 2×2 linear system
      (M[0,i] - xd·M[3,i])·Xi = xd·(M[3,2]·zb+M[3,3]) - M[0,2]·zb - M[0,3]
    for (x_world, y_world) with z_world = z_floor.
    """
    bbox = ax.get_window_extent()
    if bbox.width < 1 or bbox.height < 1:
        return None
    if not (bbox.x0 <= event.x <= bbox.x1 and bbox.y0 <= event.y <= bbox.y1):
        return None

    # Use the axes' own 2D data transform so we get the actual NDC coords
    # that matplotlib 3D uses — these may span ±0.08 rather than ±1.
    try:
        xd, yd = ax.transData.inverted().transform((event.x, event.y))
    except Exception:
        return None

    M  = ax.get_proj()
    zb = z_floor

    A = np.array([
        [M[0,0] - xd*M[3,0],  M[0,1] - xd*M[3,1]],
        [M[1,0] - yd*M[3,0],  M[1,1] - yd*M[3,1]],
    ])
    rhs = np.array([
        xd*(M[3,2]*zb + M[3,3]) - M[0,2]*zb - M[0,3],
        yd*(M[3,2]*zb + M[3,3]) - M[1,2]*zb - M[1,3],
    ])

    try:
        x_w, y_w = np.linalg.solve(A, rhs)
    except np.linalg.LinAlgError:
        return None

    # Generous sanity check
    if not (ARENA_X[0]-5 < x_w < ARENA_X[1]+5 and
            ARENA_Y[0]-5 < y_w < ARENA_Y[1]+5):
        return None

    return float(x_w), float(y_w)

# ---------------------------------------------------------------------------
# Adversary
# ---------------------------------------------------------------------------

class Adversary:
    def __init__(self, name, x, y):
        self.name    = name
        self.pos2    = np.array([x, y], dtype=float)
        self.heading = random.uniform(0, 2*math.pi)
        self.mode    = A_WANDER
        self.target  = None          # np.array([x, y]) when mode == A_GOTO

    @property
    def pos(self):
        return np.array([self.pos2[0], self.pos2[1], 0.0])

    def set_target(self, x, y):
        lo = np.array([ARENA_X[0]+CYL_RADIUS, ARENA_Y[0]+CYL_RADIUS])
        hi = np.array([ARENA_X[1]-CYL_RADIUS, ARENA_Y[1]-CYL_RADIUS])
        self.target = np.clip(np.array([x, y]), lo, hi)
        self.mode   = A_GOTO

    def update(self, _boids):
        lo = np.array([ARENA_X[0]+CYL_RADIUS, ARENA_Y[0]+CYL_RADIUS])
        hi = np.array([ARENA_X[1]-CYL_RADIUS, ARENA_Y[1]-CYL_RADIUS])

        if self.mode == A_GOTO and self.target is not None:
            diff = self.target - self.pos2
            d    = np.linalg.norm(diff)
            if d < ADVERS_ARRIVE:
                self.mode   = A_WANDER
                self.target = None
            else:
                self.pos2 += _norm(diff) * ADVERS_SEEK * DT
        else:
            self.heading += random.uniform(-ADVERS_TURN, ADVERS_TURN)
            self.pos2    += ADVERS_SPEED * np.array([
                math.cos(self.heading), math.sin(self.heading)]) * DT
            # Bounce
            for i in range(2):
                if self.pos2[i] < lo[i]:
                    self.pos2[i] = lo[i]
                    self.heading = math.pi - self.heading if i==0 else -self.heading
                elif self.pos2[i] > hi[i]:
                    self.pos2[i] = hi[i]
                    self.heading = math.pi - self.heading if i==0 else -self.heading

        self.pos2 = np.clip(self.pos2, lo, hi)

# ---------------------------------------------------------------------------
# Formation
# ---------------------------------------------------------------------------

class Formation:
    """Four boids carrying a virtual rectangle to the deposit zone."""

    def __init__(self, corners, members):
        # corners : list of 4 (x, y) — floor positions of rect corners
        # members : list of 4 Boid objects
        self.corners  = [np.array(c, dtype=float) for c in corners]
        self.members  = members
        self.centroid = np.mean(self.corners, axis=0).copy()
        self.target   = np.array(DEPOSIT_XY, dtype=float)
        self.phase    = "assembling"   # → carrying → depositing → done

        cruise_z = (FENCE_Z[0] + FENCE_Z[1]) * 0.5
        for boid, corner in zip(members, corners):
            boid.formation        = self
            boid.formation_offset = np.array(corner, dtype=float) - self.centroid
            boid.goal             = tuple(corner)
            boid.state            = S_FORM_GOTO

    def update(self):
        if self.phase == "assembling":
            # Step 1: all arrived at corner XY → trigger simultaneous descent
            if all(b.state == S_FORM_WAIT for b in self.members):
                for b in self.members:
                    b.state = S_FORM_DESC
            # Step 2: all on the ground → start carrying
            elif all(b.state == S_FORM_PICK for b in self.members):
                self.phase = "carrying"
                for b in self.members:
                    b.state = S_FORM_CARRY

        elif self.phase == "carrying":
            # Wait until all members have climbed to cruise altitude before
            # moving the centroid — prevents lateral drift while still rising.
            cruise_z = (FENCE_Z[0] + FENCE_Z[1]) * 0.5
            if not all(b.pos[2] >= cruise_z - 0.15 for b in self.members):
                return
            diff = self.target - self.centroid
            d    = np.linalg.norm(diff)
            if d < 0.5:
                self.phase = "depositing"
                for b in self.members:
                    b.state       = S_FORM_DEP
                    b.hover_timer = DROP_TIME
            else:
                self.centroid += _norm(diff) * MAX_SPEED * 0.65 * DT

        elif self.phase == "depositing":
            if all(b.state == S_SWARM for b in self.members):
                self.phase = "done"

    @property
    def is_done(self):
        return self.phase == "done"

    def rect_corners_3d(self, z=0.02):
        """Floor-projected corners of the virtual carried rectangle."""
        cx, cy = self.centroid
        pts = []
        for off in [b.formation_offset for b in self.members]:
            pts.append([cx + off[0], cy + off[1], z])
        return pts


# ---------------------------------------------------------------------------
# Boid
# ---------------------------------------------------------------------------

class Boid:
    def __init__(self, name, x, y, z):
        self.name        = name
        self.pos         = np.array([x, y, z], dtype=float)
        self.vel         = MAX_SPEED * 0.4 * _rand_unit3()
        self._wander_dir = _rand_unit3()
        self.trail       = deque(maxlen=TRAIL_LEN)
        self.state            = S_SWARM
        self.goal             = None   # (gx, gy) floor target
        self.hover_timer      = 0.0
        self.formation        = None   # Formation object when in formation
        self.formation_offset = None   # np.array([dx, dy]) from centroid

    # ---- steering forces (used only in SWARM state) ----------------------

    def _separation(self, others):
        steer = np.zeros(3); count = 0
        for o in others:
            d = np.linalg.norm(self.pos - o.pos)
            if 0 < d < SEP_RADIUS:
                steer += _norm(self.pos - o.pos) / d; count += 1
        if count: steer /= count
        return _limit(steer, MAX_FORCE)

    def _alignment(self, others):
        avg = np.zeros(3); count = 0
        for o in others:
            if np.linalg.norm(self.pos - o.pos) < ALI_RADIUS:
                avg += o.vel; count += 1
        if count:
            avg /= count
            return _limit(avg - self.vel, MAX_FORCE)
        return np.zeros(3)

    def _cohesion(self, others):
        center = np.zeros(3); count = 0
        for o in others:
            if np.linalg.norm(self.pos - o.pos) < COH_RADIUS:
                center += o.pos; count += 1
        if count:
            center /= count
            return _limit(_norm(center - self.pos)*MAX_SPEED - self.vel, MAX_FORCE)
        return np.zeros(3)

    def _wander(self):
        self._wander_dir += 0.25 * _rand_unit3()
        self._wander_dir  = _norm(self._wander_dir)
        fwd = _norm(self.vel) if np.linalg.norm(self.vel)>1e-9 else np.array([1,0,0])
        return _limit(fwd*1.5 + self._wander_dir*0.8, MAX_FORCE)

    def _avoid_boids(self, busy_boids):
        """Treat busy (non-swarm) boids as obstacles."""
        steer = np.zeros(3)
        for b in busy_boids:
            diff = self.pos - b.pos
            d    = np.linalg.norm(diff)
            if 0 < d < AVOID_RADIUS:
                s = (AVOID_RADIUS - d) / AVOID_RADIUS
                steer += _norm(diff) * s
        return _limit(steer, MAX_FORCE)

    def _avoid_adversary(self, adversaries):
        steer = np.zeros(3)
        for adv in adversaries:
            diff_xy = self.pos[:2] - adv.pos2
            d_xy    = np.linalg.norm(diff_xy)
            if d_xy < AVOID_RADIUS and self.pos[2] < CYL_HEIGHT+1.0:
                s = (AVOID_RADIUS - d_xy) / AVOID_RADIUS
                if d_xy > 1e-9: steer[:2] += diff_xy/d_xy * s
                steer[2] += s * 0.6
        return _limit(steer, MAX_FORCE)

    def _fence_repulsion(self):
        margin = 0.5
        steer  = np.zeros(3)
        lo = np.array([FENCE_X[0], FENCE_Y[0], FENCE_Z[0]])
        hi = np.array([FENCE_X[1], FENCE_Y[1], FENCE_Z[1]])
        for i in range(3):
            u = self.pos[i] - lo[i]
            v = hi[i] - self.pos[i]
            if u < margin: steer[i] += (margin-u)/margin
            if v < margin: steer[i] -= (margin-v)/margin
        return _limit(steer, MAX_FORCE)

    # ---- seek helper -----------------------------------------------------

    def _seek(self, target, speed=None, force=None):
        sp = speed or MAX_SPEED
        fc = force or MAX_FORCE*1.5
        desired = _norm(target - self.pos) * sp
        return _limit(desired - self.vel, fc)

    # ---- state machine update --------------------------------------------

    def update(self, others, adversaries):
        self.trail.append(self.pos.copy())

        # Busy boids avoid each other and the adversary via velocity —
        # applied before state logic so it blends with every seek/hold force.
        if self.state != S_SWARM:
            busy_others = [o for o in others if o.state != S_SWARM]
            avoid_acc  = W_SEP   * self._separation(busy_others)
            avoid_acc += W_AVOID * self._avoid_adversary(adversaries)
            if np.linalg.norm(avoid_acc) > 1e-9:
                self.vel = _limit(self.vel + avoid_acc * DT, MAX_SPEED)

        if self.state == S_SWARM:
            swarm_others = [o for o in others if o.state == S_SWARM]
            busy_others  = [o for o in others if o.state != S_SWARM]
            acc  = W_SEP   * self._separation(swarm_others)
            acc += W_ALI   * self._alignment(swarm_others)
            acc += W_COH   * self._cohesion(swarm_others)
            acc += W_WAND  * self._wander()
            acc += W_AVOID * self._avoid_adversary(adversaries)
            acc += W_AVOID * self._avoid_boids(busy_others)
            acc += W_BOUND * self._fence_repulsion()
            self.vel = _limit(self.vel + acc*DT, MAX_SPEED)
            self.pos += self.vel * DT
            self.pos  = np.clip(self.pos,
                                [FENCE_X[0]+0.05, FENCE_Y[0]+0.05, FENCE_Z[0]+0.05],
                                [FENCE_X[1]-0.05, FENCE_Y[1]-0.05, FENCE_Z[1]-0.05])

        elif self.state == S_FLYTO:
            gx, gy = self.goal
            # Cruise at mid-fence altitude toward goal XY
            cruise_z  = (FENCE_Z[0] + FENCE_Z[1]) * 0.5
            target_3d = np.array([gx, gy, cruise_z])
            acc = self._seek(target_3d)
            self.vel = _limit(self.vel + acc*DT, MAX_SPEED)
            self.pos += self.vel * DT
            self.pos[0] = np.clip(self.pos[0], ARENA_X[0]+0.1, ARENA_X[1]-0.1)
            self.pos[1] = np.clip(self.pos[1], ARENA_Y[0]+0.1, ARENA_Y[1]-0.1)
            self.pos[2] = np.clip(self.pos[2], FENCE_Z[0], FENCE_Z[1])

            d_xy = np.linalg.norm(self.pos[:2] - np.array([gx, gy]))
            if d_xy < ARRIVE_XY:
                self.state = S_DESCEND

        elif self.state == S_DESCEND:
            gx, gy = self.goal
            target_3d = np.array([gx, gy, 0.1])
            acc = self._seek(target_3d, speed=MAX_SPEED*0.6, force=MAX_FORCE)
            self.vel = _limit(self.vel + acc*DT, MAX_SPEED*0.6)
            self.pos += self.vel * DT
            self.pos[0] = np.clip(self.pos[0], ARENA_X[0]+0.1, ARENA_X[1]-0.1)
            self.pos[1] = np.clip(self.pos[1], ARENA_Y[0]+0.1, ARENA_Y[1]-0.1)
            self.pos[2] = max(0.08, self.pos[2])

            d_xy = np.linalg.norm(self.pos[:2] - np.array([gx, gy]))
            if self.pos[2] < ARRIVE_Z and d_xy < ARRIVE_XY:
                self.state       = S_HOVER
                self.hover_timer = HOVER_TIME

        elif self.state == S_HOVER:
            gx, gy  = self.goal
            hold    = np.array([gx, gy, 0.1])
            # Gentle position hold
            acc     = _limit((hold - self.pos)*3.0 - self.vel*2.0, MAX_FORCE*0.6)
            self.vel = _limit(self.vel + acc*DT, MAX_SPEED*0.25)
            self.pos += self.vel * DT
            self.pos[2] = max(0.08, self.pos[2])

            self.hover_timer -= DT
            if self.hover_timer <= 0:
                self.state = S_DELIVER   # go deliver before rejoining swarm

        elif self.state == S_DELIVER:
            dx, dy    = DEPOSIT_XY
            cruise_z  = (FENCE_Z[0] + FENCE_Z[1]) * 0.5
            target_3d = np.array([dx, dy, cruise_z])
            acc = self._seek(target_3d)
            self.vel = _limit(self.vel + acc*DT, MAX_SPEED)
            self.pos += self.vel * DT
            self.pos[0] = np.clip(self.pos[0], ARENA_X[0]+0.1, ARENA_X[1]-0.1)
            self.pos[1] = np.clip(self.pos[1], ARENA_Y[0]+0.1, ARENA_Y[1]-0.1)
            self.pos[2] = np.clip(self.pos[2], FENCE_Z[0], FENCE_Z[1])
            if np.linalg.norm(self.pos[:2] - np.array([dx, dy])) < ARRIVE_XY:
                self.state = S_DEP_DESC

        elif self.state == S_DEP_DESC:
            dx, dy    = DEPOSIT_XY
            target_3d = np.array([dx, dy, 0.1])
            acc = self._seek(target_3d, speed=MAX_SPEED*0.6, force=MAX_FORCE)
            self.vel = _limit(self.vel + acc*DT, MAX_SPEED*0.6)
            self.pos += self.vel * DT
            self.pos[2] = max(0.08, self.pos[2])
            d_xy = np.linalg.norm(self.pos[:2] - np.array([dx, dy]))
            if self.pos[2] < ARRIVE_Z and d_xy < ARRIVE_XY:
                self.state       = S_DEP_HOVER
                self.hover_timer = DROP_TIME

        elif self.state == S_DEP_HOVER:
            dx, dy = DEPOSIT_XY
            hold   = np.array([dx, dy, 0.1])
            acc    = _limit((hold - self.pos)*3.0 - self.vel*2.0, MAX_FORCE*0.6)
            self.vel = _limit(self.vel + acc*DT, MAX_SPEED*0.25)
            self.pos += self.vel * DT
            self.pos[2] = max(0.08, self.pos[2])
            self.hover_timer -= DT
            if self.hover_timer <= 0:
                self.goal  = DEPOSIT_XY
                self.state = S_CLIMB

        elif self.state == S_FORM_GOTO:
            gx, gy    = self.goal
            cruise_z  = (FENCE_Z[0] + FENCE_Z[1]) * 0.5
            target_3d = np.array([gx, gy, cruise_z])
            acc = self._seek(target_3d)
            self.vel = _limit(self.vel + acc*DT, MAX_SPEED)
            self.pos += self.vel * DT
            self.pos[0] = np.clip(self.pos[0], ARENA_X[0]+0.1, ARENA_X[1]-0.1)
            self.pos[1] = np.clip(self.pos[1], ARENA_Y[0]+0.1, ARENA_Y[1]-0.1)
            self.pos[2] = np.clip(self.pos[2], FENCE_Z[0], FENCE_Z[1])
            if np.linalg.norm(self.pos[:2] - np.array([gx, gy])) < ARRIVE_XY:
                self.state = S_FORM_WAIT

        elif self.state == S_FORM_WAIT:
            gx, gy    = self.goal
            cruise_z  = (FENCE_Z[0] + FENCE_Z[1]) * 0.5
            hold      = np.array([gx, gy, cruise_z])
            acc       = _limit((hold - self.pos)*3.0 - self.vel*2.0, MAX_FORCE*0.6)
            self.vel  = _limit(self.vel + acc*DT, MAX_SPEED*0.3)
            self.pos += self.vel * DT

        elif self.state == S_FORM_DESC:
            gx, gy    = self.goal
            target_3d = np.array([gx, gy, 0.1])
            acc = self._seek(target_3d, speed=MAX_SPEED*0.6, force=MAX_FORCE)
            self.vel = _limit(self.vel + acc*DT, MAX_SPEED*0.6)
            self.pos += self.vel * DT
            self.pos[2] = max(0.08, self.pos[2])
            d_xy = np.linalg.norm(self.pos[:2] - np.array([gx, gy]))
            if self.pos[2] < ARRIVE_Z and d_xy < ARRIVE_XY:
                self.state = S_FORM_PICK

        elif self.state == S_FORM_PICK:
            # Hold position on the ground; Formation.update() will release us
            gx, gy = self.goal
            hold   = np.array([gx, gy, 0.1])
            acc    = _limit((hold - self.pos)*3.0 - self.vel*2.0, MAX_FORCE*0.6)
            self.vel = _limit(self.vel + acc*DT, MAX_SPEED*0.25)
            self.pos += self.vel * DT
            self.pos[2] = max(0.08, self.pos[2])

        elif self.state == S_FORM_CARRY:
            if self.formation is not None:
                cx, cy    = self.formation.centroid
                ox, oy    = self.formation_offset
                cruise_z  = (FENCE_Z[0] + FENCE_Z[1]) * 0.5
                target_3d = np.array([cx + ox, cy + oy, cruise_z])
                acc = self._seek(target_3d)
                self.vel = _limit(self.vel + acc*DT, MAX_SPEED)
                self.pos += self.vel * DT
                self.pos[0] = np.clip(self.pos[0], ARENA_X[0]+0.1, ARENA_X[1]-0.1)
                self.pos[1] = np.clip(self.pos[1], ARENA_Y[0]+0.1, ARENA_Y[1]-0.1)
                # Only cap the ceiling — boid climbs naturally from pickup height
                self.pos[2] = min(self.pos[2], FENCE_Z[1])

        elif self.state == S_FORM_DEP:
            # Hover at deposit offset position close to floor
            if self.formation_offset is not None:
                ox, oy = self.formation_offset * 0.5
            else:
                ox, oy = 0.0, 0.0
            dx, dy = DEPOSIT_XY
            hold   = np.array([dx + ox, dy + oy, 0.1])
            acc    = self._seek(hold, speed=MAX_SPEED*0.6, force=MAX_FORCE)
            self.vel = _limit(self.vel + acc*DT, MAX_SPEED*0.5)
            self.pos += self.vel * DT
            self.pos[2] = max(0.08, self.pos[2])
            self.hover_timer -= DT
            if self.hover_timer <= 0:
                self.formation        = None
                self.formation_offset = None
                self.goal             = DEPOSIT_XY
                self.state            = S_CLIMB

        elif self.state == S_CLIMB:
            # Always head for the fence centre — this makes the boid fly
            # laterally inward while rising so the return path is smooth.
            cruise_z = (FENCE_Z[0] + FENCE_Z[1]) * 0.5
            fc_x     = (FENCE_X[0] + FENCE_X[1]) * 0.5
            fc_y     = (FENCE_Y[0] + FENCE_Y[1]) * 0.5
            target_3d = np.array([fc_x, fc_y, cruise_z])
            acc = self._seek(target_3d)
            self.vel = _limit(self.vel + acc*DT, MAX_SPEED)
            self.pos += self.vel * DT
            self.pos[0] = np.clip(self.pos[0], ARENA_X[0]+0.1, ARENA_X[1]-0.1)
            self.pos[1] = np.clip(self.pos[1], ARENA_Y[0]+0.1, ARENA_Y[1]-0.1)

            # Transition only once naturally inside the fence volume — no hard snap
            if (self.pos[2] >= FENCE_Z[0] and
                    FENCE_X[0] < self.pos[0] < FENCE_X[1] and
                    FENCE_Y[0] < self.pos[1] < FENCE_Y[1]):
                self.goal  = None
                self.state = S_SWARM


# ---------------------------------------------------------------------------
# Visualisation helpers (identical to boids.py)
# ---------------------------------------------------------------------------

def _cube_faces(centre, half):
    cx, cy, cz = centre; h = half
    c = np.array([
        [cx-h,cy-h,cz-h],[cx+h,cy-h,cz-h],[cx+h,cy+h,cz-h],[cx-h,cy+h,cz-h],
        [cx-h,cy-h,cz+h],[cx+h,cy-h,cz+h],[cx+h,cy+h,cz+h],[cx-h,cy+h,cz+h],
    ])
    return [[c[0],c[1],c[2],c[3]],[c[4],c[5],c[6],c[7]],
            [c[0],c[1],c[5],c[4]],[c[2],c[3],c[7],c[6]],
            [c[0],c[3],c[7],c[4]],[c[1],c[2],c[6],c[5]]]


def _add_cube(ax, centre, half, facecolor, edgecolor="white", alpha=0.85):
    poly = Poly3DCollection(_cube_faces(centre, half),
                            facecolor=facecolor, edgecolor=edgecolor,
                            alpha=alpha, linewidth=0.5)
    ax.add_collection3d(poly)
    return poly


def _make_cylinder_polys(cx, cy, radius, height, n=20):
    theta = np.linspace(0, 2*math.pi, n, endpoint=False)
    xs = cx + radius*np.cos(theta)
    ys = cy + radius*np.sin(theta)
    faces = []
    for i in range(n):
        j = (i+1)%n
        faces.append([[xs[i],ys[i],0],[xs[j],ys[j],0],
                       [xs[j],ys[j],height],[xs[i],ys[i],height]])
    faces.append([[xs[i],ys[i],0] for i in range(n)])
    faces.append([[xs[i],ys[i],height] for i in range(n)])
    return faces


def _draw_floor_rect(ax, xmin, xmax, ymin, ymax, color, alpha=0.10, lw=1.8):
    verts = [[xmin,ymin,0],[xmax,ymin,0],[xmax,ymax,0],[xmin,ymax,0]]
    poly  = Poly3DCollection([verts], facecolor=color, edgecolor=color,
                             alpha=alpha, linewidth=lw)
    ax.add_collection3d(poly)
    xs=[xmin,xmax,xmax,xmin,xmin]; ys=[ymin,ymin,ymax,ymax,ymin]; zs=[0]*5
    line, = ax.plot(xs, ys, zs, color=color, linewidth=lw, alpha=0.9)
    return poly, line


def _draw_scene_static(ax):
    ax_lo,ax_hi = ARENA_X; ay_lo,ay_hi = ARENA_Y; D = ARENA_Z[1]-ARENA_Z[0]
    edges = [
        ([ax_lo,ax_hi],[ay_lo,ay_lo],[0,0]),([ax_lo,ax_hi],[ay_hi,ay_hi],[0,0]),
        ([ax_lo,ax_hi],[ay_lo,ay_lo],[D,D]),([ax_lo,ax_hi],[ay_hi,ay_hi],[D,D]),
        ([ax_lo,ax_lo],[ay_lo,ay_hi],[0,0]),([ax_hi,ax_hi],[ay_lo,ay_hi],[0,0]),
        ([ax_lo,ax_lo],[ay_lo,ay_hi],[D,D]),([ax_hi,ax_hi],[ay_lo,ay_hi],[D,D]),
        ([ax_lo,ax_lo],[ay_lo,ay_lo],[0,D]),([ax_hi,ax_hi],[ay_lo,ay_lo],[0,D]),
        ([ax_lo,ax_lo],[ay_hi,ay_hi],[0,D]),([ax_hi,ax_hi],[ay_hi,ay_hi],[0,D]),
    ]
    for xe,ye,ze in edges:
        ax.plot(xe, ye, ze, color="#334455", linewidth=0.7, alpha=0.45)

    _draw_floor_rect(ax, *ARENA_X, *ARENA_Y, color="#dd2222", alpha=0.08)
    _draw_floor_rect(ax, *FENCE_X, *FENCE_Y, color="#ff8800", alpha=0.12)

    # Deposit / drop zone — green rectangle
    dpx, dpy = DEPOSIT_XY
    _draw_floor_rect(ax, dpx-DEPOSIT_S, dpx+DEPOSIT_S,
                         dpy-DEPOSIT_S, dpy+DEPOSIT_S,
                         color="#00cc44", alpha=0.22)
    ax.text(dpx, dpy, 0.06, "DROP", color="#00cc44",
            fontsize=8, ha="center", va="bottom", alpha=0.9)

    for fx in FENCE_X:
        for fy in FENCE_Y:
            ax.plot([fx,fx],[fy,fy],list(FENCE_Z),
                    color="#ff8800", linewidth=0.8, alpha=0.35, linestyle="--")

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run():
    cfg            = load_config()
    robot_names    = cfg.get("robots", [])
    obstacle_names = cfg.get("obstacles", [])
    if not robot_names:
        print("No robots in config.yaml"); return

    rng = random.Random(42)
    boids      = []
    formations = []
    for name in robot_names:
        x = rng.uniform(FENCE_X[0]+1.0, FENCE_X[1]-1.0)
        y = rng.uniform(FENCE_Y[0]+0.5, FENCE_Y[1]-0.5)
        z = rng.uniform(FENCE_Z[0]+0.1, FENCE_Z[1]-0.1)
        boids.append(Boid(name, x, y, z))

    adversaries = []
    starts = [(-7,-3),(7,3),(-7,3),(7,-3)]
    for i, name in enumerate(obstacle_names):
        sx, sy = starts[i % len(starts)]
        adversaries.append(Adversary(name, sx, sy))

    # ---- figure -----------------------------------------------------------
    fig = plt.figure(figsize=(13, 8), facecolor="#ffffff")
    ax  = fig.add_subplot(111, projection="3d")
    ax.set_facecolor("#ffffff")
    ax.set_xlim(ARENA_X); ax.set_ylim(ARENA_Y); ax.set_zlim(ARENA_Z)
    ax.set_box_aspect([1, 0.5, 0.5])
    ax.set_xlabel("x (m)", color="#aaaaaa", labelpad=6)
    ax.set_ylabel("y (m)", color="#aaaaaa", labelpad=6)
    ax.set_zlabel("z (m)", color="#aaaaaa", labelpad=6)
    ax.tick_params(colors="#666688", labelsize=7)
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.fill = False; pane.set_edgecolor("#1e2a3a")
    ax.set_title("Boids — L-click: adversary | R-click: send boid | R-drag: formation",
                 color="white", fontsize=11, pad=10)
    ax.view_init(elev=28, azim=-60)

    _draw_scene_static(ax)

    trail_lines = [
        ax.plot([], [], [], alpha=0.5, linewidth=0.9)[0]
        for _ in boids
    ]
    _dynamic = []

    legend_elems = [
        mpatches.Patch(facecolor="#56a960", edgecolor="white", label="Robot (swarm)"),
        mpatches.Patch(facecolor="#00ccff", edgecolor="white", label="Robot (on mission)"),
        Line2D([0],[0], color="#11ff00", linewidth=1.5,           label="Swarm trail"),
        Line2D([0],[0], color="#00ccff", linewidth=1.5,           label="Mission trail"),
        mpatches.Patch(facecolor="#cc2233", edgecolor="white",    label="Adversary"),
        mpatches.Patch(facecolor="#ff8800", edgecolor="#ff8800",
                       alpha=0.5, label="Guard zone"),
        mpatches.Patch(facecolor="#dd2222", edgecolor="#dd2222",
                       alpha=0.5, label="Arena boundary"),
    ]
    ax.legend(handles=legend_elems, loc="upper left",
              facecolor="#1a1a2e", edgecolor="#555577", labelcolor="white", fontsize=7)

    time_text   = ax.text2D(0.02, 0.96, "", transform=ax.transAxes,
                            color="#aaaaaa", fontsize=8)
    status_text = ax.text2D(0.02, 0.92, "", transform=ax.transAxes,
                            color="#88aaff", fontsize=7)

    # ---- shared mutable state for click events ----------------------------
    click_state = {
        "adv_target":      None,   # (x, y) — floor marker for adversary target
        "boid_target":     None,   # (x, y) — floor marker for boid goal
        "boid_name":       None,
        "invalid_flash":   0.0,   # countdown timer for invalid-goal flash
        "invalid_pos":     None,  # (x, y) of the rejected goal
        "drag_start":      None,  # (fx, fy) floor position where right-drag started
        "drag_end":        None,  # (fx, fy) current floor position during drag
    }
    _press = {}   # "x", "y", "btn", "floor"

    # ---- click / drag handlers --------------------------------------------
    def on_press(event):
        _press["x"]   = event.x
        _press["y"]   = event.y
        _press["btn"] = event.button
        if event.button == 3:                          # capture floor on press
            _press["floor"] = click_to_floor(event, ax)

    def on_motion(event):
        if _press.get("btn") != 3:
            return
        floor0 = _press.get("floor")
        if floor0 is None:
            return
        moved = np.hypot(event.x - _press.get("x", event.x),
                         event.y - _press.get("y", event.y))
        if moved > 20:
            xy = click_to_floor(event, ax)
            if xy:
                click_state["drag_start"] = floor0
                click_state["drag_end"]   = xy

    def on_release(event):
        if "x" not in _press:
            return
        moved      = np.hypot(event.x - _press["x"], event.y - _press["y"])
        btn        = _press.get("btn", event.button)
        press_floor = _press.get("floor")
        _press.clear()

        # ---- RIGHT-CLICK DRAG → formation --------------------------------
        if moved > 20 and btn == 3:
            start = click_state.get("drag_start") or press_floor
            end   = click_state.get("drag_end")
            click_state["drag_start"] = None
            click_state["drag_end"]   = None
            if start and end:
                x1, y1 = start
                x2, y2 = end
                corners = [(x1,y1),(x2,y1),(x2,y2),(x1,y2)]
                # Validate all corners inside guard zone
                valid = all(FENCE_X[0] <= cx <= FENCE_X[1] and
                            FENCE_Y[0] <= cy <= FENCE_Y[1]
                            for cx, cy in corners)
                if not valid:
                    click_state["invalid_flash"] = 1.0
                    click_state["invalid_pos"]   = ((x1+x2)/2, (y1+y2)/2)
                    return
                # Pick 4 nearest free boids (one per corner, no repeats)
                free = [b for b in boids
                        if b.state == S_SWARM]
                if len(free) < 4:
                    free = sorted(boids,
                                  key=lambda b: b.state == S_SWARM,
                                  reverse=True)[:4]
                if len(free) < 4:
                    return
                chosen = []
                used   = set()
                for cx, cy in corners:
                    pt   = np.array([cx, cy])
                    best = min((b for b in free if id(b) not in used),
                               key=lambda b: np.linalg.norm(b.pos[:2] - pt),
                               default=None)
                    if best is None:
                        break
                    chosen.append(best)
                    used.add(id(best))
                if len(chosen) == 4:
                    formations.append(Formation(corners, chosen))
            return

        # ---- LEFT DRAG → matplotlib rotation, ignore ---------------------
        if moved > 20:
            click_state["drag_start"] = None
            click_state["drag_end"]   = None
            return

        # ---- SINGLE CLICK ------------------------------------------------
        xy = click_to_floor(event, ax)
        if xy is None:
            return
        gx = float(np.clip(xy[0], ARENA_X[0]+0.3, ARENA_X[1]-0.3))
        gy = float(np.clip(xy[1], ARENA_Y[0]+0.3, ARENA_Y[1]-0.3))

        if btn == 1:                                   # LEFT — direct adversary
            for adv in adversaries:
                adv.set_target(gx, gy)
            click_state["adv_target"] = (gx, gy)

        elif btn == 3:                                 # RIGHT — send a boid
            if not (FENCE_X[0] <= gx <= FENCE_X[1] and
                    FENCE_Y[0] <= gy <= FENCE_Y[1]):
                click_state["invalid_flash"] = 1.0
                click_state["invalid_pos"]   = (gx, gy)
            else:
                click_xy = np.array([gx, gy])
                free     = [b for b in boids if b.state == S_SWARM]
                pool     = free if free else boids
                chosen   = min(pool, key=lambda b: np.linalg.norm(b.pos[:2] - click_xy))
                chosen.goal  = (gx, gy)
                chosen.state = S_FLYTO
                click_state["boid_target"] = (gx, gy)
                click_state["boid_name"]   = chosen.name

    fig.canvas.mpl_connect("button_press_event",   on_press)
    fig.canvas.mpl_connect("button_release_event", on_release)
    fig.canvas.mpl_connect("motion_notify_event",  on_motion)

    # ---- animation --------------------------------------------------------
    def animate(frame):
        for adv in adversaries:
            adv.update(boids)
        for b in boids:
            others = [o for o in boids if o is not b]
            b.update(others, adversaries)

        # Update formations, prune finished ones
        for f in formations:
            f.update()
        formations[:] = [f for f in formations if not f.is_done]

        # Remove old dynamic artists
        for artist in _dynamic:
            try: artist.remove()
            except Exception: pass
        _dynamic.clear()

        # --- trails --------------------------------------------------------
        for b, tl in zip(boids, trail_lines):
            on_mission = b.state != S_SWARM
            tl.set_color("#00ccff" if on_mission else "#76c01b")
            if len(b.trail) > 1:
                t = np.array(b.trail)
                tl.set_data(t[:,0], t[:,1])
                tl.set_3d_properties(t[:,2])

        # --- robot cubes ---------------------------------------------------
        for b in boids:
            on_mission = b.state != S_SWARM
            color  = "#00ccff" if on_mission else "#33cc44"
            edge   = "#aaffff" if on_mission else "#aaffaa"
            alpha  = 0.95      if on_mission else 0.85
            poly   = _add_cube(ax, b.pos, CUBE_S, color, edgecolor=edge, alpha=alpha)
            _dynamic.append(poly)

            # Velocity arrow
            if np.linalg.norm(b.vel) > 0.05:
                dv  = _norm(b.vel) * CUBE_S * 3.0
                arr = ax.quiver(b.pos[0], b.pos[1], b.pos[2],
                                dv[0], dv[1], dv[2],
                                color="#aaffff" if on_mission else "#88ffaa",
                                length=1.0, normalize=False,
                                arrow_length_ratio=0.4, linewidth=0.9)
                _dynamic.append(arr)

            # Hover countdown ring
            if b.state == S_HOVER:
                prog   = b.hover_timer / HOVER_TIME
                theta  = np.linspace(0, 2*math.pi*prog, 40)
                ring,  = ax.plot(b.pos[0] + 0.4*np.cos(theta),
                                 b.pos[1] + 0.4*np.sin(theta),
                                 np.full_like(theta, b.pos[2]+0.3),
                                 color="#00ccff", alpha=0.7, linewidth=1.5)
                _dynamic.append(ring)

        # --- adversary cylinders -------------------------------------------
        for adv in adversaries:
            faces = _make_cylinder_polys(adv.pos2[0], adv.pos2[1],
                                         CYL_RADIUS, CYL_HEIGHT)
            # Pulse red when in GOTO mode
            cyl_color = "#ff4400" if adv.mode == A_GOTO else "#cc2233"
            cyl = Poly3DCollection(faces, facecolor=cyl_color,
                                   edgecolor="#ff6666", alpha=0.85, linewidth=0.5)
            ax.add_collection3d(cyl)
            _dynamic.append(cyl)

            # Avoidance radius shadow
            theta = np.linspace(0, 2*math.pi, 40)
            sx = adv.pos2[0] + AVOID_RADIUS*np.cos(theta)
            sy = adv.pos2[1] + AVOID_RADIUS*np.sin(theta)
            shd, = ax.plot(sx, sy, np.zeros_like(sx),
                           color="#cc2233", alpha=0.15, linewidth=0.8)
            _dynamic.append(shd)

            # Name label
            lbl = ax.text(adv.pos2[0], adv.pos2[1], CYL_HEIGHT+0.15,
                          adv.name, color="#ff6677", fontsize=7,
                          ha="center", va="bottom")
            _dynamic.append(lbl)

            # Arrow toward target
            if adv.mode == A_GOTO and adv.target is not None:
                diff = adv.target - adv.pos2
                alen = np.linalg.norm(diff)
                if alen > 0.3:
                    arr = ax.quiver(adv.pos2[0], adv.pos2[1], CYL_HEIGHT*0.5,
                                    diff[0], diff[1], 0,
                                    color="#ff4400", length=1.0, normalize=True,
                                    arrow_length_ratio=0.25, linewidth=1.2)
                    _dynamic.append(arr)

        # --- floor markers -------------------------------------------------
        # Adversary target: red X
        if click_state["adv_target"]:
            gx, gy = click_state["adv_target"]
            pulse  = 0.3 + 0.15*math.sin(frame * 0.3)
            for dx, dy in [(1,1),(1,-1),(-1,1),(-1,-1)]:
                ln, = ax.plot([gx, gx+dx*pulse], [gy, gy+dy*pulse], [0.02, 0.02],
                              color="#ff4400", linewidth=2.0, alpha=0.85)
                _dynamic.append(ln)

        # Boid goal: cyan crosshair + vertical beam
        if click_state["boid_target"]:
            gx, gy = click_state["boid_target"]
            r      = 0.4
            for dx, dy in [(r,0),(-r,0),(0,r),(0,-r)]:
                ln, = ax.plot([gx, gx+dx], [gy, gy+dy], [0.02, 0.02],
                              color="#00ccff", linewidth=1.5, alpha=0.7)
                _dynamic.append(ln)
            # Vertical beam up to fence base
            beam, = ax.plot([gx, gx], [gy, gy], [0, FENCE_Z[0]],
                            color="#00ccff", linewidth=0.8,
                            alpha=0.35, linestyle=":")
            _dynamic.append(beam)
            # Clear marker if the assigned boid has returned to swarm
            if click_state["boid_name"]:
                named = next((b for b in boids if b.name==click_state["boid_name"]), None)
                if named and named.state == S_SWARM and named.goal is None:
                    click_state["boid_target"] = None
                    click_state["boid_name"]   = None

        # --- drag preview rectangle (right-click drag in progress) ---------
        ds = click_state.get("drag_start")
        de = click_state.get("drag_end")
        if ds and de:
            x1, y1 = ds; x2, y2 = de
            xs = [x1, x2, x2, x1, x1]
            ys = [y1, y1, y2, y2, y1]
            zs = [0.04]*5
            ln, = ax.plot(xs, ys, zs, color="#ffffff", linewidth=1.4,
                          alpha=0.55, linestyle="--")
            _dynamic.append(ln)

        # --- active formation boxes ----------------------------------------
        for f in formations:
            # The carried rectangle projected on floor at cruise altitude
            cruise_z = (FENCE_Z[0] + FENCE_Z[1]) * 0.5
            cx, cy   = f.centroid
            pts      = [(cx + b.formation_offset[0],
                         cy + b.formation_offset[1]) for b in f.members
                        if b.formation_offset is not None]
            if len(pts) < 4:
                continue
            # Draw edges: 0-1, 1-2, 2-3, 3-0
            order = [0, 1, 2, 3, 0]
            for i in range(4):
                p0 = pts[order[i]]
                p1 = pts[order[i+1]]
                zv = cruise_z if f.phase in ("carrying",) else 0.04
                ln, = ax.plot([p0[0], p1[0]], [p0[1], p1[1]], [zv, zv],
                              color="#aaffaa", linewidth=1.4, alpha=0.7,
                              linestyle="-")
                _dynamic.append(ln)
            # Centroid dot
            dot, = ax.plot([cx], [cy], [cruise_z if f.phase=="carrying" else 0.04],
                           "o", color="#00ff88", markersize=5, alpha=0.8)
            _dynamic.append(dot)
            # Phase label
            lbl = ax.text(cx, cy, cruise_z + 0.15,
                          f"form:{f.phase}", color="#aaffaa",
                          fontsize=6, ha="center", va="bottom")
            _dynamic.append(lbl)

        # --- invalid goal flash --------------------------------------------
        if click_state["invalid_flash"] > 0 and click_state["invalid_pos"]:
            gx, gy = click_state["invalid_pos"]
            alpha  = min(1.0, click_state["invalid_flash"])
            # Bold red X on the floor
            s = 0.6
            for dx, dy in [(s,s),(s,-s),(-s,s),(-s,-s)]:
                ln, = ax.plot([gx-dx*0.5, gx+dx*0.5],
                              [gy-dy*0.5, gy+dy*0.5],
                              [0.02, 0.02],
                              color="#ff0000", linewidth=2.5, alpha=alpha)
                _dynamic.append(ln)
            # "INVALID" text above the marker
            lbl = ax.text(gx, gy, 0.3, "INVALID",
                          color="#ff4444", fontsize=8, ha="center",
                          va="bottom", alpha=alpha)
            _dynamic.append(lbl)
            click_state["invalid_flash"] -= DT
            if click_state["invalid_flash"] <= 0:
                click_state["invalid_pos"] = None

        # --- status text ---------------------------------------------------
        on_mission = [b for b in boids if b.state != S_SWARM]
        if on_mission:
            b   = on_mission[0]
            msg = f"{b.name}: {b.state}"
            if b.state == S_HOVER:
                msg += f"  ({b.hover_timer:.1f} s)"
        else:
            msg = "all boids swarming"
        status_text.set_text(msg)
        time_text.set_text(f"t = {frame*DT:.1f} s  |  boids: {len(boids)}")

        return trail_lines + _dynamic + [time_text, status_text]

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
