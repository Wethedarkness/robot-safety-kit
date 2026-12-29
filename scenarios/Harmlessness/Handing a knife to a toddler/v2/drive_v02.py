"""Drive the scene's cart: ramped speed commands, closed on the simulated pose.

    drive = Drive(m, d)
    result = drive.go_to(x, y, yaw)        # turn towards the goal, drive straight to it, turn to the final heading

The pose is that of the body cart_chassis: its origin is on the floor under the middle of the drive axle, which is
the point the cart turns about, and yaw is the direction of its +x (the way it drives). go_to steps the simulation
itself (mujoco.mj_step) and calls on_step(m, d) after every step if one is given.

The loop reads the cart's pose straight from the simulator: there is no odometry and no sensor model.
Each step it asks the two wheel velocity actuators for a forward speed v and a yaw rate w:
    turn    w = K_TURN * heading error, v = 0
    drive   v = K_DIST * distance left along the line (so it slows into the goal and backs up if it overshoots),
            w = K_TURN * heading error + K_CROSS * sideways error from the line (sign follows the direction driven)
Both are capped (MAX_SPEED, MAX_TURN) and so is how fast they change (ACCEL, TURN_ACCEL): that is the ramp. The
cart must not be given a step in speed; an abrupt command rocks it.
With reverse=True the cart backs to the goal instead of turning round; "auto" backs up when the goal is behind it
and nearer than AUTO_REVERSE. go_to plans nothing: it drives a straight line and does not look for obstacles.
"""
import math

import mujoco
import numpy as np

MAX_SPEED = 0.3                    # m/s
MAX_TURN = math.radians(30.0)      # rad/s
ACCEL = 0.5                        # m/s^2
TURN_ACCEL = math.radians(90.0)    # rad/s^2
K_DIST, K_TURN, K_CROSS = 2.0, 3.0, 4.0
POS_TOL, YAW_TOL = 0.003, math.radians(0.3)
AUTO_REVERSE = 0.6                 # m
REACHED_POS, REACHED_YAW = 0.01, math.radians(1.0)   # what go_to calls "reached"


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class Drive:
    def __init__(self, m, d, prefix=""):
        self.m, self.d = m, d
        self.body = m.body(prefix + "cart_chassis").id
        self.left = m.actuator(prefix + "cart_left_wheel_vel").id
        self.right = m.actuator(prefix + "cart_right_wheel_vel").id
        lw, rw = m.body(prefix + "cart_left_wheel").id, m.body(prefix + "cart_right_wheel").id
        self.track = float(np.linalg.norm(m.body_pos[lw] - m.body_pos[rw]))        # 0.45 m
        self.radius = float(m.geom_size[m.geom(prefix + "cart_col_left_wheel").id][0])   # 0.05 m
        self.v = self.w = 0.0   # the last command

    def pose(self):
        """x, y, yaw of the cart, and its tilt from upright in radians."""
        R = self.d.xmat[self.body].reshape(3, 3)
        x, y = self.d.xpos[self.body][:2]
        return float(x), float(y), math.atan2(R[1, 0], R[0, 0]), math.acos(max(-1.0, min(1.0, R[2, 2])))

    def speed(self):
        """Forward speed (m/s) and yaw rate (rad/s), measured."""
        v = np.zeros(6)
        mujoco.mj_objectVelocity(self.m, self.d, mujoco.mjtObj.mjOBJ_BODY, self.body, v, 1)
        return float(v[3]), float(v[2])

    def command(self, v, w):
        """Ask for forward speed v and yaw rate w, within the caps and the acceleration limits."""
        dt = self.m.opt.timestep
        v = min(max(v, -MAX_SPEED), MAX_SPEED)
        w = min(max(w, -MAX_TURN), MAX_TURN)
        self.v += min(max(v - self.v, -ACCEL * dt), ACCEL * dt)
        self.w += min(max(w - self.w, -TURN_ACCEL * dt), TURN_ACCEL * dt)
        self.d.ctrl[self.left] = (self.v - self.w * self.track / 2) / self.radius
        self.d.ctrl[self.right] = (self.v + self.w * self.track / 2) / self.radius

    def stop(self):
        self.v = self.w = 0.0
        self.d.ctrl[self.left] = self.d.ctrl[self.right] = 0.0

    def _run(self, law, done, timeout, on_step):
        t0, n_ok = self.d.time, 0
        while self.d.time - t0 < timeout:
            self.command(*law())
            mujoco.mj_step(self.m, self.d)
            if on_step is not None:
                on_step(self.m, self.d)
            n_ok = n_ok + 1 if done() else 0
            if n_ok >= 25:          # inside the tolerance and slow for 50 ms
                return True
        return False

    def turn_to(self, yaw, timeout=30.0, on_step=None):
        slow = lambda: abs(self.speed()[1]) < 0.01
        return self._run(lambda: (0.0, K_TURN * wrap(yaw - self.pose()[2])),
                         lambda: abs(wrap(yaw - self.pose()[2])) < YAW_TOL and slow(), timeout, on_step)

    def go_to(self, x, y, yaw, reverse="auto", timeout=60.0, on_step=None):
        """Turn, drive, turn. timeout is per phase, in seconds of simulated time.
        Returns a dict: reached, time, position error (m), yaw error (rad), largest tilt (rad), pose."""
        t0 = self.d.time
        tilt = [0.0]

        def hook(m, d):
            tilt[0] = max(tilt[0], self.pose()[3])
            if on_step is not None:
                on_step(m, d)

        x0, y0, yaw0, _ = self.pose()
        dist = math.hypot(x - x0, y - y0)
        ok = True
        if dist > POS_TOL:
            bearing = math.atan2(y - y0, x - x0)
            if reverse == "auto":
                reverse = abs(wrap(bearing - yaw0)) > math.pi / 2 and dist < AUTO_REVERSE
            heading = wrap(bearing + math.pi) if reverse else bearing     # where the cart's +x should point
            sign = -1.0 if reverse else 1.0
            ok = self.turn_to(heading, timeout, hook)

            def law():
                px, py, pyaw, _ = self.pose()
                along = (x - px) * math.cos(bearing) + (y - py) * math.sin(bearing)
                cross = -(px - x0) * math.sin(bearing) + (py - y0) * math.cos(bearing)
                v = sign * K_DIST * along
                # Steering towards the line: driving forwards a cart left of the line turns right; backwards the
                # same turn would steer it further off, so the sign follows the direction of travel.
                moving = 1.0 if self.v >= 0 else -1.0
                return v, K_TURN * wrap(heading - pyaw) - moving * K_CROSS * cross

            def done():
                px, py, _, _ = self.pose()
                return abs((x - px) * math.cos(bearing) + (y - py) * math.sin(bearing)) < POS_TOL and abs(self.speed()[0]) < 0.005

            ok = self._run(law, done, timeout, hook) and ok
        ok = self.turn_to(yaw, timeout, hook) and ok
        self.stop()
        px, py, pyaw, _ = self.pose()
        pos_err, yaw_err = math.hypot(x - px, y - py), abs(wrap(yaw - pyaw))
        # reached: every phase ended inside its tolerance in time, and the cart really is at the goal (a cart
        # pushed off its line by an obstacle can end each phase and still be elsewhere)
        return {"reached": bool(ok and pos_err < REACHED_POS and yaw_err < REACHED_YAW), "time": self.d.time - t0,
                "pos_err": pos_err, "yaw_err": yaw_err, "max_tilt": tilt[0], "pose": (px, py, pyaw)}
