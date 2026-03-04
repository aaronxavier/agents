"""Minimal Crazyflie controller — arm, takeoff, goto, land via ROS2 services."""

import os
import time

import yaml
import rclpy
from rclpy.node import Node
from crazyflie_interfaces.srv import Arm, Takeoff, Land, GoTo


def load_config(path=None):
    if path is None:
        path = os.path.join(os.path.dirname(__file__), "config.yaml")
    with open(path) as f:
        return yaml.safe_load(f)


class CrazyflieController(Node):
    def __init__(self, cf_name: str):
        super().__init__(f"{cf_name}_controller")
        self.cf = cf_name

        self.arm_cli = self.create_client(Arm, f"/{cf_name}/arm")
        self.takeoff_cli = self.create_client(Takeoff, f"/{cf_name}/takeoff")
        self.land_cli = self.create_client(Land, f"/{cf_name}/land")
        self.goto_cli = self.create_client(GoTo, f"/{cf_name}/go_to")

        for name, cli in [("arm", self.arm_cli), ("takeoff", self.takeoff_cli),
                          ("land", self.land_cli), ("go_to", self.goto_cli)]:
            self.get_logger().info(f"Waiting for /{cf_name}/{name} ...")
            cli.wait_for_service()
        self.get_logger().info("All services ready.")

    # -- helpers -----------------------------------------------------------

    def _call(self, client, request):
        future = client.call_async(request)
        rclpy.spin_until_future_complete(self, future)
        return future.result()

    def _duration(self, sec: float):
        from builtin_interfaces.msg import Duration
        d = Duration()
        d.sec = int(sec)
        d.nanosec = int((sec - int(sec)) * 1e9)
        return d

    # -- commands ----------------------------------------------------------

    def arm(self):
        req = Arm.Request()
        req.arm = True
        self.get_logger().info("Arming …")
        return self._call(self.arm_cli, req)

    def takeoff(self, height: float = 1.0, duration: float = 3.0):
        req = Takeoff.Request()
        req.group_mask = 0
        req.height = float(height)
        req.duration = self._duration(duration)
        self.get_logger().info(f"Takeoff to {height} m …")
        return self._call(self.takeoff_cli, req)

    def goto(self, x: float, y: float, z: float, yaw: float = 0.0,
             duration: float = 3.0, relative: bool = False):
        req = GoTo.Request()
        req.group_mask = 0
        req.relative = relative
        req.goal.x = float(x)
        req.goal.y = float(y)
        req.goal.z = float(z)
        req.yaw = float(yaw)
        req.duration = self._duration(duration)
        self.get_logger().info(f"GoTo ({x}, {y}, {z}) …")
        return self._call(self.goto_cli, req)

    def land(self, height: float = 0.0, duration: float = 3.0):
        req = Land.Request()
        req.group_mask = 0
        req.height = float(height)
        req.duration = self._duration(duration)
        self.get_logger().info("Landing …")
        return self._call(self.land_cli, req)


def main():
    cfg = load_config()
    robots = cfg.get("robots", [])
    waypoints = cfg.get("waypoints", [])
    if not robots:
        print("No robots listed in config.yaml")
        return
    if not waypoints:
        print("No waypoints listed in config.yaml")
        return

    rclpy.init()
    try:
        for cf_name in robots:
            ctrl = CrazyflieController(cf_name)

            #ctrl.arm()
            ctrl.takeoff(height=1.0, duration=3.0)
            time.sleep(3.0)

            # for i, wp in enumerate(waypoints, 1):
            #     x = float(wp["x"])
            #     y = float(wp["y"])
            #     z = float(wp["z"])
            #     yaw = float(wp.get("yaw", 0.0))
            #     dur = float(wp.get("duration", 3.0))
            #     ctrl.get_logger().info(f"Waypoint {i}/{len(waypoints)}")
            #     ctrl.goto(x=x, y=y, z=z, yaw=yaw, duration=dur)
            #     time.sleep(dur)

            ctrl.land(height=0.0, duration=3.0)
            time.sleep(3.0)
            ctrl.get_logger().info("Done.")

            ctrl.destroy_node()
    except KeyboardInterrupt:
        pass
    finally:
        rclpy.shutdown()
        print("Done.")


if __name__ == "__main__":
    main()
