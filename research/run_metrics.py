"""Measure one run from ROS messages, live or from rosbag2 in recorded order."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from rosidl_runtime_py.utilities import get_message

from analyze_bag import ODOM, TOPICS, messages, ns, timing

CHANNELS = {ODOM: TOPICS[ODOM], '/clock': TOPICS['/clock'], '/plan': 'nav_msgs/msg/Path',
            '/mbf_global_costmap': 'nav2_msgs/msg/Costmap', '/collision': 'std_msgs/msg/Bool'}


class Run:
    def __init__(self, output, goal, tolerance, obstacle):
        self.output = output
        self.goal = goal
        self.tolerance = tolerance
        self.obstacle = obstacle
        self.clock = self.start = self.arrival = self.detected = self.changed = None
        self.plan_hits = self.contact = self.last_xy = self.pause = None
        self.contacts = self.stops = self.length = 0
        self.moving = False
        self.stamps = []
        self.last_grid = None
        self.path = []

    def crosses(self, points):
        x, y, radius = self.obstacle
        for a, b in zip(points, points[1:]):
            dx, dy = b.x - a.x, b.y - a.y
            scale = dx*dx + dy*dy
            t = ((x-a.x)*dx + (y-a.y)*dy)/scale if scale else 0
            t = min(1., max(0., t))
            if math.hypot(a.x + t*dx - x, a.y + t*dy - y) <= radius:
                return True
        return False

    def feed(self, topic, msg):
        if topic == '/clock':
            now = ns(msg.clock)
            if self.clock is not None and now < self.clock:
                raise ValueError('Split trials at simulation time reset')
            self.clock = now
            return
        if self.clock is None:
            return
        if topic == '/collision':
            self.contacts += int(msg.data and not self.contact)
            self.contact = msg.data
            return
        if msg.header.frame_id != 'odom':
            raise ValueError(f'Expected odom on {topic}')
        if topic == ODOM:
            p = msg.pose.pose.position
            xy = (p.x, p.y)
            if self.start is None:
                self.start = self.clock
            if self.last_xy is not None:
                self.length += math.dist(xy, self.last_xy)
            self.last_xy = xy
            self.path.append((self.clock, *xy))
            if self.arrival is None and math.dist(xy, self.goal) <= self.tolerance:
                self.arrival = self.clock
            v = msg.twist.twist.linear
            if math.hypot(v.x, v.y) >= .05:
                self.moving = True
                self.pause = None
            elif self.moving and self.arrival is None:
                if self.pause is None:
                    self.pause = self.clock
                if self.clock - self.pause >= 10**9:
                    self.stops += 1
                    self.moving = False
        elif topic == '/mbf_global_costmap':
            m = msg.metadata
            if abs(m.origin.orientation.w) < .999999 or m.resolution <= 0:
                raise ValueError('Expected axis-aligned odom grid')
            self.stamps.append(ns(m.update_time))
            data = np.frombuffer(msg.data, dtype=np.uint8).reshape(m.size_y, m.size_x)
            self.last_grid = dict(cost=data, origin=[m.origin.position.x, m.origin.position.y],
                                  resolution=m.resolution, clock_ns=self.clock)
            if len(self.stamps) == 1:
                np.savez_compressed(self.output / 'start.npz', **self.last_grid)
            if self.obstacle and self.detected is None:
                x, y, _ = self.obstacle
                col = math.floor((x-m.origin.position.x)/m.resolution)
                row = math.floor((y-m.origin.position.y)/m.resolution)
                if 0 <= row < m.size_y and 0 <= col < m.size_x and data[row,col] == 254:
                    self.detected = self.clock
                    np.savez_compressed(self.output / 'detected.npz', **self.last_grid)
        elif topic == '/plan' and self.obstacle and len(msg.poses) >= 2:
            points = [pose.pose.position for pose in msg.poses]
            if math.dist((points[-1].x, points[-1].y), self.goal) > self.tolerance:
                return
            hits = self.crosses(points)
            if self.detected is None:
                self.plan_hits = hits
            elif self.plan_hits and not hits and self.changed is None:
                self.changed = self.clock
                np.savez_compressed(self.output / 'changed.npz', **self.last_grid)

    def finish(self):
        delay = None if self.changed is None else (self.changed-self.detected)/1e9
        duration = None if self.arrival is None else (self.arrival-self.start)/1e9
        result = dict(map_updates=timing(self.stamps), goal=self.goal, tolerance_m=self.tolerance,
                      obstacle=self.obstacle, detection_ns=self.detected, plan_change_ns=self.changed,
                      replan_s=delay, arrival_s=duration, odom_samples=len(self.path),
                      distance_m=self.length if len(self.path)>1 else None,
                      pauses=self.stops if self.path else None,
                      contacts=self.contacts if self.contact is not None else None)
        if self.last_grid:
            np.savez_compressed(self.output / 'end.npz', **self.last_grid)
        if self.path:
            np.savetxt(self.output / 'track.csv', self.path, delimiter=',', header='clock_ns,x,y',
                       fmt=['%.0f','%.6f','%.6f'], comments='')
        (self.output / 'metrics.json').write_text(json.dumps(result, indent=2, allow_nan=False))
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--bag', type=Path)
    parser.add_argument('--goal', nargs=2, type=float, required=True)
    parser.add_argument('--tolerance', type=float, required=True)
    parser.add_argument('--obstacle', nargs=3, type=float, metavar=('X','Y','R'))
    args = parser.parse_args()
    if args.tolerance <= 0 or (args.obstacle and args.obstacle[2] <= 0):
        parser.error('Positive radii required')
    args.output.mkdir(parents=True)
    run = Run(args.output, args.goal, args.tolerance, args.obstacle)
    if args.bag:
        for topic, msg, _ in messages(args.bag, CHANNELS):
            run.feed(topic, msg)
    else:
        import rclpy
        from rclpy.qos import qos_profile_sensor_data
        rclpy.init()
        node = rclpy.create_node('offroad_metrics')
        for topic, kind in CHANNELS.items():
            node.create_subscription(get_message(kind), topic,
                                     lambda msg, t=topic: run.feed(t, msg), qos_profile_sensor_data)
        try:
            rclpy.spin(node)
        except KeyboardInterrupt:
            pass
        finally:
            node.destroy_node()
            rclpy.try_shutdown()
    print(run.finish())


if __name__ == '__main__':
    main()
