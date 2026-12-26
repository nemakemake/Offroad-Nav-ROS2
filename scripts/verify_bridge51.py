"""CPU exercise of the read-only diagnostics in one isolated ROS domain."""
import os
os.environ['ROS_AUTOMATIC_DISCOVERY_RANGE'] = 'LOCALHOST'
os.environ.setdefault('ROS_DOMAIN_ID', '96')

from check_isaac51 import check
import rclpy
from geometry_msgs.msg import TransformStamped, Twist
from nav_msgs.msg import Odometry
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import PointCloud2, Imu
from sensor_msgs_py.point_cloud2 import create_cloud_xyz32
from tf2_ros import TransformBroadcaster


def main():
    rclpy.init()
    node = rclpy.create_node('synthetic_isaac51')
    tf = TransformBroadcaster(node)
    clock = node.create_publisher(Clock, '/clock', 5)
    lidar = node.create_publisher(PointCloud2, '/ouster/points', 5)
    odom = node.create_publisher(Odometry, '/imu/odometry', 5)
    imu = node.create_publisher(Imu, '/ouster/imu', 5)
    node.create_subscription(Twist, '/cmd_vel', lambda _: None, 1)
    def tick():
        stamp = node.get_clock().now().to_msg()
        clock.publish(Clock(clock=stamp))
        for parent, child in [('odom', 'base_link'), ('base_link', 'os_sensor')]:
            t = TransformStamped()
            t.header.stamp = stamp
            t.header.frame_id = parent
            t.child_frame_id = child
            t.transform.rotation.w = 1.
            tf.sendTransform(t)
        msg = Odometry(child_frame_id='base_link')
        msg.header.stamp = stamp
        msg.header.frame_id = 'odom'
        odom.publish(msg)
        msg.header.frame_id = 'os_imu'
        imu.publish(Imu(header=msg.header))
        msg.header.frame_id = 'os_sensor'
        lidar.publish(create_cloud_xyz32(msg.header, [(1., i*.01, -.5) for i in range(128)]))
    node.create_timer(.1, tick)
    try:
        results = check(node, 8.)
        print(results)
        assert all(results.values())
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
