"""Find the G1's left foot two ways and check they agree (Robotics Foundations, Week 4).

1. Ask tf2 directly for world -> left_ankle_roll_link.
2. Ask for world -> pelvis and pelvis -> left_ankle_roll_link, and multiply the two 4x4 transforms yourself.
"""
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.time import Time
from tf2_ros import Buffer, TransformListener

FOOT = "left_ankle_roll_link"


def quat_to_matrix(x, y, z, w):
    """3x3 rotation matrix from a unit quaternion. ROS orders quaternions x, y, z, w.

    TODO (Week 4 Step 4): replace the identity matrix with the formula from the guide.
    """
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])

def to_matrix(tf):
    """4x4 homogeneous transform from a geometry_msgs/TransformStamped."""
    t, q = tf.transform.translation, tf.transform.rotation
    T = np.eye(4)
    T[:3, :3] = quat_to_matrix(q.x, q.y, q.z, q.w)
    T[:3, 3] = [t.x, t.y, t.z]
    return T


class FootFinder(Node):
    def __init__(self):
        super().__init__("foot_finder")
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        self.create_timer(1.0, self.check)

    def check(self):
        try:
            direct = self.buffer.lookup_transform("world", FOOT, Time())
            world_pelvis = self.buffer.lookup_transform("world", "pelvis", Time())
            pelvis_foot = self.buffer.lookup_transform("pelvis", FOOT, Time())
        except Exception as e:  # tf2 needs a moment after start-up
            self.get_logger().info(f"waiting for transforms: {e}")
            return
        mine = to_matrix(world_pelvis) @ to_matrix(pelvis_foot)
        p = direct.transform.translation
        tf2_pos = np.array([p.x, p.y, p.z])
        diff = 1000 * np.linalg.norm(mine[:3, 3] - tf2_pos)
        self.get_logger().info(
            f"foot in world: tf2 {np.round(tf2_pos, 3)}  mine {np.round(mine[:3, 3], 3)}  difference {diff:.1f} mm")


def main():
    rclpy.init()
    node = FootFinder()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):   # Ctrl+C, or the launch file stopping
        pass
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
