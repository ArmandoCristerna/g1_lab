"""Watch the G1's right shoulder: publish its angle in degrees and warn when the arm is raised."""
import math

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64


class ArmMonitor(Node):
    def __init__(self):
        super().__init__("arm_monitor")
        self.declare_parameter("limit_deg", 45.0)
        self.pub = self.create_publisher(Float64, "right_shoulder_pitch_deg", 10)
        self.create_subscription(JointState, "joint_states", self.on_joints, 10)

    def on_joints(self, msg: JointState):
        i = msg.name.index("right_shoulder_pitch_joint")
        deg = math.degrees(msg.position[i])
        self.pub.publish(Float64(data=deg))
        if deg < -self.get_parameter("limit_deg").value:      # negative pitch lifts the arm forward
            self.get_logger().warn(f"right arm raised: {deg:.0f} deg", throttle_duration_sec=1.0)


def main():
    rclpy.init()
    node = ArmMonitor()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):   # Ctrl+C, or the launch file stopping
        pass
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
