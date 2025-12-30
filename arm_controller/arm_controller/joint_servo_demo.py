#!/usr/bin/env python3
# Remote hardware compatible joint servo demo

import rclpy
from rclpy.node import Node
from control_msgs.msg import JointJog
from builtin_interfaces.msg import Duration

class JointServoNode(Node):
    def __init__(self):
        super().__init__('joint_servo_node')

        self.pub = self.create_publisher(
            JointJog,
            '/delta_joint_cmds',
            10
        )

        self.timer_period = 0.1
        self.timer = self.create_timer(
            self.timer_period,
            self.publish_joint_cmd
        )

        # ---- SAFE hardware parameters ----
        self.velocity = 0.25       # rad/s
        self.ticks_for_turn = 20   # small rotation

        self.tick_count = 0
        self.state = "ROTATE_POS"

    def publish_joint_cmd(self):
        msg = JointJog()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.joint_names = ["shoulder_pan_joint"]
        msg.duration = Duration(sec=0, nanosec=0)

        if self.state == "ROTATE_POS":
            msg.velocities = [self.velocity]
            self.pub.publish(msg)
            self.tick_count += 1

            if self.tick_count >= self.ticks_for_turn:
                self.state = "STOP_1"
                self.tick_count = 0
                self.get_logger().info("Rotation done, stopping")

        elif self.state == "STOP_1":
            self._publish_stop()
            self.tick_count += 1

            if self.tick_count >= 10:
                self.state = "ROTATE_NEG"
                self.tick_count = 0
                self.get_logger().info("Reversing")

        elif self.state == "ROTATE_NEG":
            msg.velocities = [-self.velocity]
            self.pub.publish(msg)
            self.tick_count += 1

            if self.tick_count >= self.ticks_for_turn:
                self.state = "DONE"
                self.get_logger().info("Returned to start")

        elif self.state == "DONE":
            self._publish_stop()

    def _publish_stop(self):
        stop = JointJog()
        stop.header.stamp = self.get_clock().now().to_msg()
        stop.joint_names = ["shoulder_pan_joint"]
        stop.velocities = [0.0]
        self.pub.publish(stop)


def main(args=None):
    rclpy.init(args=args)
    node = JointServoNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
