#!/usr/bin/env python3
# Remote hardware compatible EE servo demo

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import TwistStamped

class ArmServoNode(Node):
    def __init__(self):
        super().__init__('arm_servo_node')

        self.pub = self.create_publisher(
            TwistStamped,
            '/delta_twist_cmds',
            10
        )

        self.timer_period = 0.1  # 10 Hz
        self.timer = self.create_timer(
            self.timer_period,
            self.publish_twist
        )

        # ---- SAFE hardware speeds ----
        self.speed = 0.03        # m/s
        self.move_ticks = 3      # very small motion
        self.pause_ticks = 10

        self.tick_count = 0
        self.state = "MOVE_DOWN"

    def publish_twist(self):
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()

        if self.state == "MOVE_DOWN":
            msg.twist.linear.z = -self.speed   # descend
            self.pub.publish(msg)
            self.tick_count += 1

            if self.tick_count >= self.move_ticks:
                self.state = "STOP_1"
                self.tick_count = 0
                self.get_logger().info("Descend complete, stopping")

        elif self.state == "STOP_1":
            self._publish_stop()
            self.tick_count += 1

            if self.tick_count >= self.pause_ticks:
                self.state = "MOVE_UP"
                self.tick_count = 0
                self.get_logger().info("Reversing motion")

        elif self.state == "MOVE_UP":
            msg.twist.linear.z = self.speed
            self.pub.publish(msg)
            self.tick_count += 1

            if self.tick_count >= self.move_ticks:
                self.state = "DONE"
                self.get_logger().info("Returned to safe height")

        elif self.state == "DONE":
            self._publish_stop()

    def _publish_stop(self):
        stop = TwistStamped()
        stop.header.stamp = self.get_clock().now().to_msg()
        self.pub.publish(stop)


def main(args=None):
    rclpy.init(args=args)
    node = ArmServoNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
    main()
