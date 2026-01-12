#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from std_msgs.msg import Float64, Float64MultiArray
from math import pi, atan2, sin, cos


class ArmBaseController(Node):

    def __init__(self):
        super().__init__('arm_base_controller')

        # -------- Interfaces --------
        self.joint_sub = self.create_subscription(
            JointState,
            '/joint_states',
            self.joint_state_cb,
            10
        )

        self.cmd_sub = self.create_subscription(
            Float64,
            '/arm_controller/joint_state_request',
            self.command_cb,
            10
        )

        self.status_pub = self.create_publisher(
            String,
            '/arm_controller/rotation_status',
            10
        )


        self.delta_pub = self.create_publisher(
            Float64MultiArray,
            '/delta_joint_cmds',
            10
        )

        self.timer = self.create_timer(0.1, self.control_loop)

        # -------- Joint config --------
        self.joint_name = 'shoulder_pan_joint'
        self.joint_index = None

        # -------- State --------
        self.current_pos = None
        self.target_pos = None
        self.active = False

        # -------- Control tuning --------
        self.delta_step = 1.0        # strong enough for UVG controller
        self.stop_tol = 0.02         # ~1.1 degrees

        self.cmd = Float64MultiArray()
        self.cmd.data = [0.0] * 6

        self._last_debug_time = 0.0

        self.prev_error = None
        self.stable_count = 0
        self.STABLE_LIMIT = 5   # 5 control cycles

        self.get_logger().info("ArmBaseController started, waiting for commands...")


    # ---------- Utilities ----------

    def shortest_error(self, target, current):
        e = target - current
        return atan2(sin(e), cos(e))   # result in [-pi, pi]

    def publish_status(self, text):
        msg = String()
        msg.data = text
        self.status_pub.publish(msg)

    def normalize_angle(self, angle):
        return atan2(sin(angle), cos(angle))



    # ---------- Callbacks ----------

    def joint_state_cb(self, msg):
        if self.joint_index is None:
            self.joint_index = msg.name.index(self.joint_name)
            self.get_logger().info(
                f'Found joint "{self.joint_name}" at index {self.joint_index}'
            )   

        self.current_pos = msg.position[self.joint_index]

    def command_cb(self, msg):
        if self.current_pos is None:
            self.get_logger().warning(
                'Received command before joint state known, ignoring'
            )
            self.publish_status("rejected")
            return

        if self.active:
            self.get_logger().warning(
                'Received command while previous command is active, ignoring'
            )
            self.publish_status("rejected")
            return

        delta_rad = msg.data * pi / 180.0
        raw_target = self.current_pos + delta_rad
        self.target_pos = self.normalize_angle(msg.data * pi / 180.0)
        self.active = True

        self.publish_status("moving")
        self.get_logger().info(f'Starting movement to {self.target_pos:.2f} rad')

    def control_loop(self):
        if not self.active or self.current_pos is None:
            return
        
        current = self.normalize_angle(self.current_pos)
        error = self.shortest_error(self.target_pos, current)
        now = self.get_clock().now().nanoseconds * 1e-9
        if now - self._last_debug_time > 1.0:  # once per second
            self.get_logger().info(
                f"error={error:.4f} rad | "
                f"current={current:.4f} | "
                f"target={self.target_pos:.4f} | "
                f"stable_count={self.stable_count}"
            )
            self._last_debug_time = now


        # --- stop logic ---
        if self.prev_error is not None:
            # error crossed zero OR stopped changing
            if (self.prev_error * error < 0) or abs(error) < self.stop_tol:
                self.stable_count += 1
            else:
                self.stable_count = 0
        else:
            self.stable_count = 0

        self.prev_error = error

        if self.stable_count >= self.STABLE_LIMIT:
            self.cmd.data = [0.0] * 6
            self.delta_pub.publish(self.cmd)
            self.active = False
            self.prev_error = None
            self.stable_count = 0
            self.publish_status("done")
            self.get_logger().info('Reached target position')   
            return


        # Apply delta in shortest direction
        self.cmd.data = [0.0] * 6
        self.cmd.data[self.joint_index] = (
            self.delta_step if error > 0 else -self.delta_step
        )

        self.delta_pub.publish(self.cmd)


def main(args=None):
    rclpy.init(args=args)
    node = ArmBaseController()
    rclpy.spin(node)

if __name__ == '__main__':
    main()
