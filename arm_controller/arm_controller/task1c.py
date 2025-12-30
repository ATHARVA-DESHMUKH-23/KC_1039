#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
import numpy as np
import time

from geometry_msgs.msg import TwistStamped
from control_msgs.msg import JointJog
from builtin_interfaces.msg import Duration
from std_msgs.msg import Float64MultiArray

# TF
from tf2_ros import Buffer, TransformListener
from geometry_msgs.msg import TransformStamped


# ---------------- Quaternion helpers ----------------
def quat_conjugate(q):
    return np.array([-q[0], -q[1], -q[2], q[3]])

def quat_mul(q1, q2):
    x1,y1,z1,w1 = q1
    x2,y2,z2,w2 = q2
    return np.array([
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
        w1*w2 - x1*x2 - y1*y2 - z1*z2
    ])

def quat_to_axis_angle(q):
    w = np.clip(q[3], -1.0, 1.0)
    theta = 2.0 * np.arccos(w)
    s = np.sqrt(1 - w*w)
    if s < 1e-6:
        return np.zeros(3), 0.0
    return q[:3] / s, theta


# ================= NODE =================
class CartesianPoseFollower(Node):
    def __init__(self):
        super().__init__('cartesian_pose_follower_task4a')

        # Publishers (Task-4A compliant)
        self.twist_pub = self.create_publisher(
            TwistStamped, '/delta_twist_cmds', 10
        )
        self.joint_pub = self.create_publisher(
            JointJog, '/delta_joint_cmds', 10
        )

        # TF
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.timer = self.create_timer(0.05, self.control_loop)  # 20 Hz

        # ---------------- Gains (SAFE) ----------------
        self.Kp_pos = 1.2
        self.Kp_rot = 1.0

        self.v_max = 0.05     # m/s (HARDWARE SAFE)
        self.w_max = 0.25     # rad/s

        self.pos_tol = 0.01
        self.ang_tol = 0.04

        # ---------------- Goals ----------------
        self.goals = [
            (np.array([-0.214, -0.532, 0.557]), np.array([0.707, 0.028, 0.034, 0.707])),
            (np.array([0.120, -0.109, 0.445]), np.array([0.501, 0.497, 0.503, 0.499])),
            (np.array([-0.159,  0.501, 0.415]), np.array([0.029, 0.997, 0.045, 0.033])),
            (np.array([-0.806,  0.010, 0.182]), np.array([-0.684, 0.726, 0.05, 0.008]))
        ]

        self.goal_idx = 0
        self.last_goal_time = time.time()
        self.max_goal_time = 40.0

        self.base_frame = 'base_link'
        self.ee_frame = 'tool0'

        self.get_logger().info('Task-4A Cartesian Pose Follower READY.')

    # ---------------- TF ----------------
    def read_current_pose(self):
        try:
            t: TransformStamped = self.tf_buffer.lookup_transform(
                self.base_frame, self.ee_frame, rclpy.time.Time()
            )
        except Exception:
            return None, None

        p = t.transform.translation
        q = t.transform.rotation
        return (
            np.array([p.x, p.y, p.z]),
            np.array([q.x, q.y, q.z, q.w])
        )

    # ---------------- Base rotation (JointJog) ----------------
    def rotate_base_joint(self, velocity=0.25, ticks=20):
        msg = JointJog()
        msg.joint_names = ['shoulder_pan_joint']
        msg.duration = Duration(sec=0, nanosec=0)

        for _ in range(ticks):
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.velocities = [velocity]
            self.joint_pub.publish(msg)
            time.sleep(0.05)

        # STOP
        msg.velocities = [0.0]
        self.joint_pub.publish(msg)

    # ---------------- Main control ----------------
    def control_loop(self):
        if self.goal_idx >= len(self.goals):
            self.stop_all()
            return

        goal_pos, goal_quat = self.goals[self.goal_idx]
        curr_pos, curr_quat = self.read_current_pose()

        if curr_pos is None:
            return

        # Errors
        e_pos = goal_pos - curr_pos
        dist = np.linalg.norm(e_pos)

        q_err = quat_mul(goal_quat, quat_conjugate(curr_quat))
        axis, angle = quat_to_axis_angle(q_err)
        e_ang = axis * angle

        # Goal reached
        if dist < self.pos_tol and np.linalg.norm(e_ang) < self.ang_tol:
            self.get_logger().info(f'Goal {self.goal_idx+1} reached.')

            # Rotate base after center
            if self.goal_idx == 1:
                self.rotate_base_joint()

            self.goal_idx += 1
            self.last_goal_time = time.time()
            return

        # Timeout
        if time.time() - self.last_goal_time > self.max_goal_time:
            self.get_logger().warn('Goal timeout — skipping.')
            self.goal_idx += 1
            self.publish_stop()
            return

        # Control law
        v = self.Kp_pos * e_pos
        w = self.Kp_rot * e_ang

        if np.linalg.norm(v) > self.v_max:
            v *= self.v_max / np.linalg.norm(v)
        if np.linalg.norm(w) > self.w_max:
            w *= self.w_max / np.linalg.norm(w)

        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.twist.linear.x = float(v[0])
        msg.twist.linear.y = float(v[1])
        msg.twist.linear.z = float(v[2])
        msg.twist.angular.x = float(w[0])
        msg.twist.angular.y = float(w[1])
        msg.twist.angular.z = float(w[2])

        self.twist_pub.publish(msg)

    # ---------------- STOP ----------------
    def publish_stop(self):
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        self.twist_pub.publish(msg)

    def stop_all(self):
        self.get_logger().info('All goals completed — STOP.')
        self.publish_stop()
        rclpy.shutdown()


def main(args=None):
    rclpy.init(args=args)
    node = CartesianPoseFollower()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.publish_stop()
    finally:
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
