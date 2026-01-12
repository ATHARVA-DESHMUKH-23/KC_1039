#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import TransformStamped
from tf2_ros import StaticTransformBroadcaster


class FixedFramesTFPublisher(Node):
    def __init__(self):
        super().__init__('fixed_frames_tf_publisher')

        self.broadcaster = StaticTransformBroadcaster(self)

        transforms = []

        # ---------------- Tray ----------------
        transforms.append(
            self.make_tf(
                parent='base_link',
                child='tray_pose',
                pos=[0.1, 0.501, 0.415],
                quat=[0.029, 0.997, 0.045, 0.033]
            )
        )

        # ---------------- Dustbin ----------------
        transforms.append(
            self.make_tf(
                parent='base_link',
                child='dustbin_pose',
                pos=[-0.806, 0.010, 0.382],
                quat=[-0.684, 0.726, 0.05, 0.008]
            )
        )

        # ---------------- Center ----------------
        transforms.append(
            self.make_tf(
                parent='base_link',
                child='center_pose',
                pos=[0.120, -0.109, 0.445],
                quat=[0.501, 0.497, 0.503, 0.499]
            )
        )

        # ---------------- Can placement ----------------
        transforms.append(
            self.make_tf(
                parent='base_link',
                child='can_place_pose',
                pos=[0.714, -0.006, 0.347],
                quat=[0.000, 1.000, 0.000, 0.026]
            )
        )

        self.broadcaster.sendTransform(transforms)

        self.get_logger().info("Published fixed debug TF frames:")
        for t in transforms:
            self.get_logger().info(f"  base_link → {t.child_frame_id}")

    def make_tf(self, parent, child, pos, quat):
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = parent
        t.child_frame_id = child

        t.transform.translation.x = pos[0]
        t.transform.translation.y = pos[1]
        t.transform.translation.z = pos[2]

        t.transform.rotation.x = quat[0]
        t.transform.rotation.y = quat[1]
        t.transform.rotation.z = quat[2]
        t.transform.rotation.w = quat[3]

        return t


def main():
    rclpy.init()
    node = FixedFramesTFPublisher()
    rclpy.spin(node)


if __name__ == '__main__':
    main()
