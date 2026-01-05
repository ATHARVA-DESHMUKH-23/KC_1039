#!/usr/bin/env python3

"""
UR5 launch file for eyantra warehouse world with sequential loading
(UR5 visually mounted on ebot using static TF)
"""

import os
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    TimerAction,
)
from launch.substitutions import (
    Command,
    FindExecutable,
    LaunchConfiguration,
    PathJoinSubstitution,
)
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():

    # Arguments
    declared_arguments = []
    declared_arguments.append(
        DeclareLaunchArgument(
            "ur_type",
            default_value="ur5",
            description="Type of UR robot",
        )
    )

    ur_type = LaunchConfiguration("ur_type")

    # Package paths
    ur_description_package = FindPackageShare("ur_description")
    ur_simulation_gz_package = FindPackageShare("ur_simulation_gz")

    # Robot description
    robot_description_content = Command([
        PathJoinSubstitution([FindExecutable(name="xacro")]),
        " ",
        PathJoinSubstitution([ur_description_package, "urdf", "ur.urdf.xacro"]),
        " ",
        "name:=ur5",
        " ",
        "ur_type:=", ur_type,
        " ",
        "sim_ignition:=true",
        " ",
        "use_fake_hardware:=true",
        " ",
        "fake_sensor_commands:=false",
        " ",
        "initial_positions_file:=",
        PathJoinSubstitution([ur_description_package, "config", "initial_positions.yaml"]),
        " ",
        "simulation_controllers:=",
        PathJoinSubstitution([ur_simulation_gz_package, "config", "ur_controllers.yaml"]),
    ])

    robot_description = {"robot_description": robot_description_content}

    # Robot state publisher
    robot_state_publisher_node = TimerAction(
        period=3.0,
        actions=[
            Node(
                package="robot_state_publisher",
                executable="robot_state_publisher",
                output="both",
                parameters=[
                    robot_description,
                    {"use_sim_time": True}
                ],
            )
        ]
    )

    # Bridge
    bridge = TimerAction(
        period=5.0,
        actions=[
            Node(
                package="ros_gz_bridge",
                executable="parameter_bridge",
                name="ur5_gz_bridge",
                arguments=[
                    "/camera/image@sensor_msgs/msg/Image@ignition.msgs.Image",
                    "/camera/depth_image@sensor_msgs/msg/Image@ignition.msgs.Image",
                    "/camera/camera_info@sensor_msgs/msg/CameraInfo@ignition.msgs.CameraInfo",
                    "/camera/points@sensor_msgs/msg/PointCloud2@ignition.msgs.PointCloudPacked",
                    "/force_torque@geometry_msgs/msg/WrenchStamped@ignition.msgs.Wrench",
                ],
                remappings=[
                    ("/camera/image", "/camera/image_raw"),
                    ("/camera/depth_image", "/camera/depth/image_raw"),
                    ("/camera/points", "/camera/depth/points"),
                    ("/force_torque", "/force_torque_sensor/wrench"),
                ],
                parameters=[{"use_sim_time": True}],
                output="screen",
            )
        ]
    )

    # Spawn UR5
    spawn_robot_delayed = TimerAction(
        period=6.0,
        actions=[
            Node(
                package="ros_gz_sim",
                executable="create",
                name="spawn_ur5",
                output="screen",
                arguments=[
                    "-name", "ur5",
                    "-topic", "robot_description",
                    "-x", "1.18",
                    "-y", "-1.96",
                    "-z", "0.59",
                    "-R", "0.0",
                    "-P", "0.0",
                    "-Y", "3.14",
                ],
                parameters=[{"use_sim_time": True}],
            )
        ]
    )

    # Joint state broadcaster
    joint_state_broadcaster_spawner = TimerAction(
        period=8.0,
        actions=[
            Node(
                package="controller_manager",
                executable="spawner",
                arguments=[
                    "joint_state_broadcaster",
                    "--controller-manager", "/controller_manager"
                ],
                parameters=[{"use_sim_time": True}],
                output="screen",
            )
        ]
    )

    # Forward velocity controller
    forward_velocity_controller_spawner = TimerAction(
        period=12.0,
        actions=[
            Node(
                package="controller_manager",
                executable="spawner",
                arguments=[
                    "forward_velocity_controller",
                    "--controller-manager", "/controller_manager"
                ],
                parameters=[{"use_sim_time": True}],
                output="screen",
            )
        ]
    )

    # Camera info relay
    camera_info_relay = TimerAction(
        period=15.0,
        actions=[
            Node(
                package="topic_tools",
                executable="relay",
                arguments=["/camera/camera_info", "/camera/depth/camera_info"],
                parameters=[{"use_sim_time": True}],
                output="screen",
            )
        ]
    )

    # Cartesian servo
    twist_servo_node = TimerAction(
        period=17.0,
        actions=[
            Node(
                package="ur_simulation_gz",
                executable="twist_servo_cal.py",
                name="cartesian_servo_node",
                parameters=[{"use_sim_time": True}],
                output="screen",
            )
        ]
    )

    # Random fruits
    random_fruits_spawner = TimerAction(
        period=20.0,
        actions=[
            Node(
                package="ur_description",
                executable="random_fruits_spawner.py",
                output="screen",
                parameters=[{"use_sim_time": True}],
            )
        ]
    )

    # 🔥 NEW: Static TF to "mount" UR5 on ebot (VISUAL HACK)
    ur5_mount_tf = TimerAction(
        period=7.0,
        actions=[
            Node(
                package="tf2_ros",
                executable="static_transform_publisher",
                name="ur5_mount_tf",
                arguments=[
                    "0.0", "0.0", "0.45",   # xyz (adjust height if needed)
                    "0.0", "0.0", "0.0",    # rpy
                    "ebot_base",
                    "base_link"
                ],
                parameters=[{"use_sim_time": True}],
                output="screen",
            )
        ]
    )

    return LaunchDescription(
        declared_arguments + [
            robot_state_publisher_node,
            bridge,
            spawn_robot_delayed,
            ur5_mount_tf,                 # 👈 THIS is the key line
            joint_state_broadcaster_spawner,
            forward_velocity_controller_spawner,
            camera_info_relay,
            twist_servo_node,
            random_fruits_spawner,
        ]
    )
