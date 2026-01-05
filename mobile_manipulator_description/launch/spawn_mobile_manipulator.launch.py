from launch import LaunchDescription
from launch.actions import TimerAction
from launch_ros.actions import Node
import os
import xacro
from ament_index_python.packages import get_package_share_directory

def generate_launch_description():

    pkg_share = get_package_share_directory('mobile_manipulator_description')
    xacro_file = os.path.join(pkg_share, 'urdf', 'mobile_manipulator.xacro')

    robot_desc = xacro.process_file(xacro_file).toxml()

    # Robot State Publisher (TF only)
    rsp = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        output='screen',
        parameters=[{
            'use_sim_time': True,
            'robot_description': robot_desc
        }]
    )

    # Spawn robot into Gazebo
    spawn = TimerAction(
        period=3.0,
        actions=[
            Node(
                package='ros_gz_sim',
                executable='create',
                arguments=[
                    '-name', 'mobile_manipulator',
                    '-topic', '/robot_description'
                ],
                output='screen'
            )
        ]
    )

    # WAIT for gz_ros2_control to bring up controller_manager
    joint_state_broadcaster = TimerAction(
        period=12.0,   # <-- IMPORTANT (Gazebo needs time)
        actions=[
            Node(
                package='controller_manager',
                executable='spawner',
                arguments=[
                    'joint_state_broadcaster',
                    '--controller-manager', '/controller_manager'
                ],
                output='screen'
            )
        ]
    )

    ur5_controller = TimerAction(
        period=15.0,
        actions=[
            Node(
                package='controller_manager',
                executable='spawner',
                arguments=[
                    'forward_velocity_controller',
                    '--controller-manager', '/controller_manager'
                ],
                output='screen'
            )
        ]
    )

    return LaunchDescription([
        rsp,
        spawn,
        joint_state_broadcaster,
        ur5_controller
    ])
