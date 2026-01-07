#!/usr/bin/env python3
"""
EBot Navigator with simple BFS graph planner and mission sequencing.
Replace your previous navigator with this file.
"""
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist
from std_msgs.msg import String
import math
import time
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Point
import signal


# ===== Parameters =====
POS_TOLERANCE = 0.3
YAW_TOLERANCE = math.radians(10)
CONTROL_HZ = 20.0

KP_LINEAR = 1.0
KP_ANGULAR = 2.0
MAX_LINEAR_SPEED = 0.5
MAX_ANGULAR_SPEED = 0.5

OBSTACLE_FRONT_DIST = 0.55
FRONT_SECTOR_DEG = 30
STUCK_TIMEOUT = 3.0

# Graph nodes and connectivity (use coordinates you provided)
GRAPH_NODES = {
    'r1_left':  (4.5, -1.5),
    'r1_right': (0.2, -1.5),
    'r2_left':  (4.5, 0.0),
    'r2_right': (0.2, 0.0),
    'r3_left':  (4.5, 1.5),
    'r3_right': (0.2, 1.5),
    'home':     (0.0, 0.0),
    'dock':     (2.0, -1.5)
}




ADJACENCY = {
    # left-chain
    'r1_left':  ['r2_left', 'dock', 'r1_right'],
    'r2_left':  ['r2_right','r1_left', 'r3_left'],
    'r3_left':  ['r2_left','r3_right'],
    # right-chain
    'r1_right': ['r2_right', 'dock', 'r1_left'],
    'r2_right': ['r1_right', 'r3_right', 'home','r2_left'],
    'r3_right': ['r2_right','r3_left'],
    # stations
    'home':     ['r2_right'],
    'dock':     ['r1_left', 'r1_right']
}

def normalize_angle(a):
    while a > math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return a

class EBotNavigator(Node):
    def __init__(self):
        super().__init__('ebot_nav_graph')
        # pose / sensors
        self.pose_x = None
        self.pose_y = None
        self.pose_yaw = None
        self.scan = None
        self.last_move_time = time.time()
        self.dock_point_pause=False

        # motion waypoints produced by planner (list of tuples (x,y,yaw))
        self.dynamic_waypoints = []
        self.current_goal_idx = 0

        # mission: prebuilt array of node names (the user said you'll provide)
        # Example: visit r1_right then r1_left then r2_right ...
        # You can set this externally or modify here:
        
        
        self.mission_queue = [
            'dock','scan_all','dock','r1_right','home'
        ]
        
        # self.mission_queue = [
        #     'r3_right','r3_left','r2_left','home'
        # ]
        self.mission_index = 0   # which mission node we're aiming for

        # pause for shape detection or waypoint arrival
        self.stop_until = None

        # Graph
        self.graph_nodes = GRAPH_NODES
        self.adjacency = ADJACENCY

        # ROS publishers/subscribers
        self.cmd_pub = self.create_publisher(Twist, 'cmd_vel', 10)
        self.scan_sub = self.create_subscription(LaserScan, 'scan', self.scan_cb, 10)
        self.odom_sub = self.create_subscription(Odometry, 'odom', self.odom_cb, 10)
        self.marker_pub = self.create_publisher(MarkerArray, '/ebot_debug', 10)
        self.detection_sub = self.create_subscription(String, '/detection_status', self.shape_detection_cb, 10)
        self.ur5_status_sub = self.create_subscription(String, '/ur5/status', self.ur5_status_cb, 10)
        self.ur5_request_pub = self.create_publisher(String, '/ur5/request', 10) 

        # flag: eBot should stay stopped at dock until fertilizer is placed
        self.waiting_for_fertilizer = False

        #Request Returning OF Fertiliser
        self.dock_visit_count = 0
        self.waiting_for_return = False


        self.timer = self.create_timer(1.0 / CONTROL_HZ, self.control_loop)

        # plan initial route when odom available — we'll trigger planning on first loop
        self.planned = False

    # ---------- callbacks ----------
    def scan_cb(self, msg):
        self.scan = msg

    def odom_cb(self, msg):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        self.pose_x = p.x
        self.pose_y = p.y
        siny = 2.0 * (q.w * q.z + q.x * q.y)
        cosy = 1.0 - 2.0 * (q.y**2 + q.z**2)
        self.pose_yaw = math.atan2(siny, cosy)

    def safe_shutdown(self):
        try:
            t = Twist()
            self.cmd_pub.publish(t)
            time.sleep(0.1)
        except Exception:
            pass


    def shape_detection_cb(self, msg: String):
        data = msg.data.strip()

        # DOCK_STATION message example: "DOCK_STATION,0.23,-2.37"
        # if data.upper().startswith("DOCK_STATION"):
        #     self.dock_visit_count += 1
        #     self.get_logger().info(f"Dock station detected ({data}) → stopping and requesting UR5 operation")

        #     # Stop robot until UR5 is done
        #     self.waiting_for_fertilizer = True
        #     self.waiting_for_return = False
        #     self.stop_until = None  # override any short pause

        #     # --- Publish request to start UR5 arm sequence ---
        #     req = String()
        #     if self.dock_visit_count == 1:
        #         req.data = "REQUEST_FERTILIZER"
        #         self.get_logger().info("Requesting fertilizer delivery")

        #     else:
        #         req.data = "REQUEST_FERTILIZER_RETURN"
        #         self.waiting_for_return = True
        #         self.get_logger().info("Requesting fertilizer return")

        #     self.ur5_request_pub.publish(req)
        #     return

        # other detections → normal 2s pause
        self.get_logger().info(f"Received detection: {data} → pausing nav for 2s")
        self.stop_until = time.time() + 2.0

    def ur5_status_cb(self, msg: String):
        status = msg.data.strip()

        # --- Case 1: normal fertilizer placement ---
        if status == "PLACED_FERTILIZER":
            if self.waiting_for_fertilizer and not self.waiting_for_return:
                self.get_logger().info(
                    "UR5 placed fertilizer → resuming navigation"
                )
                self.stop_until = time.time() + 2.0
                self.waiting_for_fertilizer = False

        # --- Case 2: fertilizer return ---
        elif status == "PLACING":
            if self.waiting_for_return:
                self.get_logger().info(
                    "UR5 started placing fertilizer back → resuming navigation"
                )
                self.waiting_for_fertilizer = False
                self.waiting_for_return = False
                self.stop_until = time.time() + 1.0

    # ---------- sensor helpers ----------
    def _min_distance_in_sector(self, start_angle, end_angle):
        if self.scan is None:
            return float('inf')
        angle = self.scan.angle_min
        min_r = float('inf')
        for r in self.scan.ranges:
            if math.isfinite(r) and self.scan.range_min <= r <= self.scan.range_max:
                if start_angle <= angle <= end_angle:
                    min_r = min(min_r, r)
            angle += self.scan.angle_increment
        return min_r

    def left_turn_clear(self):
        return self._min_distance_in_sector(
            math.radians(20), math.radians(100)
        ) > 0.7

    def right_turn_clear(self):
        return self._min_distance_in_sector(
            math.radians(-100), math.radians(-20)
        ) > 0.7


    def detect_front_obstacle(self):
        a = math.radians(FRONT_SECTOR_DEG)
        d = self._min_distance_in_sector(-a, a)
        return d, d < OBSTACLE_FRONT_DIST

    def sector_left_right(self):
        left = self._min_distance_in_sector(math.radians(30), math.radians(150))
        right = self._min_distance_in_sector(math.radians(-150), math.radians(-30))
        return left, right

    # ---------- graph planner (BFS) ----------
    def bfs_path(self, start_node, goal_node):
        """Return list of node names from start_node to goal_node (inclusive) or [] if not found."""
        if start_node not in self.graph_nodes or goal_node not in self.graph_nodes:
            return []
        from collections import deque
        q = deque([start_node])
        parent = {start_node: None}
        while q:
            cur = q.popleft()
            if cur == goal_node:
                # reconstruct
                path = []
                while cur is not None:
                    path.append(cur)
                    cur = parent[cur]
                path.reverse()
                return path
            for nb in self.adjacency.get(cur, []):
                if nb not in parent:
                    parent[nb] = cur
                    q.append(nb)
        return []

    def nearest_graph_node(self):
        """Return node name nearest to current pose (Euclidean)."""
        if self.pose_x is None:
            return None
        best = None
        best_d = float('inf')
        for name, (nx, ny) in self.graph_nodes.items():
            d = math.hypot(self.pose_x - nx, self.pose_y - ny)
            if d < best_d:
                best_d = d
                best = name
        return best

    def build_waypoints_from_node_path(self, node_path):
        """Convert a list of node names into waypoint tuples (x,y,yaw).
           Yaw is set to face next node if available, otherwise keep 0.
        """
        waypoints = []
        for i, n in enumerate(node_path):
            x, y = self.graph_nodes[n]
            yaw = 0.0
            # face next node if possible
            if i + 1 < len(node_path):
                nx, ny = self.graph_nodes[node_path[i+1]]
                yaw = math.atan2(ny - y, nx - x)
            waypoints.append((x, y, yaw))
        return waypoints

    def plan_next_target(self):
        """Plan dynamic_waypoints to reach the next mission node(s).
           This function chains BFS between current position -> mission target.
        """
        if self.mission_index >= len(self.mission_queue):
            return False
        target_node = self.mission_queue[self.mission_index]
        start_node = self.nearest_graph_node()
        if start_node is None:
            return False

        # BFS path from current node to target
        if target_node == 'home':
            req = String()
            req.data = "RETURNING"
            self.ur5_request_pub.publish(req)
        if target_node == 'scan_all':
            path=['r1_left','r2_left','r2_right','r3_right','r3_left']
        else:
            path = self.bfs_path(start_node, target_node)
        if not path:
            self.get_logger().warn(f"No path from {start_node} to {target_node}")
            return False

        # convert to waypoints
        waypoints = self.build_waypoints_from_node_path(path)
        # append to dynamic_waypoints and set goal index
        self.dynamic_waypoints = waypoints
        self.current_goal_idx = 0
        self.get_logger().info(f"Planned path: {path} -> {len(waypoints)} waypoints")
        return True

    # ---------- RViz helpers (unchanged) ----------
    def _create_sector(self, frame, start_angle, end_angle, radius, r, g, b, mid):
        m = Marker()
        m.header.frame_id = frame
        m.header.stamp = rclpy.time.Time().to_msg()
        m.ns = "sectors"
        m.id = mid
        m.type = Marker.TRIANGLE_LIST
        m.action = Marker.ADD
        m.scale.x = 1.0; m.scale.y = 1.0; m.scale.z = 1.0
        m.color.a = 0.35; m.color.r = r; m.color.g = g; m.color.b = b
        cx = 0.0; cy = 0.0
        pts = []
        step = math.radians(5)
        angle = start_angle
        while angle < end_angle:
            a1 = angle
            a2 = min(end_angle, angle + step)
            x1 = radius * math.cos(a1); y1 = radius * math.sin(a1)
            x2 = radius * math.cos(a2); y2 = radius * math.sin(a2)
            pts.append(Point(x=cx, y=cy, z=0.01))
            pts.append(Point(x=x1, y=y1, z=0.01))
            pts.append(Point(x=x2, y=y2, z=0.01))
            angle += step
        m.points = pts
        return m

    def publish_debug_markers(self, gx, gy,turn_dir=None):
        markers = MarkerArray()
        stamp = rclpy.time.Time().to_msg()
        wp = Marker()
        wp.header.frame_id = "odom"; wp.header.stamp = stamp
        wp.ns = "waypoints"; wp.id = 1; wp.type = Marker.SPHERE; wp.action = Marker.ADD
        wp.pose.position.x = gx; wp.pose.position.y = gy; wp.pose.position.z = 0.1
        wp.scale.x = 0.25; wp.scale.y = 0.25; wp.scale.z = 0.25
        wp.color.a = 1.0; wp.color.r = 1.0; wp.color.g = 0.2; wp.color.b = 0.2
        markers.markers.append(wp)

        hd = Marker()
        hd.header.frame_id = "ebot_base_link"; hd.header.stamp = stamp
        hd.ns = "heading"; hd.id = 2; hd.type = Marker.ARROW; hd.action = Marker.ADD
        hd.pose.position.x = 0.0; hd.pose.position.y = 0.0; hd.pose.position.z = 0.12
        hd.scale.x = 0.8; hd.scale.y = 0.08; hd.scale.z = 0.08
        hd.color.a = 1.0; hd.color.r = 0.1; hd.color.g = 0.8; hd.color.b = 0.1
        markers.markers.append(hd)

        front = Marker(); front.header.frame_id = "ebot_base_link"; front.header.stamp = stamp
        front.ns = "front_obstacle"; front.id = 3; front.type = Marker.LINE_STRIP; front.action = Marker.ADD
        front.scale.x = 0.05; front.color.a = 1.0; front.color.r = 1.0; front.color.g = 1.0; front.color.b = 0.0
        front.points = [Point(x=0.0,y=0.0,z=0.12), Point(x=OBSTACLE_FRONT_DIST,y=0.0,z=0.12)]
        markers.markers.append(front)

        front_sector = self._create_sector("ebot_base_link",
                                          start_angle=-math.radians(FRONT_SECTOR_DEG),
                                          end_angle=math.radians(FRONT_SECTOR_DEG),
                                          radius=OBSTACLE_FRONT_DIST, r=1.0, g=0.0, b=0.0, mid=10)
        front_sector.header.stamp = stamp
        markers.markers.append(front_sector)

        if turn_dir == "left":
            m = self.left_turn_sector_marker()
            m.header.stamp = stamp
            markers.markers.append(m)

        elif turn_dir == "right":
            m = self.right_turn_sector_marker()
            m.header.stamp = stamp
            markers.markers.append(m)


        self.marker_pub.publish(markers)

    def left_turn_sector_marker(self):
        return self._create_sector(
            frame="ebot_base_link",
            start_angle=math.radians(20),
            end_angle=math.radians(100),
            radius=0.8,
            r=0.0, g=0.6, b=1.0,   # cyan/blue
            mid=20
        )

    def right_turn_sector_marker(self):
        return self._create_sector(
            frame="ebot_base_link",
            start_angle=math.radians(-100),
            end_angle=math.radians(-20),
            radius=0.8,
            r=1.0, g=0.5, b=0.0,   # orange
            mid=21
        )


    # ---------- main control loop (uses dynamic_waypoints) ----------
    def control_loop(self):
        # wait for sensors
        turn_dir = None

        if self.pose_x is None or self.scan is None:
            return

        # handle detection pause
        if self.stop_until is not None:
            if time.time() < self.stop_until:
                self.publish_stop()
                return
            else:
                self.stop_until = None
        
        # Block movement while waiting for UR5 to finish work
        if self.waiting_for_fertilizer:
            self.publish_stop()
            return


        # if no dynamic waypoints planned, try to plan next mission target
        if not self.dynamic_waypoints and self.mission_index < len(self.mission_queue):
            planned = self.plan_next_target()
            if not planned:
                # can't plan now — just idle
                self.publish_stop()
                return
        elif self.mission_index >= len(self.mission_queue) and not self.dynamic_waypoints:
            # mission finished
            self.publish_stop()
            return

        # if have waypoints, follow them (this reuses your old controller logic)
        if self.current_goal_idx >= len(self.dynamic_waypoints):
            # arrived at current mission node
            self.get_logger().info(f"Reached mission node {self.mission_queue[self.mission_index]}")
            # small non-blocking pause at node (replace previous time.sleep)
            self.stop_until = time.time() + 0.3
            self.mission_index += 1
            # clear dynamic waypoints (next loop will plan to next mission node)
            self.dynamic_waypoints = []
            self.current_goal_idx = 0
            return

        gx, gy, gyaw = self.dynamic_waypoints[self.current_goal_idx]
        dx = gx - self.pose_x
        dy = gy - self.pose_y
        distance = math.hypot(dx, dy)
        angle_to_goal = math.atan2(dy, dx)
        angle_err = normalize_angle(angle_to_goal - self.pose_yaw)
        yaw_err = normalize_angle(gyaw - self.pose_yaw)

        front_min, obstacle_in_front = self.detect_front_obstacle()
        twist = Twist()
        clearance_start = None
        clearance_end = None

        if obstacle_in_front:
            left_min, right_min = self.sector_left_right()
            if left_min >= right_min:
                twist.angular.z = +MAX_ANGULAR_SPEED
                # twist.linear.x = min(MAX_LINEAR_SPEED, KP_LINEAR * 0.2)
                print("obstacle-right :  avoiding it")
            else:
                twist.angular.z = -MAX_ANGULAR_SPEED
                # twist.linear.x = min(MAX_LINEAR_SPEED, KP_LINEAR * 0.2)
                print("obstacle-left :  avoiding it")
            twist.linear.x = 0.0
            self.last_move_time = time.time()
        else:
            if distance > POS_TOLERANCE:
                if abs(angle_err) > 0.1:
                    if angle_err > 0:  # target on LEFT
                        turn_dir = "left"
                        if self.left_turn_clear():
                            twist.linear.x = 0.0
                            twist.angular.z = min(MAX_ANGULAR_SPEED, KP_ANGULAR * angle_err)
                        else:
                            twist.linear.x = min(MAX_LINEAR_SPEED, 0.3)
                            twist.angular.z = 0.0

                    else:  # target on RIGHT
                        turn_dir = "right"
                        if self.right_turn_clear():
                            twist.linear.x = 0.0
                            twist.angular.z = max(-MAX_ANGULAR_SPEED, KP_ANGULAR * angle_err)
                        else:
                            twist.linear.x = min(MAX_LINEAR_SPEED, 0.3)
                            twist.angular.z = 0.0
                else:
                    twist.linear.x = min(MAX_LINEAR_SPEED, KP_LINEAR * distance)
                    twist.angular.z = max(-MAX_ANGULAR_SPEED, min(MAX_ANGULAR_SPEED, KP_ANGULAR * angle_err))
                self.last_move_time = time.time()
            else:
                # close enough to this waypoint — advance to next
                # instead of sleeping, use non-blocking pause and increment index
                self.stop_until = time.time() + 0.15
                self.current_goal_idx += 1
                return

            # stuck recovery
            if time.time() - self.last_move_time > STUCK_TIMEOUT:
                twist.angular.z = MAX_ANGULAR_SPEED
                twist.linear.x = 0.0
                self.last_move_time = time.time()

        # publish debug and command
        self.publish_debug_markers(gx, gy, turn_dir)
        self.cmd_pub.publish(twist)

    def publish_stop(self):
        t = Twist()
        self.cmd_pub.publish(t)

def main(args=None):
    rclpy.init(args=args)
    node = EBotNavigator()

    def sigint_handler(signum, frame):
        # This runs BEFORE rclpy shuts down
        node.safe_shutdown()
        node.get_logger().info("SIGINT → robot stopped safely")
        rclpy.shutdown()

    signal.signal(signal.SIGINT, sigint_handler)

    try:
        rclpy.spin(node)
    finally:
        if rclpy.ok():
            node.safe_shutdown()
            node.destroy_node()
            rclpy.shutdown()

if __name__ == "__main__":
    main()
