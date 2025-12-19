#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from rclpy.duration import Duration
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String
from geometry_msgs.msg import Twist
from geometry_msgs.msg import PointStamped
from tf2_ros import Buffer, TransformListener
import tf2_geometry_msgs
import numpy as np
import cv2
import math
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Point
from nav_msgs.msg import Odometry
from builtin_interfaces.msg import Time

#plants Location for finding Plant__IDS
PLANT_NODES = {
    1: (-0.52164, -4.000),
    2: (-0.521623, -2.7458),
    3: (-0.521622, -1.3886),
    4: (-0.5216,  -0.0410),
    
    5: (-2.3952,  -4.000),
    6: (-2.3952,  -2.7458),
    7: (-2.3953,  -1.3886),
    8: (-2.3954,  -0.0400),

    
}

class LiDARShapeDetector(Node):
    def __init__(self):
        super().__init__('lidar_shape_detector')

        # Subscribers
        self.subscription = self.create_subscription(
            LaserScan,
            '/scan',
            self.lidar_callback,
            10
        )
        self.req_sub=self.create_subscription(String,"/ur5/request",self.request_cb,10)
        
        self.latest_odom = None
        self.odom_sub = self.create_subscription(
            Odometry,
            '/odom',
            self.odom_cb,
            10
        )
        # TF
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # Publishers
        self.detection_pub = self.create_publisher(String, '/detection_status', 10)
        self.marker_pub = self.create_publisher(MarkerArray, '/lidar_shapes', 10)
        self.cmd_vel_pub = self.create_publisher(Twist, '/cmd_vel', 10)

        self.detect_marker_pub = self.create_publisher(Marker, '/detection_points', 10)
        self.det_marker_id = 0


        # Movement-based gating
        self.last_shape_pos = None   # (x, y) of last VALID detection
        self.distance_threshold = 0.5  # 0.5 m between detections

        # Square double-tap flag
        self.square_flag = False

        #stop detection while return
        self.pause_detection=False
        self.pending_alignment = False

        # Hold state (2s stop after detection)
        self.is_holding = False
        self.hold_until = None
        
        self.pending_action = None
        # durations (seconds) — tweak if needed
        self.move_duration = 2   # move forward for 1 second before publishing
        self.hold_duration = 2.0   # hold for 2 seconds after publishing
        self.move_speed = 0.40     # forward speed while moving (m/s)

        # Timer to enforce stop during hold
        # self.control_timer = self.create_timer(0.05, self.control_loop)

        self.get_logger().info("LiDAR Shape Detector Node Started")


    # ---------------- TF pose (x,y,yaw) ----------------
    def odom_cb(self, msg: Odometry):
        """Store the latest odom pose (timestamped)."""
        # keep full pose + stamp in case you want to check freshness later
        q = msg.pose.pose.orientation
        yaw = self.yaw_from_quaternion(q)
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y
        stamp = msg.header.stamp  # use if you want to check age
        self.latest_odom = {'x': x, 'y': y, 'yaw': yaw, 'stamp': stamp}

    # ---------------- TF pose (x,y,yaw) but prefer odom ----------------
    def get_robot_pose(self):
        """
        Prefer odom topic if available, otherwise fallback to TF lookup.
        Returns (x, y, yaw) or (None, None, None) on failure.
        """
        # 1) Prefer odom (fast, direct)
        if self.latest_odom is not None:
            od = self.latest_odom
            # Optionally: check freshness here (e.g. reject if older than 0.5s)
            # now = self.get_clock().now().to_msg()
            # compare od['stamp'] to now if needed
            return od['x'], od['y'], od['yaw']

        # 2) Fallback to TF lookup (existing behaviour)
        try:
            trans = self.tf_buffer.lookup_transform(
                'odom', 'ebot_base_link', rclpy.time.Time()
            )
            x = trans.transform.translation.x
            y = trans.transform.translation.y
            yaw = self.yaw_from_quaternion(trans.transform.rotation)
            return x, y, yaw
        except Exception as e:
            # self.get_logger().warn(f"get_robot_pose: TF lookup failed: {e}")
            return None, None, None

    def publish_shape_markers(self, shapes, contours):
        markers = MarkerArray()
        stamp = self.get_clock().now().to_msg()

        mid = 0

        cy_center = 300  # same as used in extract_shapes()

        for cnt in contours:
            approx = cv2.approxPolyDP(cnt, 0.04 * cv2.arcLength(cnt, True), True)

            # compute centroid
            M = cv2.moments(cnt)
            if M["m00"] == 0:
                continue
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])

            # Convert centroid from image canvas → lidar frame
            scale = 100.0
            lx = (cx - 300) / scale
            ly = -(cy - 300) / scale

            # Determine pos/neg based on your canvas logic
            contour_side = "pos" if cy < cy_center else "neg"

            # Pick correct shape for this contour
            assigned = "unknown"
            for name, side in shapes.items():
                if side == contour_side:
                    assigned = name
                    break

            # Transform LiDAR frame point → odom frame
            lx, ly = self.transform_point(lx, ly)
            if lx is None:
                continue

            # Create marker
            m = Marker()
            m.header.frame_id = "odom"
            m.header.stamp = stamp
            m.ns = "lidar_shapes"
            m.id = mid
            m.type = Marker.SPHERE
            m.action = Marker.ADD

            m.pose.position.x = lx
            m.pose.position.y = ly
            m.pose.position.z = 0.1

            m.scale.x = 0.22
            m.scale.y = 0.22
            m.scale.z = 0.22

            m.color.a = 1.0

            # color coding
            if "square" in assigned:
                m.color.r, m.color.g, m.color.b = 1.0, 1.0, 0.0  # yellow
            elif "triangle" in assigned:
                m.color.r, m.color.g, m.color.b = 0.0, 1.0, 0.0  # green
            elif "pentagon" in assigned:
                m.color.r, m.color.g, m.color.b = 0.0, 0.4, 1.0  # blue
            elif "wall" in assigned:
                m.color.r, m.color.g, m.color.b = 1.0, 0.0, 0.0  # red
            else:
                m.color.r, m.color.g, m.color.b = 0.4, 0.4, 0.4  # gray

            markers.markers.append(m)
            mid += 1

        self.marker_pub.publish(markers)

    def transform_point(self, x, y):
        try:
            trans = self.tf_buffer.lookup_transform(
                'odom', 'ebot_base_link', rclpy.time.Time()
            )
            tx = trans.transform.translation.x
            ty = trans.transform.translation.y
            yaw = self.yaw_from_quaternion(trans.transform.rotation)

            # rotate + translate
            wx = tx + x * math.cos(yaw) - y * math.sin(yaw)
            wy = ty + x * math.sin(yaw) + y * math.cos(yaw)
            return wx, wy
        except:
            return None, None

    def yaw_from_quaternion(self, q):
        siny = 2.0 * (q.w*q.z + q.x*q.y)
        cosy = 1.0 - 2.0*(q.y*q.y + q.z*q.z)
        return math.atan2(siny, cosy)

    def publish_detection_point(self, status, x, y):
        m = Marker()
        m.header.frame_id = "odom"
        m.header.stamp = self.get_clock().now().to_msg()
        m.ns = "detection_points"
        m.id = self.det_marker_id
        self.det_marker_id += 1

        m.type = Marker.SPHERE
        m.action = Marker.ADD

        m.pose.position.x = x
        m.pose.position.y = y
        m.pose.position.z = 0.2

        m.scale.x = 0.35
        m.scale.y = 0.35
        m.scale.z = 0.35
        m.color.a = 1.0

        if status == "FERTILIZER_REQUIRED":
            m.color.r, m.color.g, m.color.b = 0.0, 1.0, 0.0
        elif status == "BAD_HEALTH":
            m.color.r, m.color.g, m.color.b = 1.0, 1.0, 0.0
        elif status == "DOCK_STATION":
            m.color.r, m.color.g, m.color.b = 0.0, 0.4, 1.0
        else:
            m.color.r, m.color.g, m.color.b = 1.0, 1.0, 1.0

        # IMPORTANT: publish Marker directly, not MarkerArray
        self.detect_marker_pub.publish(m)

    def delay_then(self, seconds, callback):
        # ROS2 Humble has no oneshot timer → create timer then cancel inside wrapper
        def wrapper():
            try:
                callback()
            finally:
                timer.cancel()   # cancel after first execution

        timer = self.create_timer(seconds, wrapper)

    def wait_until_aligned(self, target_y, callback, tolerance=0.01):
        """
        Non-blocking alignment checker.
        Checks robot Y against target_y every 50ms.
        Calls callback() once aligned.
        """
        def checker():
            x, y, yaw = self.get_robot_pose()
            if x is None:
                return  # odom not ready
            
            if abs(y - target_y) <= tolerance:
                callback()
                timer.cancel()  # stop checking once done

        timer = self.create_timer(0.05, checker)
    
    def _finalize_detection(self, status, side):
        self.report_detection(status, shape_side=side)
        self.pending_alignment = False
        self.pause_detection = False


    # ---------------- TF & movement gating ----------------

    def get_robot_position(self):
        """
        Return (x, y) preferring /odom; fallback to TF lookup.
        Keeps API compatible with existing callers.
        """
        # prefer latest odom if available
        if self.latest_odom is not None:
            try:
                # optional freshness check (uncomment to enable)
                # now = self.get_clock().now().to_msg()
                # age_sec = (now.sec - self.latest_odom['stamp'].sec) + (now.nanosec - self.latest_odom['stamp'].nanosec)/1e9
                # if age_sec > 1.0:
                #     raise Exception("odom stale")

                return self.latest_odom['x'], self.latest_odom['y']
            except Exception:
                # fall through to TF lookup if odom stale or some error
                pass

        # fallback to TF
        try:
            trans = self.tf_buffer.lookup_transform(
                'odom', 'ebot_base_link', rclpy.time.Time()
            )
            x = trans.transform.translation.x
            y = trans.transform.translation.y
            return x, y
        except Exception as e:
            # self.get_logger().warn(f"get_robot_position: TF lookup failed: {e}")
            return None, None

    def movement_allowed(self, shape_coords=None):
        """
        Returns True only if:
        1. Robot is inside allowed Y-range  (-4.4 to 0.2)
        2. AND robot/shape moved more than distance_threshold.

        Logs every step for debugging & verification.
        """

        # -------------------------------------------------------
        # 1) Get robot position & log it
        # -------------------------------------------------------
        rx, ry = self.get_robot_position()
        if ry is None:
            self.get_logger().warn("movement_allowed: TF failed → rejecting detection.")
            return False

        self.get_logger().debug(f"[movement_allowed] Robot pose: x={rx:.3f}, y={ry:.3f}")

        # -------------------------------------------------------
        # 2) Y-RANGE VALIDATION
        # -------------------------------------------------------
        if not (-4.5 <= ry <= 0.4):
            self.get_logger().warn(
                f"[movement_allowed] REJECT: Robot outside Y-range "
                f"(allowed: -4.4 to 0.2, current y={ry:.3f})"
            )
            return False
        else:
            self.get_logger().info(
                f"[movement_allowed] Robot INSIDE allowed Y-range (y={ry:.3f})."
            )

        # -------------------------------------------------------
        # 3) If shape coords are given → check movement of shape
        # -------------------------------------------------------
        if shape_coords is not None:
            sx, sy = shape_coords
            self.get_logger().info(
                f"[movement_allowed] Checking shape movement: "
                f"shape_x={sx:.3f}, shape_y={sy:.3f}"
            )

            if self.last_shape_pos is None:
                self.last_shape_pos = (sx, sy)
                self.get_logger().info(
                    "[movement_allowed] First shape detection → ALLOWED."
                )
                return True

            last_x, last_y = self.last_shape_pos
            dist = math.hypot(sx - last_x, sy - last_y)

            self.get_logger().info(
                f"[movement_allowed] Shape movement distance = {dist:.3f} "
                f"(threshold={self.distance_threshold})"
            )

            if dist >= self.distance_threshold:
                self.last_shape_pos = (sx, sy)
                self.get_logger().info("[movement_allowed] Shape moved enough → ALLOWED.")
                return True
            else:
                self.get_logger().info("[movement_allowed] Shape too close → REJECTED.")
                return False

        # -------------------------------------------------------
        # 4) Fallback: robot-position–based movement logic
        # -------------------------------------------------------
        if self.last_shape_pos is None:
            self.last_shape_pos = (rx, ry)
            self.get_logger().info("[movement_allowed] First robot movement → ALLOWED.")
            return True

        last_x, last_y = self.last_shape_pos
        dist = math.hypot(rx - last_x, ry - last_y)

        self.get_logger().debug(
            f"[movement_allowed] Robot movement distance = {dist:.3f} "
            f"(threshold={self.distance_threshold})"
        )

        if dist >= self.distance_threshold:
            self.last_shape_pos = (rx, ry)
            self.get_logger().debug("[movement_allowed] Robot moved enough → ALLOWED.")
            return True

        self.get_logger().warn("[movement_allowed] Robot movement too small → REJECTED.")
        return False

    # ---------------- Core callback ----------------
    def request_cb(self, msg: String):
        req = msg.data.strip()
        self.last_req = req

        self.get_logger().info(f"Received request from eBot: {req}")

        if req == "RETURNING":
            self.pause_detection = True

        else:
            self.get_logger().warn(f"Unknown request: {req}")

    def lidar_callback(self, msg: LaserScan):
        # If we are currently holding after a detection → ignore scans
        self.lidar_frame = msg.header.frame_id
        
        if self.pause_detection:
            return

        # Convert polar LiDAR data to Cartesian coordinates
        angles = np.arange(msg.angle_min, msg.angle_max, msg.angle_increment)
        ranges = np.array(msg.ranges)

        # Remove invalid readings
        mask = np.isfinite(ranges)
        angles = angles[mask]
        ranges = ranges[mask]

        # Limit to side sectors only (your earlier logic)
        deg = np.degrees(angles)
        mask_deg = ((deg >= 60) & (deg <= 90)) | ((deg >= -90) & (deg <= -60))
        angles = angles[mask_deg]
        ranges = ranges[mask_deg]

        x = ranges * np.cos(angles)
        y = ranges * np.sin(angles)

        points = np.vstack((x, y)).T

        # Detect shapes
        self.detect_shapes(points, msg.header)

    # ---------------- Drawing ----------------

    def draw_shapes(self, img, contours, shapes):
        cy_center = 300

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 80 or area > 30000:
                continue

            approx = cv2.approxPolyDP(cnt, 0.04 * cv2.arcLength(cnt, True), True)
            x, y, w, h = cv2.boundingRect(approx)

            contour_mean_y = np.mean(cnt[:, :, 1])
            pos = "pos" if contour_mean_y < cy_center else "neg"

            # best-effort mapping by side
            shape = None
            for name, side in shapes.items():
                if side == pos:
                    shape = name
                    break

            if shape is None:
                shape = "unknown"

            # Draw
            if shape.startswith("unknown"):
                cv2.drawContours(img, [approx], -1, 180, 1)
                cv2.putText(img, shape, (x, y - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, 180, 1)
            else:
                cv2.drawContours(img, [approx], -1, 127, 2)
                cv2.putText(img, f"{shape} ({pos})", (x, y - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, 255, 1)
    
    # ---------------- Detection reporting + 2s stop ----------------

    def report_detection(self, status: str,shape_side: str = None):
        """
        status: one of FERTILIZER_REQUIRED, BAD_HEALTH, DOCK_STATION
        1. Get robot (x, y)
        2. Publish to /detection_status: "Status,x,y"
        3. Start 2s hold with zero cmd_vel
        """
        x, y, yaw = self.get_robot_pose()
        if x is None:
            x, y = 0.0, 0.0
        
        plant_id_val = 0
        if shape_side is not None:
            try:
                plant_id_val = int(self.plant_id(shape_side))
            except Exception as e:
                self.get_logger().warn(f"report_detection: plant_id computation failed: {e}")
                plant_id_val = 0

        msg = String()
        msg.data = f"{status},{x:.2f},{y:.2f},{plant_id_val}"
        self.detection_pub.publish(msg)
        self.get_logger().info(f"= = = = = = = = Detection: {msg.data} = = = = = = = ")
        
        # publish visual marker in RViz
        self.publish_detection_point(status, x, y)
        
        # # Start 2 second hold
        # self.is_holding = True
        # self.hold_until = self.get_clock().now() + Duration(seconds=2.0)

    # ---------------- Plant ID logic ----------------
    def plant_id(self, shape_side):
        """
        shape_side: "pos" or "neg" (from validate)
        Returns integer plant id (1..8) or 0 if not found / TF failure.
        Logic follows user's spec:
         - determine row by robot x:
             if x < 0.5 -> row1
             elif x < 2.5 -> row2
             else -> row3
         - row1 or row3 -> closest plant to robot
         - row2 -> use yaw to decide which half of plants to pick, and the mapping depends on yaw sign and shape_side
        """
        # sanity
        if shape_side not in ("pos", "neg"):
            return 0

        rx, ry, yaw = self.get_robot_pose()
        if rx is None:
            self.get_logger().warn("plant_id: TF failed, cannot compute plant id.")
            return 0

        # normalize yaw to [-pi, pi]
        yaw = math.atan2(math.sin(yaw), math.cos(yaw))

        def is_close(v, target, tol=0.40):
            return abs(v - target) <= tol

        # helper to find closest plant from a candidate list (by Euclidean distance)
        def closest_plant_from_candidates(candidates):
            """
            Returns closest plant among candidates,
            but ONLY from plants in front of the robot.
            Falls back to normal closest if no front plant exists.
            """

            front_candidates = []

            # Determine front direction based on yaw
            facing_pos_y = is_close(yaw, 0.0, 0.40)        # facing +Y
            facing_neg_y = is_close(yaw, -1.57, 0.40)      # facing -Y

            for pid in candidates:
                px, py = PLANT_NODES[pid]

                # FRONT CONDITION
                if facing_pos_y and py > ry+0.1:
                    front_candidates.append(pid)
                elif facing_neg_y and py < ry:
                    front_candidates.append(pid)

            # If we found valid front plants, use them
            use_candidates = front_candidates if front_candidates else candidates

            best_id = 0
            best_d = float('inf')

            for pid in use_candidates:
                px, py = PLANT_NODES[pid]
                d = math.hypot(px - rx, py - ry)
                if d < best_d:
                    best_d = d
                    best_id = pid

            return best_id


        # Determine robot row using rx (as per user's thresholds)
        if rx > -0.5:
            row = 1
            
        elif rx > -2.5:
            row = 2
        else:
            row = 3
        self.get_logger().info(f"Robot is in {row}")

        # prepare id groups:
        # plants 1..4 have x around -0.52 (as per your mapping), plants 5..8 around -2.39
        group_left = [5,6,7,8]   # x ~ -2
        group_right = [1,2,3,4]  # x ~ -0.5
        all_plants = list(PLANT_NODES.keys())

        # Row 1 or row 3: simply closest plant among all
        if row in (1, 3):
            return closest_plant_from_candidates(all_plants)

        # Row 2: need to consider yaw
        # yaw close to 0 (+/-0.4)
        if is_close(yaw, 0.0, 0.40):
            # self.get_logger().info(f"Robot is headling opp of home {yaw}")
            if shape_side == "pos":
                # pos -> choose closest with x > -2  (group_right = 1..4)
                return closest_plant_from_candidates(group_right)
            else:  # shape_side == 'neg'
                # neg -> choose closest with x < -2 (group_left = 5..8)
                return closest_plant_from_candidates(group_left)

        # yaw close to -1.57 (~ -pi/2)
        if is_close(yaw, -1.57, 0.40):
            # self.get_logger().info(f"Robot is headling toward home {yaw}")
            if shape_side == "neg":
                # pos -> choose closest with x < -2 (group_left)
                return closest_plant_from_candidates(group_left)
            else:
                # neg -> choose closest with x > -2 (group_right)
                return closest_plant_from_candidates(group_right)

        # fallback: yaw ambiguous -> pick nearest among all
        return closest_plant_from_candidates(all_plants)
    
    # ---------------- Shape transfrom to odom logic ----------------
    def shape_to_odom(self, px, py):
        p = PointStamped()
        p.header.frame_id = self.lidar_frame
        p.header.stamp = Time()
        p.point.x = px
        p.point.y = py
        p.point.z = 0.0

        p_odom = self.tf_buffer.transform(p, "odom", timeout=Duration(seconds=0.1))
        
        print(p_odom.point.x, p_odom.point.y) #''' just for debug purpose, remove when not needed'''
        
        return p_odom.point.x, p_odom.point.y
    
    # ---------------- High-level LiDAR → image → shapes ----------------
    # ---------------- Shape extraction (contours) ----------------
    def detect_shapes(self, points, header):
        scale = 100
        img = np.zeros((600, 600), dtype=np.uint8)
        cx, cy = 300, 300

        # Plot points into image
        for px, py in points:
            ix = int(cx + px * scale)
            iy = int(cy - py * scale)
            if 0 <= ix < 600 and 0 <= iy < 600:
                img[iy, ix] = 255

        # Preprocess
        img = cv2.GaussianBlur(img, (5, 5), 0)
        img = cv2.dilate(img, np.ones((3, 3), np.uint8), iterations=2)

        # Contours
        contours, _ = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # Classify shapes (unchanged)
        shapes = self.extract_shapes(contours, scale, cx, cy)
        
        self.draw_shapes(img, contours, shapes)

        # >>> ADD THIS BLOCK FOR OPENCV VISUALIZATION <<<
        cv2.imshow("LiDAR Contours", img)
        cv2.waitKey(1)
        # <<< END BLOCK >>>

        self.validate_shapes(shapes)

        # self.publish_shape_markers(shapes, contours)
    
    def extract_shapes(self, contours, scale, cx_img, cy_img):
        shapes = {}

        cy_center = 300
        unknown_id = 0  # unique ids for unknowns
        wall_id = 0     # unique ids for walls

        def vertex_angles(polygon):
            """
            polygon: Nx1x2 numpy array as returned by approx (int coordinates)
            returns: list of internal angles in degrees (len = N)
            """
            pts = polygon.reshape(-1, 2).astype(np.float64)
            N = pts.shape[0]
            angles = []
            for i in range(N):
                prev_pt = pts[(i - 1) % N]
                cur_pt  = pts[i]
                next_pt = pts[(i + 1) % N]

                v1 = prev_pt - cur_pt
                v2 = next_pt - cur_pt

                # normalize
                n1 = np.linalg.norm(v1)
                n2 = np.linalg.norm(v2)
                if n1 < 1e-6 or n2 < 1e-6:
                    angles.append(0.0)
                    continue

                cosang = np.dot(v1, v2) / (n1 * n2)
                # numerical safety
                cosang = max(-1.0, min(1.0, cosang))
                # internal angle in radians; arccos gives the angle between vectors (external to vertex),
                # for simple polygons this is the internal angle
                ang = math.degrees(math.acos(cosang))
                angles.append(ang)
            return angles

        def polygon_orientation(polygon):
            """
            Estimate polygon orientation (degrees) using minAreaRect. The angle returned
            is the rotation angle of the fitted rectangle.
            Returns angle in degrees in range [-90, 0) or [0, 180) depending on OpenCV version,
            so we normalize to [-90,90].
            """
            pts = polygon.reshape(-1, 2).astype(np.float32)
            rect = cv2.minAreaRect(pts)  # ((cx,cy),(w,h),angle)
            angle = rect[-1]
            # Normalize angle to [-90,90]
            if angle < -90:
                angle += 180
            elif angle > 90:
                angle -= 180
            return angle

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 80 or area > 30000:
                continue

            approx = cv2.approxPolyDP(cnt, 0.04 * cv2.arcLength(cnt, True), True)
            x, y, w, h = cv2.boundingRect(approx)
            
            M = cv2.moments(cnt)
            if M["m00"] == 0:
                continue

            cx = M["m10"] / M["m00"]
            cy = M["m01"] / M["m00"]

            px = (cx - cx_img) / scale
            py = (cy_img - cy) / scale


            # contour_mean_y = np.mean(cnt[:, :, 1])
            # pos = "pos" if contour_mean_y < cy_center else "neg"

            shape = "unknown"

            # compute angle features for this polygon
            angs = vertex_angles(approx)      # list of internal angles in degrees
            orient = polygon_orientation(approx)  # orientation in degrees

            # helpful statistics
            ang_mean = float(np.mean(angs)) if angs else 0.0
            ang_std  = float(np.std(angs))  if angs else 0.0
            ang_sorted = sorted(angs)

            # debug print — helpful while calibrating thresholds
            # you can switch to self.get_logger().debug(...) as needed
            # if len(approx) == 6:
            #     # check if any angle lies in [50, 70] degrees
            #     if any(50.0 <= a <= 70.0 for a in angs):
            #         self.get_logger().debug(
            #             f"poly verts={len(approx)} "
            #             f"w={w} h={h} area={area:.1f} "
            #             f"x={x} y={y} side={pos} "
            #             f"orient={orient:.1f} degs={angs}"
            #         )

            # wall detection (unchanged)
            if (len(approx) == 4 and 20 < w < 80 and h < 20 and 180 < y < 500):
                shape = "wall"
            elif len(approx) == 6 :  
                if 35 < w < 55 and 25 < h < 40 and 400 < area < 750: 
                    if any(50.0 <= a <= 70.0 for a in angs) and any(110.0 <= a <= 130.0 for a in angs):
                        print("[Triangle:]"
                            f"poly verts={len(approx)} "
                            f"w={w} h={h} area={area:.1f} "
                            f"x={x} y={y}"
                            f"orient={orient:.1f} degs={angs}"
                        )
                        shape = "triangle" 
            elif len(approx) == 8 and 35 < w < 45 and h < 45:
                shape = "square" 
            elif len(approx) == 7: 
                # print("pentagon:",w,h,area,x,y) 
                shape = "pentagon"
            # triangle: check vertex count (3), shape sizes and angle distribution
            # triangles should have 3 vertices and their internal angles sum ~180.
            # We use angle-based checks to be more robust: expect three angles, none nearly 0,
            # and mean angle ~60 deg (but can vary); check min/max to be within reasonable range.
            # elif len(approx) == 3:
            #     # angle heuristic — tune thresholds according to your data
            #     if (len(angs) == 3 and
            #         all(10.0 < a < 150.0 for a in angs) and   # no degenerate angles
            #         30.0 < ang_mean < 80.0):                  # mean angle roughly in triangle range
            #         shape = "triangle"

            # # square/rectangle: poly with 4 vertices but not "wall". Use angle ~90 deg check
            # elif len(approx) == 4:
            #     # internal angles should be near 90 deg for rectangle/square
            #     if len(angs) == 4 and all(60.0 < a < 120.0 for a in angs):
            #         # extra size filter to avoid calling it a square for tiny quads
            #         if 20 < w < 80 and h < 45:
            #             shape = "square"

            # # pentagon: 5 vertices; typical internal angle ~108 deg (regular pentagon)
            # elif len(approx) == 5:
            #     if len(angs) == 5 and all(60.0 < a < 160.0 for a in angs):
            #         # check mean close to 108±30 (tunable)
            #         if 80.0 < ang_mean < 140.0:
            #             shape = "pentagon"

            # # fallback: your previous condition for 6/7/8 vertices (you used weird counts earlier)
            # elif len(approx) == 6:
            #     # you previously printed "triangle" when len==6 — that looked odd.
            #     # If you have a specific mapping, test angles here similarly.
            #     pass

            # store
            if shape == "unknown":
                key = f"unknown{unknown_id}"
                unknown_id += 1
                shapes[key] = (px, py)
            elif shape == "wall":
                key = f"wall{wall_id}"
                wall_id += 1
                shapes[key] = (px, py)
            else:
                shapes[shape] = (px, py)

        # if any(s in shapes for s in ("square", "triangle", "pentagon","wall2")):
            # print(f"Shapes={shapes}")

        return shapes
    
    def validate_shapes(self, shapes):
        # if shape_world_positions is None:
        #     shape_world_positions = {}
        def side_from_py(py):
            return "pos" if py > 0 else "neg"

        # Collect all wall sides
        wall_sides = []
        for name, (px, py) in shapes.items():
            if name.startswith("wall"):
                wall_sides.append(side_from_py(py))

        # Need wall for all logic
        if not wall_sides:
            self.square_flag = False
            return

        # Count walls on each side
        wall_pos_count = sum(1 for s in wall_sides if s == "pos")
        wall_neg_count = sum(1 for s in wall_sides if s == "neg")

        # Decide "main wall side" for old logic (majority side)
        if wall_pos_count > wall_neg_count:
            wall_side = "pos"
        elif wall_neg_count > wall_pos_count:
            wall_side = "neg"
        else:
            # tie case - pick one consistently (say pos)
            wall_side = "pos"
        
        # ==== SQUARE using walls====
        if(wall_pos_count == 2 and wall_neg_count == 1):
            if self.movement_allowed() and not self.pending_alignment:
                self.pending_alignment = True
                self.pause_detection = True
                # self.delay_then(2.0, lambda: self.report_detection("BAD_HEALTH", shape_side="pos")) 
                pid = self.plant_id("pos")
                target_y = PLANT_NODES[pid][1] 

                self.wait_until_aligned(
                    target_y,
                    lambda : self._finalize_detection("BAD_HEALTH", "pos")
                )

            return
        if(wall_neg_count == 2 and wall_pos_count == 1):
            if self.movement_allowed() and not self.pending_alignment:
                self.pending_alignment = True
                self.pause_detection = True
                # self.delay_then(2.0, lambda: self.report_detection("BAD_HEALTH", shape_side="neg"))
                pid = self.plant_id("neg")
                target_y = PLANT_NODES[pid][1] 

                self.wait_until_aligned(
                    target_y,
                    lambda : self._finalize_detection("BAD_HEALTH", "neg")
                )
            return            

        # ==== TRIANGLE & SQUARE ====
        for name, (px, py) in shapes.items():
            if name.startswith("wall"):
                continue

            side = side_from_py(py)
            opposite = (side == "pos" and wall_side == "neg") or \
                       (side == "neg" and wall_side == "pos")

            if not opposite:
                continue

            # # ---- DOUBLE-TAP logic for square ----
            # if name == "square":
            #     if not self.square_flag:
            #         # first detection → arm the flag
            #         self.square_flag = True
            #     else:
            #         # second detection → check movement + report BAD_HEALTH
            #         if self.movement_allowed():
            #             coords = shape_world_positions.get(name, None)
            #             plant_id= self.plant_id(side)
            #             #self.schedule_delayed_publish("BAD_HEALTH")
            #             self.delay_then(3.0, lambda pid=plant_id: self.report_detection("BAD_HEALTH",pid))
                        
            #         self.square_flag = False
            #     continue

            # ---- Triangle instantly valid ----
            if name == "triangle":
                if self.movement_allowed() and not self.pending_alignment:
                    self.pending_alignment = True
                    self.pause_detection = True
                    #self.schedule_delayed_publish("FERTILIZER_REQUIRED")
                    
                    # self.delay_then(5.0, lambda side=side: self.report_detection("FERTILIZER_REQUIRED",shape_side=side))
                    sx, sy = shapes["triangle"]
                    _, shape_odom_y = self.shape_to_odom(sx, sy)
                    target_y = shape_odom_y
                    # pid = self.plant_id(side)
                    # target_y = PLANT_NODES[pid][1] 

                    self.wait_until_aligned(
                        target_y,
                        lambda side=side: self._finalize_detection("FERTILIZER_REQUIRED", side)
                    )
                self.square_flag = False
                continue

        # ==== PENTAGON VALIDATION ====
        if "pentagon" in shapes:
            px, py = shapes["pentagon"]
            p_side = side_from_py(py)

            opposite_to_wall = (
                (p_side == "pos" and wall_side == "neg") or
                (p_side == "neg" and wall_side == "pos")
            )

            if opposite_to_wall:
                unknown_count = 0
                for n, (ux, uy) in shapes.items():
                    if "unknown" in n and side_from_py(uy) == p_side:
                        unknown_count += 1

                if unknown_count >= 1:
                    # print('DOCK_STATION condition stified triggering movement_allowed')
                    if self.movement_allowed():
                        #self.schedule_delayed_publish("DOCK_STATION")
                        # self.delay_then(8.0, lambda: self.report_detection("DOCK_STATION"))
                        sx, sy = shapes["pentagon"]   # example
                        _, shape_odom_y = self.shape_to_odom(sx, sy)
                        target_y = shape_odom_y

                        self.wait_until_aligned(
                            target_y,
                            lambda : self._finalize_detection("DOCK_STATION", None)
                        )

def main(args=None):


    rclpy.init(args=args)
    node = LiDARShapeDetector()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
