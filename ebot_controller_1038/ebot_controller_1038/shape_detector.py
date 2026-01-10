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
from sensor_msgs.msg import Image
from cv_bridge import CvBridge


#plants Location for finding Plant__IDS
PLANT_NODES = {
    1: (1.4500, -0.8250),
    2: (2.2000, -0.8250),
    3: (2.9500, -0.8250),
    4: (3.7000, -0.8250),
    
    5: (1.3500,  1.0060),
    6: (2.1000,  1.0060),
    7: (2.8500,  1.0060),
    8: (3.6000,  1.0060),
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
        self.debug_img_pub = self.create_publisher(Image,'/shape_detector/debug_image',10)

        self.bridge = CvBridge()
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
    
    #----------------------------------------------------------
    # ---------------- Shape marker publishing ----------------
    #----------------------------------------------------------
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

    def publish_debug_image(self, img):
        """
        Publish OpenCV grayscale image to RViz as sensor_msgs/Image
        """
        try:
            ros_img = self.bridge.cv2_to_imgmsg(img, encoding="mono8")
            ros_img.header.stamp = self.get_clock().now().to_msg()
            ros_img.header.frame_id = "odom"  # frame doesn't matter for Image
            self.debug_img_pub.publish(ros_img)
        except Exception as e:
            self.get_logger().warn(f"Debug image publish failed: {e}")

    # def delay_then(self, seconds, callback):
    #     # ROS2 Humble has no oneshot timer → create timer then cancel inside wrapper
    #     def wrapper():
    #         try:
    #             callback()
    #         finally:
    #             timer.cancel()   # cancel after first execution

    #     timer = self.create_timer(seconds, wrapper)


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
        if rx is None:
            self.get_logger().warn("movement_allowed: TF failed → rejecting detection.")
            return False

        self.get_logger().debug(f"[movement_allowed] Robot pose: x={rx:.3f}, y={ry:.3f}")

        # -------------------------------------------------------
        # 2) Y-RANGE VALIDATION
        # -------------------------------------------------------
        if not (0.5 <= rx <= 4.0):
            self.get_logger().warn(
                f"[movement_allowed] REJECT: Robot outside X-range "
                f"(allowed: 0.5 to 4.0, current X={rx:.3f})"
            )
            return False
        else:
            self.get_logger().info(
                f"[movement_allowed] Robot INSIDE allowed X-range (X={rx:.3f})."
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

        self.check_row1_dock_station()
        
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
    def draw_shapes(self, img, contour_labels):
        for item in contour_labels:
            cnt   = item["contour"]
            name  = item["shape"]
            area  = item["area"]
            verts = item["verts"]
            px    = item["px"]
            py    = item["py"]

            x, y, w, h = cv2.boundingRect(cnt)

            # Color by shape
            if name == "triangle":
                color = (255,)
            elif name == "square":
                color = (200,)
            elif name == "pentagon":
                color = (150,)
            elif name == "wall":
                color = (100,)
            else:
                color = (80,)

            cv2.drawContours(img, [cnt], -1, color, 2)

            label = f"{name} | v={verts} a={area} | ({px:.2f},{py:.2f})"
            cv2.putText(
                img,
                label,
                (x, y - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1
            )

    #-----------------------------------------------------
    #---------------- Helper Functions --------------------
    #-----------------------------------------------------
    # ---------------- Plant ID logic ----------------
    def plant_id(self,shape_side):
        """
        Returns the ID of the closest plant (Euclidean distance).
        Returns 0 if TF fails.
        """

        rx, ry, _ = self.get_robot_pose()
        if rx is None:
            self.get_logger().warn("plant_id: TF failed, cannot compute plant id.")
            return 0

        best_id = 0
        best_d = float('inf')

        for pid, (px, py) in PLANT_NODES.items():
            d = math.hypot(px - rx, py - ry)
            if d < best_d:
                best_d = d
                best_id = pid

        self.get_logger().info(f"Closest plant: {best_id}, distance: {best_d:.2f}")
        return best_id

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

    def check_row1_dock_station(self):
        """
        Independent rule:
        If robot is in row-1 (y < -1) and x ≈ 2 ± 0.25,
        trigger DOCK_STATION exactly once per entry.
        """

        if self.pending_alignment:
            return

        rx, ry, _ = self.get_robot_pose()
        if rx is None:
            return

        # Condition
        in_row1 = ry < -1.0
        near_x2 = abs(rx - 2.0) <= 0.25

        if in_row1 and near_x2:
            if not self.row1_dock_triggered:
                self.get_logger().info(
                    "[ROW-1 CHECK] Robot at row-1 & x≈2 → DOCK_STATION"
                )

                self.row1_dock_triggered = True
                self.pending_alignment = True
                self.pause_detection = True

                self.wait_until_aligned(
                    2.0,
                    lambda: self._finalize_detection("DOCK_STATION", None)
                )
        else:
            # reset latch when robot leaves the zone
            self.row1_dock_triggered = False

    
    #-----------------------------------------------------
    #---------------- Main Logic Functions --------------------
    #-----------------------------------------------------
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
        shapes, contour_labels = self.extract_shapes(contours, scale, cx, cy)
        
        self.draw_shapes(img, contour_labels)
        
        self.publish_debug_image(img)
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

        contour_labels = []  # list of (contour, label) tuples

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
                    acute_cnt  = sum(1 for a in angs if 45 <= a <= 70)
                    obtuse_cnt = sum(1 for a in angs if 120 <= a <= 140)

                    if acute_cnt >= 2 and obtuse_cnt >= 1:
                        
                        # print("[Triangle:]"
                        #     f"poly verts={len(approx)} "
                        #     f"w={w} h={h} area={area:.1f} "
                        #     f"x={x} y={y}"
                        #     f"orient={orient:.1f} degs={angs}"
                        # )
                        shape = "triangle" 
            elif len(approx) == 8:
                print("[Square:]"
                    f"verts={len(approx)} "
                    f"w={w} h={h} area={area:.1f} "
                    f"orient={orient:.1f} "
                    f"degs={angs}"
                )
                if (30 < w < 45 and 30 < h < 45 and abs(w - h) <= 5):

                    near_90_cnt = sum(1 for a in angs if 70.0 <= a <= 110.0)
                    angle_std = np.std(angs)
                    

                    if near_90_cnt >= 8 and angle_std < 10:
                        # print("[Square:]"
                        #     f"verts={len(approx)} "
                        #     f"w={w} h={h} area={area:.1f} "
                        #     f"orient={orient:.1f} "
                        #     f"degs={angs}"
                        # )
                        shape = "square"

            # elif len(approx) == 7: 
            #     # print("pentagon:",w,h,area,x,y) 
            #     shape = "pentagon"
                
            # Store shape with unique keys if needed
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

            contour_labels.append({
                "contour": approx,
                "shape": shape,
                "px": px,
                "py": py,
                "area": int(area),
                "verts": len(approx)
            })


        # if any(s in shapes for s in ("square", "triangle", "pentagon","wall2")):
            # print(f"Shapes={shapes}")

        return shapes, contour_labels
    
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
        # if(wall_pos_count == 2 and wall_neg_count == 1):
        #     if self.movement_allowed() and not self.pending_alignment:
        #         self.pending_alignment = True
        #         self.pause_detection = True
        #         # self.delay_then(2.0, lambda: self.report_detection("BAD_HEALTH", shape_side="pos")) 
        #         pid = self.plant_id("pos")
        #         target_x = PLANT_NODES[pid][0] 

        #         self.wait_until_aligned(
        #             target_x,
        #             lambda : self._finalize_detection("BAD_HEALTH", "pos")
        #         )

        #     return
        
        # if(wall_neg_count == 2 and wall_pos_count == 1):
        #     if self.movement_allowed() and not self.pending_alignment:
        #         self.pending_alignment = True
        #         self.pause_detection = True
        #         # self.delay_then(2.0, lambda: self.report_detection("BAD_HEALTH", shape_side="neg"))
        #         pid = self.plant_id("neg")
        #         target_x = PLANT_NODES[pid][0] 

        #         self.wait_until_aligned(
        #             target_x,
        #             lambda : self._finalize_detection("BAD_HEALTH", "neg")
        #         )
        #     return            

        # ==== TRIANGLE ====
        for name, (px, py) in shapes.items():
            if name.startswith("wall"):
                continue

            side = side_from_py(py)
            opposite = (side == "pos" and wall_side == "neg") or \
                       (side == "neg" and wall_side == "pos")

            if not opposite:
                continue

        #     # # ---- DOUBLE-TAP logic for square ----
            if name == "square":
                if self.movement_allowed() and not self.pending_alignment:
                    self.pending_alignment = True
                    self.pause_detection = True
                    sx, sy = shapes["square"]
                    shape_odom_x, _ = self.shape_to_odom(sx, sy)
                    target_x = shape_odom_x
                    # second detection → check movement + report BAD_HEALTH
                    self.wait_until_aligned(
                        target_x,
                        lambda side=side: self._finalize_detection("BAD_HEALTH", side)
                    )
                    self.square_flag = False
                continue

            # ---- Triangle instantly valid ----
            if name == "triangle":
                if self.movement_allowed() and not self.pending_alignment:
                    self.pending_alignment = True
                    self.pause_detection = True
                    #self.schedule_delayed_publish("FERTILIZER_REQUIRED")
                    
                    # self.delay_then(5.0, lambda side=side: self.report_detection("FERTILIZER_REQUIRED",shape_side=side))
                    sx, sy = shapes["triangle"]
                    shape_odom_x, shape_odom_y = self.shape_to_odom(sx, sy)
                    target_x = shape_odom_x
                    # pid = self.plant_id(side)
                    # target_x = PLANT_NODES[pid][0] 
                    # 🚨 NEW RULE: triangle in first row → DOCK STATION
                    if shape_odom_y < -1.0:
                        self.get_logger().info(
                            "[TRIANGLE] Detected in first row (y < -1) → DOCK_STATION"
                        )
                        self.wait_until_aligned(
                            target_x,
                            lambda: self._finalize_detection("DOCK_STATION", None)
                        )
                    else:

                        self.wait_until_aligned(
                            target_x,
                            lambda side=side: self._finalize_detection("FERTILIZER_REQUIRED", side)
                        )
                self.square_flag = False
                return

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
                        shape_odom_x, _ = self.shape_to_odom(sx, sy)
                        target_x = shape_odom_x

                        self.wait_until_aligned(
                            target_x,
                            lambda : self._finalize_detection("DOCK_STATION", None)
                        )

    def wait_until_aligned(self, target_x, callback, tolerance=0.01):
        """
        Non-blocking alignment checker.
        Checks robot Y against target_x every 50ms.
        Calls callback() once aligned.
        """
        def checker():
            x, y, yaw = self.get_robot_pose()
            if x is None:
                return  # odom not ready
            
            if abs(x - target_x) <= tolerance:
                callback()
                timer.cancel()  # stop checking once done

        timer = self.create_timer(0.05, checker)
    
    def _finalize_detection(self, status, side):
        self.report_detection(status, shape_side=side)
        self.pending_alignment = False
        self.pause_detection = False

    # ---------------- Detection reporting + stop ----------------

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

def main(args=None):


    rclpy.init(args=args)
    node = LiDARShapeDetector()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
