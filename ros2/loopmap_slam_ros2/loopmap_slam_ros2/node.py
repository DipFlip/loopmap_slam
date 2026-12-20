"""Real-time ROS 2 Jazzy node for streaming interlaced LoopMap-SLAM."""

from __future__ import annotations

from collections import deque
import queue
import threading

from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped, TransformStamped
from nav_msgs.msg import Odometry, Path as NavPath
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import Image, Imu, PointCloud2, PointField
from std_msgs.msg import Header
from std_srvs.srv import Trigger
from tf2_ros import TransformBroadcaster

from loopmap_slam.config import SlamConfig
from loopmap_slam.filtering import is_imu_moving
from loopmap_slam.slam import InterlacedLoopMapSLAM


def _stamp_to_sec(stamp) -> float:
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9


def _sec_to_ros_time(sec: float):
    from builtin_interfaces.msg import Time as RosTime

    s = int(sec)
    ns = int(round((sec - s) * 1e9))
    if ns >= 1_000_000_000:
        s += 1
        ns -= 1_000_000_000
    msg = RosTime()
    msg.sec = max(0, s)
    msg.nanosec = max(0, ns)
    return msg


def _pack_xyzrgb_pointcloud2(header: Header, pts: np.ndarray, cols_u8: np.ndarray) -> PointCloud2:
    """Pack float32 XYZ + uint8 RGB into a standard RViz2 PointCloud2 message."""
    n = len(pts)
    msg = PointCloud2()
    msg.header = header
    msg.height = 1
    msg.width = n
    msg.is_dense = True
    msg.is_bigendian = False
    msg.fields = [
        PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
        PointField(name="rgb", offset=12, datatype=PointField.FLOAT32, count=1),
    ]
    msg.point_step = 16
    msg.row_step = 16 * n
    if n == 0:
        msg.data = b""
        return msg

    rgb_u32 = (
        (cols_u8[:, 0].astype(np.uint32) << 16)
        | (cols_u8[:, 1].astype(np.uint32) << 8)
        | cols_u8[:, 2].astype(np.uint32)
    )
    buf = np.empty(n, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("rgb", "<u4")])
    buf["x"] = pts[:, 0].astype(np.float32)
    buf["y"] = pts[:, 1].astype(np.float32)
    buf["z"] = pts[:, 2].astype(np.float32)
    buf["rgb"] = rgb_u32
    msg.data = buf.tobytes()
    return msg


class LoopMapSlamNode(Node):
    """Subscribes to monocular images (+ optional IMU) and publishes odometry, path, TF, and PointCloud2."""

    def __init__(self) -> None:
        super().__init__("loopmap_slam_node")

        self.declare_parameter("image_topic", "/camera/image_raw")
        self.declare_parameter("imu_topic", "")
        self.declare_parameter("map_frame", "map")
        self.declare_parameter("camera_frame", "camera_optical_frame")
        self.declare_parameter("publish_tf", True)

        self.declare_parameter("checkpoint", "facebook/loopmap")
        self.declare_parameter("device", "auto")
        self.declare_parameter("accelerate", "auto")
        self.declare_parameter("auto_keyframe", True)
        self.declare_parameter("long_side", 512)
        self.declare_parameter("anchor_long_side", 384)
        self.declare_parameter("window", 32)
        self.declare_parameter("overlap", 8)
        self.declare_parameter("k_submap", 3)
        self.declare_parameter("k_anchor", 6)
        self.declare_parameter("max_anchor_patches", 84000)
        self.declare_parameter("anchor_every", 10)
        self.declare_parameter("enable_loop_bridges", True)
        self.declare_parameter("filter_bad_frames", True)
        self.declare_parameter("imu_gyro_rms_thresh", 0.08)
        self.declare_parameter("imu_accel_std_thresh", 0.25)

        self.declare_parameter("publish_points", True)
        self.declare_parameter("max_publish_points", 120_000)
        self.declare_parameter("filter_sky", True)
        self.declare_parameter("voxel_size_m", 0.06)
        self.declare_parameter("output_ply", "")

        self.map_frame = str(self.get_parameter("map_frame").value)
        self.camera_frame = str(self.get_parameter("camera_frame").value)
        self.publish_tf = bool(self.get_parameter("publish_tf").value)
        self.publish_points = bool(self.get_parameter("publish_points").value)
        self.max_publish_points = int(self.get_parameter("max_publish_points").value)
        self.output_ply = str(self.get_parameter("output_ply").value)

        self.cfg = SlamConfig(
            checkpoint=str(self.get_parameter("checkpoint").value),
            device=str(self.get_parameter("device").value),
            accelerate=str(self.get_parameter("accelerate").value),
            long_side=int(self.get_parameter("long_side").value),
            anchor_long_side=int(self.get_parameter("anchor_long_side").value),
            window=int(self.get_parameter("window").value),
            overlap=int(self.get_parameter("overlap").value),
            k_submap=int(self.get_parameter("k_submap").value),
            k_anchor=int(self.get_parameter("k_anchor").value),
            max_anchor_patches=int(self.get_parameter("max_anchor_patches").value),
            anchor_every=int(self.get_parameter("anchor_every").value),
            enable_loop_bridges=bool(self.get_parameter("enable_loop_bridges").value),
            auto_keyframe=bool(self.get_parameter("auto_keyframe").value),
            filter_bad_frames=bool(self.get_parameter("filter_bad_frames").value),
            imu_gyro_rms_thresh=float(self.get_parameter("imu_gyro_rms_thresh").value),
            imu_accel_std_thresh=float(self.get_parameter("imu_accel_std_thresh").value),
            filter_sky=bool(self.get_parameter("filter_sky").value),
            voxel_size_m=float(self.get_parameter("voxel_size_m").value),
        )

        self.get_logger().info(f"Loading LoopMap model ({self.cfg.checkpoint}) on {self.cfg.device}...")
        self.slam = InterlacedLoopMapSLAM(self.cfg)
        self.bridge = CvBridge()

        # Non-blocking frame queue & IMU ring buffer
        self._frame_queue: queue.Queue[tuple[np.ndarray, float] | None] = queue.Queue(maxsize=64)
        self._imu_lock = threading.Lock()
        self._imu_buf: deque[tuple[float, list[float], list[float]]] = deque(maxlen=500)
        self._last_ingested_ts: float = -1e9
        self._stop_event = threading.Event()
        self._slam_lock = threading.Lock()

        # Publishers & TF
        self.odom_pub = self.create_publisher(Odometry, "slam/odometry", 10)
        self.path_pub = self.create_publisher(NavPath, "slam/path", 10)
        self.pts_pub = self.create_publisher(PointCloud2, "slam/points", 2)
        self.tf_broadcaster = TransformBroadcaster(self) if self.publish_tf else None

        # Subscriptions
        image_topic = str(self.get_parameter("image_topic").value)
        imu_topic = str(self.get_parameter("imu_topic").value)
        self.create_subscription(Image, image_topic, self._on_image, qos_profile_sensor_data)
        if imu_topic:
            self.create_subscription(Imu, imu_topic, self._on_imu, qos_profile_sensor_data)
            self.get_logger().info(f"IMU motion gating enabled on {imu_topic}")
        self.create_service(Trigger, "~/finish", self._on_finish)

        # Dedicated GPU inference worker thread
        self._worker = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker.start()
        self.get_logger().info(f"LoopMap-SLAM node ready (subscribing to {image_topic}, auto_keyframe={self.cfg.auto_keyframe})")

    def _on_imu(self, msg: Imu) -> None:
        ts = _stamp_to_sec(msg.header.stamp)
        w = [msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z]
        a = [msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z]
        with self._imu_lock:
            self._imu_buf.append((ts, w, a))

    def _imu_indicates_motion(self, ts: float, window_s: float = 0.5) -> bool:
        with self._imu_lock:
            if not self._imu_buf:
                return True
            samples = [item for item in self._imu_buf if abs(item[0] - ts) <= window_s]
        if not samples:
            return True
        gyro = np.asarray([s[1] for s in samples], dtype=np.float64)
        accel = np.asarray([s[2] for s in samples], dtype=np.float64)
        return is_imu_moving(
            gyro,
            accel,
            gyro_rms_thresh=self.cfg.imu_gyro_rms_thresh,
            accel_std_thresh=self.cfg.imu_accel_std_thresh,
        )

    def _on_image(self, msg: Image) -> None:
        ts = _stamp_to_sec(msg.header.stamp)
        # Lightweight pre-throttle at 10 Hz when auto_keyframe is on (adaptive pacing runs inside SLAM)
        if (ts - self._last_ingested_ts) < 0.10:
            return
        if not self._imu_indicates_motion(ts):
            return
        try:
            rgb = self.bridge.imgmsg_to_cv2(msg, desired_encoding="rgb8")
        except Exception as exc:
            self.get_logger().warn(f"cv_bridge conversion failed: {exc}")
            return
        self._last_ingested_ts = ts
        # Keep only fresh frames if GPU worker is momentarily busy during an anchor update
        if self._frame_queue.full():
            try:
                self._frame_queue.get_nowait()
            except queue.Empty:
                pass
        try:
            self._frame_queue.put_nowait((rgb, ts))
        except queue.Full:
            pass

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                item = self._frame_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if item is None:
                break
            rgb, ts = item
            with self._slam_lock:
                # Feed live queue fill fraction as backpressure so slower GPUs (e.g. Orin) self-pace cleanly
                if self.slam._kf_selector is not None and self.slam.submaps:
                    q_press = self._frame_queue.qsize() / max(1, self._frame_queue.maxsize)
                    if q_press > 0.15:
                        self.slam._kf_selector.update_compute_budget(
                            self.slam._kf_selector._ema_sec_per_kf or 0.25, queue_pressure=q_press
                        )
                upd = self.slam.add_frame(rgb, ts)
                if upd is not None:
                    self._publish_state(upd.anchor_updated)

    def _publish_state(self, publish_cloud: bool) -> None:
        c2w, _ = self.slam.get_trajectory("global")
        if len(c2w) == 0:
            return
        stamps = self.slam.timestamps[: len(c2w)]
        latest_t = _sec_to_ros_time(stamps[-1])

        # Odometry & TF for latest keyframe
        T = c2w[-1]
        q = Rotation.from_matrix(T[:3, :3]).as_quat()
        odom = Odometry()
        odom.header.stamp = latest_t
        odom.header.frame_id = self.map_frame
        odom.child_frame_id = self.camera_frame
        odom.pose.pose.position.x = float(T[0, 3])
        odom.pose.pose.position.y = float(T[1, 3])
        odom.pose.pose.position.z = float(T[2, 3])
        odom.pose.pose.orientation.x = float(q[0])
        odom.pose.pose.orientation.y = float(q[1])
        odom.pose.pose.orientation.z = float(q[2])
        odom.pose.pose.orientation.w = float(q[3])
        self.odom_pub.publish(odom)

        if self.tf_broadcaster is not None:
            tf_msg = TransformStamped()
            tf_msg.header.stamp = latest_t
            tf_msg.header.frame_id = self.map_frame
            tf_msg.child_frame_id = self.camera_frame
            tf_msg.transform.translation.x = float(T[0, 3])
            tf_msg.transform.translation.y = float(T[1, 3])
            tf_msg.transform.translation.z = float(T[2, 3])
            tf_msg.transform.rotation = odom.pose.pose.orientation
            self.tf_broadcaster.sendTransform(tf_msg)

        # Full corrected trajectory path
        path = NavPath()
        path.header.stamp = latest_t
        path.header.frame_id = self.map_frame
        for Ti, ti in zip(c2w, stamps):
            ps = PoseStamped()
            ps.header.stamp = _sec_to_ros_time(ti)
            ps.header.frame_id = self.map_frame
            qi = Rotation.from_matrix(Ti[:3, :3]).as_quat()
            ps.pose.position.x = float(Ti[0, 3])
            ps.pose.position.y = float(Ti[1, 3])
            ps.pose.position.z = float(Ti[2, 3])
            ps.pose.orientation.x = float(qi[0])
            ps.pose.orientation.y = float(qi[1])
            ps.pose.orientation.z = float(qi[2])
            ps.pose.orientation.w = float(qi[3])
            path.poses.append(ps)
        self.path_pub.publish(path)

        # Publish deduplicated point cloud on global anchor updates (or first submap)
        if self.publish_points and (publish_cloud or len(self.slam.submaps) == 1):
            pts, cols = self.slam.get_pointcloud(max_pts=self.max_publish_points, run_sor=False)
            hdr = Header(stamp=latest_t, frame_id=self.map_frame)
            self.pts_pub.publish(_pack_xyzrgb_pointcloud2(hdr, pts, cols))

    def _on_finish(self, _req: Trigger.Request, resp: Trigger.Response) -> Trigger.Response:
        with self._slam_lock:
            self.slam.finish()
            self._publish_state(publish_cloud=True)
            msg = f"Finished {self.slam.num_frames} frames across {len(self.slam.submaps)} submaps."
            if self.output_ply:
                n = self.slam.export_ply(self.output_ply)
                msg += f" Saved {n} pts to {self.output_ply}."
        resp.success = True
        resp.message = msg
        return resp

    def shutdown(self) -> None:
        self._stop_event.set()
        try:
            self._frame_queue.put_nowait(None)
        except queue.Full:
            pass
        self._worker.join(timeout=5.0)
        if self.output_ply and self.slam.submaps:
            with self._slam_lock:
                self.slam.finish()
                self.slam.export_ply(self.output_ply)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = LoopMapSlamNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.shutdown()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
