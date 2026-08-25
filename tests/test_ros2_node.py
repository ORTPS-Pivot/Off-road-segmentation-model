import unittest
import time
import cv2
import numpy as np
import torch

try:
    import rclpy
    from sensor_msgs.msg import Image as ROSImage
    from vision_msgs.msg import Detection2DArray
    from cv_bridge import CvBridge
    from offroad_terrain_perception.ros_node import TerrainPerceptionNode
    ROS2_AVAILABLE = True
except ImportError:
    ROS2_AVAILABLE = False


@unittest.skipUnless(ROS2_AVAILABLE, "ROS 2 dependencies not installed")
class TestROS2PerceptionNode(unittest.TestCase):
    """
    Test suite for ROS 2 TerrainPerceptionNode subscription, inference, publishing,
    and streaming FPS performance.
    """

    @classmethod
    def setUpClass(cls):
        if ROS2_AVAILABLE:
            rclpy.init()

    @classmethod
    def tearDownClass(cls):
        if ROS2_AVAILABLE:
            rclpy.shutdown()

    def test_node_topics_and_fps(self):
        node = TerrainPerceptionNode()
        bridge = CvBridge()

        # Received topic messages storage
        published_seg = []
        published_det = []
        published_dash = []

        sub_seg = node.create_subscription(
            ROSImage,
            '/terrain/segmentation',
            lambda msg: published_seg.append(msg),
            50
        )
        sub_det = node.create_subscription(
            Detection2DArray,
            '/terrain/detections',
            lambda msg: published_det.append(msg),
            50
        )
        sub_dash = node.create_subscription(
            ROSImage,
            '/terrain/dashboard',
            lambda msg: published_dash.append(msg),
            50
        )

        # Create test frame (266x476) - model native resolution for optimal benchmark
        frame = np.zeros((266, 476, 3), dtype=np.uint8)
        cv2.rectangle(frame, (50, 50), (150, 150), (34, 139, 34), -1) # Simulated green terrain

        ros_img_msg = bridge.cv2_to_imgmsg(frame, encoding='bgr8')
        ros_img_msg.header.frame_id = 'camera_frame'

        num_frames = 15
        start_time = time.time()

        for _ in range(num_frames):
            ros_img_msg.header.stamp = node.get_clock().now().to_msg()
            node.image_callback(ros_img_msg)
            rclpy.spin_once(node, timeout_sec=0)

        total_elapsed = time.time() - start_time
        fps = num_frames / total_elapsed

        print(f"\n[FPS BENCHMARK] Processed {num_frames} frames in {total_elapsed:.4f}s -> {fps:.2f} FPS (Device: {node.device_str})")

        # Spin to flush any remaining subscriber callbacks
        spin_start = time.time()
        while (len(published_seg) < num_frames or len(published_det) < num_frames or len(published_dash) < num_frames) and (time.time() - spin_start < 2.0):
            rclpy.spin_once(node, timeout_sec=0.01)

        # Verify messages generated and received by subscribers
        self.assertEqual(len(published_seg), num_frames)
        self.assertEqual(len(published_det), num_frames)
        self.assertEqual(len(published_dash), num_frames)

        # Verify segmentation message properties
        seg_img = bridge.imgmsg_to_cv2(published_seg[0], desired_encoding='bgr8')
        self.assertEqual(seg_img.shape, (266, 476, 3))

        # Verify dashboard message properties (3-panel horizontal layout)
        dash_img = bridge.imgmsg_to_cv2(published_dash[0], desired_encoding='bgr8')
        self.assertEqual(dash_img.shape, (266, 476 * 3, 3))

        # Verify detections message format
        det_array = published_det[0]
        self.assertIsInstance(det_array, Detection2DArray)
        self.assertEqual(det_array.header.frame_id, 'camera_frame')

        node.destroy_node()


if __name__ == '__main__':
    unittest.main()
