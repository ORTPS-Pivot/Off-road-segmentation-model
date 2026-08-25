import sys
import logging
import time

try:
    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import Image as ROSImage
    from vision_msgs.msg import Detection2DArray, Detection2D, ObjectHypothesisWithPose
    from cv_bridge import CvBridge
    ROS2_AVAILABLE = True
except ImportError:
    ROS2_AVAILABLE = False

import cv2
import numpy as np
import torch

from offroad_terrain_perception.constants import CLASS_NAMES, N_CLASSES
from offroad_terrain_perception.dataset import mask_to_color
from offroad_terrain_perception.visualization import draw_labels, build_dashboard
from offroad_terrain_perception.detector import extract_detections
from offroad_terrain_perception.models import TerrainPerceptionModel

logger = logging.getLogger("TerrainPerceptionNode")

class TerrainPerceptionNode(Node if ROS2_AVAILABLE else object):
    """
    ROS 2 Node for real-time off-road terrain perception and vision detections.
    Subscribes to live camera feed, computes semantic segmentation, and publishes
    color-coded segmentation masks, 2D hazard detections, and visual perception dashboards.
    """
    def __init__(self):
        if not ROS2_AVAILABLE:
            raise RuntimeError("ROS 2 (rclpy, sensor_msgs, vision_msgs, cv_bridge) is not available in this environment.")

        super().__init__('terrain_perception_node')

        # Declare parameters with default values
        self.declare_parameter('image_topic', '/camera/image_raw')
        self.declare_parameter('segmentation_topic', '/terrain/segmentation')
        self.declare_parameter('detections_topic', '/terrain/detections')
        self.declare_parameter('dashboard_topic', '/terrain/dashboard')
        self.declare_parameter('model_path', 'segmentation_head.pth')
        self.declare_parameter('device', 'cuda' if torch.cuda.is_available() else 'cpu')
        self.declare_parameter('min_contour_area', 800)
        self.declare_parameter('frame_id', '')

        # Fetch parameter values
        self.image_topic = self.get_parameter('image_topic').get_parameter_value().string_value
        self.segmentation_topic = self.get_parameter('segmentation_topic').get_parameter_value().string_value
        self.detections_topic = self.get_parameter('detections_topic').get_parameter_value().string_value
        self.dashboard_topic = self.get_parameter('dashboard_topic').get_parameter_value().string_value
        self.model_path = self.get_parameter('model_path').get_parameter_value().string_value
        self.device_str = self.get_parameter('device').get_parameter_value().string_value
        self.min_contour_area = self.get_parameter('min_contour_area').get_parameter_value().integer_value
        self.param_frame_id = self.get_parameter('frame_id').get_parameter_value().string_value

        self.get_logger().info(f"Initializing TerrainPerceptionNode on device: {self.device_str}")
        self.get_logger().info(f"Subscribing to: {self.image_topic}")
        self.get_logger().info(f"Publishing segmentation to: {self.segmentation_topic}")
        self.get_logger().info(f"Publishing detections to: {self.detections_topic}")
        self.get_logger().info(f"Publishing dashboard to: {self.dashboard_topic}")

        # Initialize perception model
        self.model = TerrainPerceptionModel(
            model_path=self.model_path,
            device=self.device_str
        )

        self.bridge = CvBridge()

        # Publishers
        self.seg_pub = self.create_publisher(ROSImage, self.segmentation_topic, 50)
        self.det_pub = self.create_publisher(Detection2DArray, self.detections_topic, 50)
        self.dash_pub = self.create_publisher(ROSImage, self.dashboard_topic, 50)

        # Subscription
        self.sub = self.create_subscription(
            ROSImage,
            self.image_topic,
            self.image_callback,
            50
        )

        self.frame_count = 0
        self.start_time = time.time()

    def image_callback(self, msg: ROSImage):
        """
        Process incoming camera frame message and publish perception outputs.
        """
        try:
            cv_frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().error(f"Failed to convert ROS image: {e}")
            return

        # 1. Run perception model inference
        pred_mask, _ = self.model.predict(cv_frame, return_logits=False)

        # 2. Generate color-coded segmentation mask
        color_mask = mask_to_color(pred_mask)
        color_mask_bgr = cv2.cvtColor(color_mask, cv2.COLOR_RGB2BGR)

        # 3. Generate perception overlay & dashboard
        overlay = cv2.addWeighted(cv_frame, 0.45, color_mask_bgr, 0.65, 0)
        overlay = draw_labels(overlay, pred_mask, min_area=self.min_contour_area)
        dashboard_bgr = build_dashboard(cv_frame, color_mask_bgr, overlay)

        # Determine frame_id
        frame_id = self.param_frame_id if self.param_frame_id else msg.header.frame_id

        # 4. Publish Color-Coded Segmentation Topic
        seg_msg = self.bridge.cv2_to_imgmsg(color_mask_bgr, encoding='bgr8')
        seg_msg.header = msg.header
        seg_msg.header.frame_id = frame_id
        self.seg_pub.publish(seg_msg)

        # 5. Publish Dashboard Topic
        dash_msg = self.bridge.cv2_to_imgmsg(dashboard_bgr, encoding='bgr8')
        dash_msg.header = msg.header
        dash_msg.header.frame_id = frame_id
        self.dash_pub.publish(dash_msg)

        # 6. Extract 2D hazard detections & Publish Structured Vision Detections
        raw_detections = extract_detections(
            pred_mask,
            min_area=self.min_contour_area,
            exclude_classes={0} # exclude background
        )

        det_array_msg = Detection2DArray()
        det_array_msg.header = msg.header
        det_array_msg.header.frame_id = frame_id

        for det in raw_detections:
            x, y, w, h = det['bbox']

            det_msg = Detection2D()
            det_msg.header = msg.header
            det_msg.header.frame_id = frame_id

            # Set BoundingBox2D (center x, y and size x, y)
            det_msg.bbox.center.position.x = float(x + w / 2.0)
            det_msg.bbox.center.position.y = float(y + h / 2.0)
            det_msg.bbox.size_x = float(w)
            det_msg.bbox.size_y = float(h)

            # Set Hypothesis (class_id label and confidence score)
            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id = det['class_name']
            hyp.hypothesis.score = float(det['score'])

            det_msg.results.append(hyp)
            det_array_msg.detections.append(det_msg)

        self.det_pub.publish(det_array_msg)

        self.frame_count += 1
        if self.frame_count % 30 == 0:
            elapsed = time.time() - self.start_time
            fps = self.frame_count / elapsed if elapsed > 0 else 0
            self.get_logger().info(f"Processed {self.frame_count} frames ({fps:.2f} FPS)")


def main(args=None):
    if not ROS2_AVAILABLE:
        print("Error: ROS 2 dependencies are not installed. Cannot launch node.", file=sys.stderr)
        sys.exit(1)

    rclpy.init(args=args)
    node = TerrainPerceptionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
