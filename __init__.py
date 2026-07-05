from .anime_face_detector_node import AnimeFaceDetectorNode
from .face_parts_visualizer_node import FacePartsVisualizerNode

NODE_CLASS_MAPPINGS = {
    "AnimeFaceDetectorNode": AnimeFaceDetectorNode,
    "FacePartsVisualizerNode": FacePartsVisualizerNode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AnimeFaceDetectorNode": "Anime Face Detector",
    "FacePartsVisualizerNode": "Face Parts Visualizer",
}
