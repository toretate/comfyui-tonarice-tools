from .anime_face_detector_node import AnimeFaceDetectorNode
from .face_parts_visualizer_node import FacePartsVisualizerNode
from .face_parts_cropper_node import FacePartsCropperNode
from .save_face_parts_json_node import SaveFacePartsJsonNode

NODE_CLASS_MAPPINGS = {
    "AnimeFaceDetectorNode": AnimeFaceDetectorNode,
    "FacePartsVisualizerNode": FacePartsVisualizerNode,
    "FacePartsCropperNode": FacePartsCropperNode,
    "SaveFacePartsJsonNode": SaveFacePartsJsonNode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AnimeFaceDetectorNode": "tonarice: Anime Face Detector",
    "FacePartsVisualizerNode": "tonarice: Face Parts Visualizer",
    "FacePartsCropperNode": "tonarice: Face Parts Cropper",
    "SaveFacePartsJsonNode": "tonarice: Save Face Parts JSON",
}
