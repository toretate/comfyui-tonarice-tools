from .anime_face_detector_node import AnimeFaceDetectorNode
from .face_parts_visualizer_node import FacePartsVisualizerNode
from .save_face_parts_json_node import SaveFacePartsJsonNode

NODE_CLASS_MAPPINGS = {
    "AnimeFaceDetectorNode": AnimeFaceDetectorNode,
    "FacePartsVisualizerNode": FacePartsVisualizerNode,
    "SaveFacePartsJsonNode": SaveFacePartsJsonNode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AnimeFaceDetectorNode": "Anime Face Detector",
    "FacePartsVisualizerNode": "Face Parts Visualizer",
    "SaveFacePartsJsonNode": "Save Face Parts JSON",
}
