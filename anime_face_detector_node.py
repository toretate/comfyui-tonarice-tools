import os

import cv2
import numpy as np

try:
    from comfy.model_base import Node as ComfyNode
except Exception:  # pragma: no cover - ComfyUI may not be installed during static checks
    class ComfyNode:  # type: ignore[no-redef]
        pass

try:
    from anime_face_detector import create_detector
except Exception as exc:  # pragma: no cover - dependency may be missing at import time
    create_detector = None
    _IMPORT_ERROR = exc
else:
    _IMPORT_ERROR = None


class AnimeFaceDetectorNode(ComfyNode):
    RETURN_TYPES = ("DICT", "DICT", "DICT", "DICT", "LIST")
    RETURN_NAMES = ("face_bbox", "left_eye_bbox", "right_eye_bbox", "mouth_bbox", "landmarks")
    FUNCTION = "detect_faces"
    CATEGORY = "desktop-ai-mascot-tools/face"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
            }
        }

    def __init__(self):
        self._detector = None
        self._detector_mode = "opencv"
        self._face_cascade = None
        self._eye_cascade = None
        self._mouth_cascade = None

    def _ensure_detector(self):
        if self._detector is None:
            if create_detector is not None:
                try:
                    self._detector = create_detector(device="cpu")
                    self._detector_mode = "anime"
                    return self._detector
                except Exception:
                    self._detector = None

            self._detector_mode = "opencv"
            self._load_opencv_cascades()
        return self._detector

    def _load_opencv_cascades(self):
        if self._face_cascade is None:
            face_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
            eye_path = os.path.join(cv2.data.haarcascades, "haarcascade_eye.xml")
            mouth_path = os.path.join(cv2.data.haarcascades, "haarcascade_mcs_mouth.xml")

            self._face_cascade = cv2.CascadeClassifier(face_path)
            self._eye_cascade = cv2.CascadeClassifier(eye_path) if os.path.exists(eye_path) else None
            self._mouth_cascade = cv2.CascadeClassifier(mouth_path) if os.path.exists(mouth_path) else None

    def _detect_with_opencv(self, image):
        self._load_opencv_cascades()
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = self._face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
        if len(faces) == 0:
            return None

        x, y, w, h = faces[0]
        face_roi = gray[y:y + h, x:x + w]

        left_eye = [0, 0, 0, 0]
        right_eye = [0, 0, 0, 0]
        mouth = [0, 0, 0, 0]

        if self._eye_cascade is not None and not self._eye_cascade.empty():
            eyes = self._eye_cascade.detectMultiScale(face_roi, scaleFactor=1.1, minNeighbors=3, minSize=(10, 10))
            if len(eyes) > 0:
                ordered_eyes = sorted(eyes, key=lambda box: box[0])
                first_eye = ordered_eyes[0]
                left_eye = [x + first_eye[0], y + first_eye[1], first_eye[2], first_eye[3]]
                if len(ordered_eyes) > 1:
                    second_eye = ordered_eyes[1]
                    right_eye = [x + second_eye[0], y + second_eye[1], second_eye[2], second_eye[3]]

        if self._mouth_cascade is not None and not self._mouth_cascade.empty():
            mouths = self._mouth_cascade.detectMultiScale(face_roi, scaleFactor=1.1, minNeighbors=3, minSize=(20, 10))
            if len(mouths) > 0:
                mouth_box = sorted(mouths, key=lambda box: box[1])[0]
                mouth = [x + mouth_box[0], y + mouth_box[1], mouth_box[2], mouth_box[3]]

        landmarks = [[x + w / 2.0, y + h / 2.0]]
        if left_eye != [0, 0, 0, 0]:
            landmarks.append([left_eye[0] + left_eye[2] / 2.0, left_eye[1] + left_eye[3] / 2.0])
        if right_eye != [0, 0, 0, 0]:
            landmarks.append([right_eye[0] + right_eye[2] / 2.0, right_eye[1] + right_eye[3] / 2.0])
        if mouth != [0, 0, 0, 0]:
            landmarks.append([mouth[0] + mouth[2] / 2.0, mouth[1] + mouth[3] / 2.0])

        return {
            "bbox": [x, y, w, h],
            "left_eye": left_eye,
            "right_eye": right_eye,
            "mouth": mouth,
            "landmarks": landmarks,
        }

    def _prepare_image(self, image):
        if hasattr(image, "detach"):
            image = image.detach().cpu().numpy()

        arr = np.asarray(image)
        if arr.ndim == 4:
            if arr.shape[0] == 1:
                arr = arr[0]
            else:
                arr = arr[0]
        if arr.ndim == 3 and arr.shape[-1] == 4:
            arr = arr[..., :3]

        if arr.dtype != np.uint8:
            if arr.max() <= 1.0:
                arr = (np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
            else:
                arr = arr.astype(np.uint8)

        return arr

    def _normalize_bbox(self, bbox):
        if bbox is None:
            return [0, 0, 0, 0]

        if isinstance(bbox, dict):
            x = bbox.get("x", bbox.get("left", 0))
            y = bbox.get("y", bbox.get("top", 0))
            w = bbox.get("w", bbox.get("width", 0))
            h = bbox.get("h", bbox.get("height", 0))
            return [float(x), float(y), float(w), float(h)]

        if isinstance(bbox, np.ndarray):
            bbox = bbox.tolist()

        if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
            return [float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])]

        return [0, 0, 0, 0]

    def _normalize_landmarks(self, landmarks):
        if landmarks is None:
            return []

        if isinstance(landmarks, np.ndarray):
            if landmarks.ndim == 1:
                landmarks = [landmarks.tolist()]
            else:
                landmarks = landmarks.tolist()

        normalized = []
        if isinstance(landmarks, list):
            for point in landmarks:
                if isinstance(point, np.ndarray):
                    point = point.tolist()
                if isinstance(point, dict):
                    x = point.get("x", 0)
                    y = point.get("y", 0)
                    normalized.append([float(x), float(y)])
                elif isinstance(point, (list, tuple)) and len(point) >= 2:
                    normalized.append([float(point[0]), float(point[1])])
        return normalized

    def _extract_part_bbox(self, face, attr_name):
        if face is None:
            return [0, 0, 0, 0]

        if isinstance(face, dict):
            part = face.get(attr_name)
        else:
            part = getattr(face, attr_name, None)

        if part is None:
            return [0, 0, 0, 0]

        if isinstance(part, dict):
            return self._normalize_bbox(part)

        if hasattr(part, "bbox"):
            return self._normalize_bbox(getattr(part, "bbox"))

        return self._normalize_bbox(part)

    def _derive_part_bbox(self, bbox, landmarks, axis):
        if bbox is None:
            return [0, 0, 0, 0]

        x, y, w, h = self._normalize_bbox(bbox)
        points = self._normalize_landmarks(landmarks)
        if not points:
            return [0, 0, 0, 0]

        cx = x + w / 2.0
        cy = y + h / 2.0
        if axis == "left_eye":
            candidates = [p for p in points if p[0] < cx and p[1] < cy]
        elif axis == "right_eye":
            candidates = [p for p in points if p[0] > cx and p[1] < cy]
        else:
            candidates = [p for p in points if p[1] > cy and abs(p[0] - cx) < w * 0.35]

        if not candidates:
            return [0, 0, 0, 0]

        xs = [p[0] for p in candidates]
        ys = [p[1] for p in candidates]
        pad = max(6.0, min(w, h) * 0.06)
        return [min(xs) - pad, min(ys) - pad, (max(xs) - min(xs)) + pad * 2.0, (max(ys) - min(ys)) + pad * 2.0]

    def _detect_with_anime_detector(self, image):
        if image.ndim == 3 and image.shape[-1] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        try:
            results = self._detector(image)
        except TypeError:
            results = self._detector(image, boxes=None)

        if not results:
            return {
                "bbox": [0, 0, 0, 0],
                "left_eye": [0, 0, 0, 0],
                "right_eye": [0, 0, 0, 0],
                "mouth": [0, 0, 0, 0],
                "landmarks": [],
            }

        face = results[0]
        if isinstance(face, dict):
            bbox = face.get("bbox")
            landmarks = face.get("keypoints")
        else:
            bbox = getattr(face, "bbox", None)
            landmarks = getattr(face, "keypoints", None)

        bbox_norm = self._normalize_bbox(bbox)
        if len(bbox_norm) >= 4:
            x1, y1, x2, y2 = bbox_norm[:4]
            bbox_norm = [x1, y1, x2 - x1, y2 - y1]
        normalized_landmarks = self._normalize_landmarks(landmarks)

        return {
            "bbox": bbox_norm,
            "left_eye": self._derive_part_bbox(bbox_norm, normalized_landmarks, "left_eye"),
            "right_eye": self._derive_part_bbox(bbox_norm, normalized_landmarks, "right_eye"),
            "mouth": self._derive_part_bbox(bbox_norm, normalized_landmarks, "mouth"),
            "landmarks": normalized_landmarks,
        }

    def detect_faces(self, image):
        self._ensure_detector()
        prepared_image = self._prepare_image(image)

        if prepared_image.ndim == 2:
            prepared_image = np.repeat(prepared_image[..., None], 3, axis=2)
        if prepared_image.ndim != 3:
            prepared_image = np.asarray(prepared_image, dtype=np.uint8)

        if self._detector_mode == "opencv":
            face_data = self._detect_with_opencv(prepared_image)
            if face_data is None:
                empty_bbox = [0, 0, 0, 0]
                return (
                    {"face_bbox": empty_bbox},
                    {"left_eye_bbox": empty_bbox},
                    {"right_eye_bbox": empty_bbox},
                    {"mouth_bbox": empty_bbox},
                    [],
                )

            return (
                {"face_bbox": face_data["bbox"]},
                {"left_eye_bbox": face_data["left_eye"]},
                {"right_eye_bbox": face_data["right_eye"]},
                {"mouth_bbox": face_data["mouth"]},
                face_data["landmarks"],
            )

        face_data = self._detect_with_anime_detector(prepared_image)
        if face_data is None:
            empty_bbox = [0, 0, 0, 0]
            return (
                {"face_bbox": empty_bbox},
                {"left_eye_bbox": empty_bbox},
                {"right_eye_bbox": empty_bbox},
                {"mouth_bbox": empty_bbox},
                [],
            )

        return (
            {"face_bbox": face_data["bbox"]},
            {"left_eye_bbox": face_data["left_eye"]},
            {"right_eye_bbox": face_data["right_eye"]},
            {"mouth_bbox": face_data["mouth"]},
            face_data["landmarks"],
        )
