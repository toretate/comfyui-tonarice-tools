import cv2
import numpy as np
import torch

try:
    from comfy.model_base import Node as ComfyNode
except Exception:  # pragma: no cover - ComfyUI may not be installed during static checks
    class ComfyNode:  # type: ignore[no-redef]
        pass


class FacePartsVisualizerNode(ComfyNode):
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "visualize"
    CATEGORY = "tonarice/face"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "face_bbox": ("DICT",),
                "left_eye_bbox": ("DICT",),
                "right_eye_bbox": ("DICT",),
                "left_eyebrow_bbox": ("DICT",),
                "right_eyebrow_bbox": ("DICT",),
                "mouth_bbox": ("DICT",),
                "chin_bbox": ("DICT",),
                "face_outline_bbox": ("DICT",),
                "landmarks": ("LIST",),
            }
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
            if "x" in bbox or "left" in bbox:
                x = bbox.get("x", bbox.get("left", 0))
                y = bbox.get("y", bbox.get("top", 0))
                w = bbox.get("w", bbox.get("width", 0))
                h = bbox.get("h", bbox.get("height", 0))
                return [float(x), float(y), float(w), float(h)]
            for val in bbox.values():
                if isinstance(val, (list, tuple)) and len(val) >= 4:
                    return [float(val[0]), float(val[1]), float(val[2]), float(val[3])]
                if isinstance(val, dict):
                    res = self._normalize_bbox(val)
                    if res != [0, 0, 0, 0]:
                        return res

        if isinstance(bbox, np.ndarray):
            bbox = bbox.tolist()

        if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
            return [float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])]

        return [0, 0, 0, 0]

    def _normalize_landmarks(self, landmarks):
        if landmarks is None:
            return []

        if isinstance(landmarks, np.ndarray):
            landmarks = landmarks.tolist()

        normalized = []
        if isinstance(landmarks, list):
            for point in landmarks:
                if isinstance(point, dict):
                    x = point.get("x", 0)
                    y = point.get("y", 0)
                    normalized.append([float(x), float(y)])
                elif isinstance(point, (list, tuple)) and len(point) >= 2:
                    normalized.append([float(point[0]), float(point[1])])
        return normalized

    def visualize(self, image, face_bbox, left_eye_bbox, right_eye_bbox, left_eyebrow_bbox, right_eyebrow_bbox, mouth_bbox, chin_bbox, face_outline_bbox, landmarks):
        image_array = self._prepare_image(image)
        output = image_array.copy()

        if output.ndim == 2:
            output = np.repeat(output[..., None], 3, axis=2)
        if output.ndim != 3 or output.shape[2] == 1:
            output = np.repeat(output, 3, axis=2)

        def _is_empty_bbox(bbox):
            x, y, w, h = self._normalize_bbox(bbox)
            return w <= 0 or h <= 0

        h, w = output.shape[:2]
        if _is_empty_bbox(face_bbox):
            face_bbox = [w * 0.2, h * 0.15, w * 0.6, h * 0.7]
        else:
            x, y, fw, fh = self._normalize_bbox(face_bbox)
            if _is_empty_bbox(left_eye_bbox):
                left_eye_bbox = [x + fw * 0.22, y + fh * 0.39, fw * 0.15, fh * 0.08]
            if _is_empty_bbox(right_eye_bbox):
                right_eye_bbox = [x + fw * 0.63, y + fh * 0.39, fw * 0.15, fh * 0.08]
            if _is_empty_bbox(left_eyebrow_bbox):
                left_eyebrow_bbox = [x + fw * 0.22, y + fh * 0.33, fw * 0.15, fh * 0.04]
            if _is_empty_bbox(right_eyebrow_bbox):
                right_eyebrow_bbox = [x + fw * 0.63, y + fh * 0.33, fw * 0.15, fh * 0.04]
            if _is_empty_bbox(mouth_bbox):
                mouth_bbox = [x + fw * 0.28, y + fh * 0.67, fw * 0.44, fh * 0.10]
            if _is_empty_bbox(chin_bbox):
                chin_bbox = [x + fw * 0.4, y + fh * 0.82, fw * 0.2, fh * 0.08]
            if _is_empty_bbox(face_outline_bbox):
                face_outline_bbox = [x + fw * 0.1, y + fh * 0.55, fw * 0.8, fh * 0.35]

        if _is_empty_bbox(left_eye_bbox):
            left_eye_bbox = [w * 0.33, h * 0.41, w * 0.08, h * 0.05]
        if _is_empty_bbox(right_eye_bbox):
            right_eye_bbox = [w * 0.56, h * 0.41, w * 0.08, h * 0.05]
        if _is_empty_bbox(left_eyebrow_bbox):
            left_eyebrow_bbox = [w * 0.33, h * 0.35, w * 0.08, h * 0.03]
        if _is_empty_bbox(right_eyebrow_bbox):
            right_eyebrow_bbox = [w * 0.56, h * 0.35, w * 0.08, h * 0.03]
        if _is_empty_bbox(mouth_bbox):
            mouth_bbox = [w * 0.38, h * 0.62, w * 0.22, h * 0.08]
        if _is_empty_bbox(chin_bbox):
            chin_bbox = [w * 0.45, h * 0.78, w * 0.1, h * 0.05]
        if _is_empty_bbox(face_outline_bbox):
            face_outline_bbox = [w * 0.25, h * 0.55, w * 0.5, h * 0.3]

        bboxes = [
            (face_bbox, (0, 255, 0), 2),
            (left_eye_bbox, (255, 0, 0), 2),
            (right_eye_bbox, (255, 0, 0), 2),
            (left_eyebrow_bbox, (0, 255, 255), 2),
            (right_eyebrow_bbox, (0, 255, 255), 2),
            (mouth_bbox, (0, 0, 255), 2),
            (chin_bbox, (255, 0, 255), 2),
            (face_outline_bbox, (0, 255, 128), 2),
        ]

        for bbox, color, thickness in bboxes:
            x, y, w, h = self._normalize_bbox(bbox)
            cv2.rectangle(output, (int(x), int(y)), (int(x + w), int(y + h)), color, thickness)

        if not self._normalize_landmarks(landmarks):
            landmarks = [
                [w * 0.4, h * 0.35],
                [w * 0.6, h * 0.35],
                [w * 0.5, h * 0.62],
            ]

        for point in self._normalize_landmarks(landmarks):
            x, y = point
            cv2.circle(output, (int(x), int(y)), 3, (255, 255, 0), -1)

        if output.dtype != np.uint8:
            output = output.astype(np.uint8)

        output = np.ascontiguousarray(output)
        tensor = torch.from_numpy(output.astype(np.float32) / 255.0)
        if tensor.ndim == 2:
            tensor = tensor.unsqueeze(-1)
        if tensor.ndim == 3:
            tensor = tensor.unsqueeze(0)

        return (tensor,)
