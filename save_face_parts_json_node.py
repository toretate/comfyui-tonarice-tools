import os
import json
import torch
import numpy as np

try:
    from comfy.model_base import Node as ComfyNode
except Exception:  # pragma: no cover
    class ComfyNode:  # type: ignore[no-redef]
        pass

# ComfyUIの出力先ディレクトリを取得するためのフォールバック
try:
    import folder_paths
    DEFAULT_OUTPUT_DIR = folder_paths.get_output_directory()
except Exception:
    DEFAULT_OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))


class SaveFacePartsJsonNode(ComfyNode):
    RETURN_TYPES = ()
    FUNCTION = "save_json"
    OUTPUT_NODE = True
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
                "filename_prefix": ("STRING", {"default": "face_parts"}),
            },
            "optional": {
                "output_dir": ("STRING", {"default": ""}),
            }
        }

    def _normalize_bbox(self, bbox):
        if bbox is None:
            return {"x": 0.0, "y": 0.0, "w": 0.0, "h": 0.0}

        if isinstance(bbox, dict):
            if "x" in bbox or "left" in bbox:
                x = bbox.get("x", bbox.get("left", 0))
                y = bbox.get("y", bbox.get("top", 0))
                w = bbox.get("w", bbox.get("width", 0))
                h = bbox.get("h", bbox.get("height", 0))
                return {"x": float(x), "y": float(y), "w": float(w), "h": float(h)}
            for val in bbox.values():
                if isinstance(val, (list, tuple)) and len(val) >= 4:
                    return {"x": float(val[0]), "y": float(val[1]), "w": float(val[2]), "h": float(val[3])}
                if isinstance(val, dict):
                    res = self._normalize_bbox(val)
                    if res["w"] > 0 or res["h"] > 0:
                        return res

        if isinstance(bbox, np.ndarray):
            bbox = bbox.tolist()

        if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
            return {"x": float(bbox[0]), "y": float(bbox[1]), "w": float(bbox[2]), "h": float(bbox[3])}

        return {"x": 0.0, "y": 0.0, "w": 0.0, "h": 0.0}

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
                    normalized.append({"x": float(x), "y": float(y)})
                elif isinstance(point, (list, tuple)) and len(point) >= 2:
                    normalized.append({"x": float(point[0]), "y": float(point[1])})
        return normalized

    def save_json(self, image, face_bbox, left_eye_bbox, right_eye_bbox, left_eyebrow_bbox, right_eyebrow_bbox, mouth_bbox, chin_bbox, face_outline_bbox, landmarks, filename_prefix="face_parts", output_dir=""):
        # 画像解像度の取得 [B, H, W, C]
        if hasattr(image, "shape"):
            h, w = image.shape[1], image.shape[2]
        else:
            # テンソルでない場合のフォールバック
            arr = np.asarray(image)
            if arr.ndim == 4:
                h, w = arr.shape[1], arr.shape[2]
            elif arr.ndim == 3:
                h, w = arr.shape[0], arr.shape[1]
            else:
                h, w = 0, 0

        # 各データをJSON向けにパース
        data = {
            "image_width": int(w),
            "image_height": int(h),
            "face_bbox": self._normalize_bbox(face_bbox),
            "left_eye_bbox": self._normalize_bbox(left_eye_bbox),
            "right_eye_bbox": self._normalize_bbox(right_eye_bbox),
            "left_eyebrow_bbox": self._normalize_bbox(left_eyebrow_bbox),
            "right_eyebrow_bbox": self._normalize_bbox(right_eyebrow_bbox),
            "mouth_bbox": self._normalize_bbox(mouth_bbox),
            "chin_bbox": self._normalize_bbox(chin_bbox),
            "face_outline_bbox": self._normalize_bbox(face_outline_bbox),
            "landmarks": self._normalize_landmarks(landmarks),
        }

        # 保存先ディレクトリの決定
        target_dir = output_dir.strip()
        if not target_dir:
            target_dir = DEFAULT_OUTPUT_DIR

        os.makedirs(target_dir, exist_ok=True)

        # ファイルの重複回避（ComfyUI標準のインクリメント保存に合わせる）
        filename = f"{filename_prefix}.json"
        counter = 1
        file_path = os.path.join(target_dir, filename)
        while os.path.exists(file_path):
            filename = f"{filename_prefix}_{counter:05d}.json"
            file_path = os.path.join(target_dir, filename)
            counter += 1

        # JSONファイルの書き出し
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=4)

        print(f"Saved face parts JSON to: {file_path}")

        # ComfyUIの保存ノードのお約束として、ui結果（または空辞書）を返す
        return {"ui": {"json_file": [file_path]}}
