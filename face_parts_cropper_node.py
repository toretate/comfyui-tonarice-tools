import numpy as np
import torch

try:
    from comfy.model_base import Node as ComfyNode
except Exception:  # pragma: no cover - ComfyUI が静的チェック時に未インストールの場合
    class ComfyNode:  # type: ignore[no-redef]
        pass


class FacePartsCropperNode(ComfyNode):
    """bbox 値を使って画像から目・口などのパーツを切り抜くノード。"""

    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "IMAGE", "IMAGE", "IMAGE", "IMAGE")
    RETURN_NAMES = ("eye_left", "eye_right", "eyebrow_left", "eyebrow_right", "mouth", "chin", "face_outline")
    FUNCTION = "crop_parts"
    CATEGORY = "tonarice/face"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "left_eye_bbox": ("DICT",),
                "right_eye_bbox": ("DICT",),
                "left_eyebrow_bbox": ("DICT",),
                "right_eyebrow_bbox": ("DICT",),
                "mouth_bbox": ("DICT",),
                "chin_bbox": ("DICT",),
                "face_outline_bbox": ("DICT",),
            }
        }

    # ------------------------------------------------------------------
    # 内部ユーティリティ
    # ------------------------------------------------------------------

    def _prepare_image(self, image) -> np.ndarray:
        """ComfyUI の IMAGE テンソルを HWC uint8 の numpy 配列へ変換する。"""
        if hasattr(image, "detach"):
            image = image.detach().cpu().numpy()

        arr = np.asarray(image)

        # バッチ次元を除去 (BHWC -> HWC)
        if arr.ndim == 4:
            arr = arr[0]

        # アルファチャンネルを除去
        if arr.ndim == 3 and arr.shape[-1] == 4:
            arr = arr[..., :3]

        # float [0, 1] -> uint8 [0, 255] へ変換
        if arr.dtype != np.uint8:
            if arr.max() <= 1.0:
                arr = (np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
            else:
                arr = arr.astype(np.uint8)

        return arr

    def _normalize_bbox(self, bbox) -> list:
        """さまざまな形式の bbox を [x, y, w, h] のリストへ正規化する。"""
        if bbox is None:
            return [0, 0, 0, 0]

        if isinstance(bbox, dict):
            # {"x":..., "y":..., "w":..., "h":...} 形式
            if "x" in bbox or "left" in bbox:
                x = bbox.get("x", bbox.get("left", 0))
                y = bbox.get("y", bbox.get("top", 0))
                w = bbox.get("w", bbox.get("width", 0))
                h = bbox.get("h", bbox.get("height", 0))
                return [float(x), float(y), float(w), float(h)]

            # dict の値にリストが埋め込まれているケース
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

    def _crop(self, image_arr: np.ndarray, bbox) -> np.ndarray:
        """bbox に従って画像を切り抜く。領域が空または範囲外の場合は 1x1 の黒画像を返す。"""
        x, y, w, h = self._normalize_bbox(bbox)
        x, y, w, h = int(x), int(y), int(w), int(h)

        img_h, img_w = image_arr.shape[:2]

        # 切り抜き範囲をクランプして安全に取得する
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(img_w, x + w)
        y2 = min(img_h, y + h)

        if x2 <= x1 or y2 <= y1:
            # 有効な領域がない場合は 1x1 の黒画像を返す
            channels = image_arr.shape[2] if image_arr.ndim == 3 else 1
            return np.zeros((1, 1, channels), dtype=np.uint8)

        return image_arr[y1:y2, x1:x2]

    def _to_comfy_tensor(self, arr: np.ndarray):
        """HWC uint8 の numpy 配列を ComfyUI の IMAGE テンソル (BHWC float32) へ変換する。"""
        # グレースケールを RGB に拡張
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        elif arr.ndim == 3 and arr.shape[-1] == 1:
            arr = np.repeat(arr, 3, axis=-1)

        arr = np.ascontiguousarray(arr)
        tensor = torch.from_numpy(arr.astype(np.float32) / 255.0)

        # HWC -> BHWC
        if tensor.ndim == 3:
            tensor = tensor.unsqueeze(0)

        return tensor

    # ------------------------------------------------------------------
    # メイン処理
    # ------------------------------------------------------------------

    def crop_parts(self, image, left_eye_bbox, right_eye_bbox, left_eyebrow_bbox, right_eyebrow_bbox, mouth_bbox, chin_bbox, face_outline_bbox):
        """画像から左目・右目・左眉・右眉・口・顎・顔輪郭を切り抜いて ComfyUI IMAGE テンソルとして返す。

        Args:
            image: ComfyUI の IMAGE テンソル (BHWC float32)。
            left_eye_bbox: 左目の bbox (DICT)。
            right_eye_bbox: 右目の bbox (DICT)。
            left_eyebrow_bbox: 左眉の bbox (DICT)。
            right_eyebrow_bbox: 右眉の bbox (DICT)。
            mouth_bbox: 口の bbox (DICT)。
            chin_bbox: 顎の bbox (DICT)。
            face_outline_bbox: 顔輪郭の bbox (DICT)。

        Returns:
            tuple: (eye_left, eye_right, eyebrow_left, eyebrow_right, mouth, chin, face_outline) それぞれ ComfyUI IMAGE テンソル。
        """
        image_arr = self._prepare_image(image)

        # 各パーツを切り抜く
        left_eye_arr = self._crop(image_arr, left_eye_bbox)
        right_eye_arr = self._crop(image_arr, right_eye_bbox)
        left_eyebrow_arr = self._crop(image_arr, left_eyebrow_bbox)
        right_eyebrow_arr = self._crop(image_arr, right_eyebrow_bbox)
        mouth_arr = self._crop(image_arr, mouth_bbox)
        chin_arr = self._crop(image_arr, chin_bbox)
        face_outline_arr = self._crop(image_arr, face_outline_bbox)

        # ComfyUI 用テンソルへ変換
        left_eye_tensor = self._to_comfy_tensor(left_eye_arr)
        right_eye_tensor = self._to_comfy_tensor(right_eye_arr)
        left_eyebrow_tensor = self._to_comfy_tensor(left_eyebrow_arr)
        right_eyebrow_tensor = self._to_comfy_tensor(right_eyebrow_arr)
        mouth_tensor = self._to_comfy_tensor(mouth_arr)
        chin_tensor = self._to_comfy_tensor(chin_arr)
        face_outline_tensor = self._to_comfy_tensor(face_outline_arr)

        return (left_eye_tensor, right_eye_tensor, left_eyebrow_tensor, right_eyebrow_tensor, mouth_tensor, chin_tensor, face_outline_tensor)
