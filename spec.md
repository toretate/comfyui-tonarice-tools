このプロジェクトは、ComfyUI のカスタムノードです。

アニメ顔検出器 `anime-face-detector` を使って、顔 bbox と keypoints を取得し、顔パーツを可視化します。

# ノード： AnimeFaceDetectorNode

- 入力: ComfyUI Image (`IMAGE`)
- 出力:
  - `face_bbox` (`DICT`)
  - `left_eye_bbox` (`DICT`)
  - `right_eye_bbox` (`DICT`)
  - `mouth_bbox` (`DICT`)
  - `landmarks` (`LIST`)

## 実装概要

- `anime_face_detector.create_detector(device="cpu")` で検出器を初期化
- `LandmarkDetector` を `detector(image)` 形式で呼び出す
- ライブラリの `bbox` と `keypoints` を受け取り、顔パーツ領域を出力
- `left_eye` / `right_eye` / `mouth` は返された keypoints から推定
- 検出失敗時も空 bbox/空 landmarks を返してノードが落ちないようにしている

# ノード： FacePartsVisualizerNode

- 入力:
  - `image` (`IMAGE`)
  - `face_bbox` (`DICT`)
  - `left_eye_bbox` (`DICT`)
  - `right_eye_bbox` (`DICT`)
  - `mouth_bbox` (`DICT`)
  - `landmarks` (`LIST`)
- 出力: `image` (`IMAGE`)

## 実装概要

- 出力画像を `[1, H, W, C]` の `torch.Tensor` に変換
- `float32` かつ `0.0〜1.0` のレンジで返す
- 空 bbox の場合は推定領域を描画するフォールバックを追加
- 空 landmarks の場合、最低限の目・口位置を描画する

# フォルダ構成

- `__init__.py`
- `anime_face_detector_node.py`
- `face_parts_visualizer_node.py`
- `requirements.txt`
- `README.md`
- `spec.md`

# requirements.txt

- anime-face-detector
- opencv-python
- numpy

> ComfyUI 側には `torch` が既に入っている前提です。
