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

# ノード： SaveFacePartsJsonNode

- 入力:
  - `image` (`IMAGE`)
  - `face_bbox` (`DICT`)
  - `left_eye_bbox` (`DICT`)
  - `right_eye_bbox` (`DICT`)
  - `mouth_bbox` (`DICT`)
  - `landmarks` (`LIST`)
  - `filename_prefix` (`STRING`)
  - `output_dir` (`STRING`, オプション)
- 出力: なし (ファイルを保存する終端ノード)

## 実装概要

- `image` から解像度（幅・高さ）を自動取得。
- `face_bbox`, `left_eye_bbox`, `right_eye_bbox`, `mouth_bbox` の座標値を `{"x": float, "y": float, "w": float, "h": float}` 形式に標準化。
- `landmarks`（28点）を `{"x": float, "y": float}` のリスト形式に標準化。
- 同名ファイルが存在する場合は自動でインクリメントした連番（例: `face_parts_00001.json`）で保存。
- 実行完了時にUIイベント情報として `{"ui": {"json_file": [file_path]}}` を返却（WebSocket経由での外部アプリ連携用）。

# フォルダ構成

- `__init__.py`
- `anime_face_detector_node.py`
- `face_parts_visualizer_node.py`
- `save_face_parts_json_node.py`
- `requirements.txt`
- `README.md`
- `spec.md`
- `workflows/`
  - `face_detection_api.json`

# requirements.txt

- anime-face-detector
- opencv-python
- numpy

> [!NOTE]
> `anime-face-detector` は、オリジナルの PyPI 版ではなく、`mmcv`/`mmdet` 等の Windows 環境におけるインストール難易度の高いライブラリ依存を排除し、ONNX Runtime で動作するよう軽量化されたフォーク版 [sawarae/anime-face-detector](https://github.com/sawarae/anime-face-detector) を使用します。

## 前提条件 (動作確認環境)

- **Python**: 3.10 〜 3.12 (ComfyUI 組み込み Python)
- **PyTorch (torch)**: 2.10.0 以上 (動作環境: `2.12.1+cu130`)
- **torchvision**: 動作環境: `0.27.1+cu130`
- **onnxruntime**: `1.23.2` 以上


