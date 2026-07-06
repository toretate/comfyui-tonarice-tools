このプロジェクトは、ComfyUI のカスタムノードです。

アニメ顔検出器 `anime-face-detector` を使って、顔 bbox と keypoints を取得し、顔パーツを可視化します。

# ノード： AnimeFaceDetectorNode

- 入力: ComfyUI Image (`IMAGE`)
- 出力:
  - `face_bbox` (`DICT`)
  - `left_eye_bbox` (`DICT`)
  - `right_eye_bbox` (`DICT`)
  - `left_eyebrow_bbox` (`DICT`)
  - `right_eyebrow_bbox` (`DICT`)
  - `mouth_bbox` (`DICT`)
  - `chin_bbox` (`DICT`)
  - `landmarks` (`LIST`)

## anime-face-detector 28キーポイント仕様
`anime-face-detector` の公式アセットに基づいた28点のアニメ顔ランドマーク定義は以下の通りです。

| インデックス番号 | 部位 | 点数 | 詳細 |
|:---:|:---|:---:|:---|
| **0 ~ 4** | **顔の下部輪郭 (FACE_BOTTOM_OUTLINE)** | 5点 | 顎ラインを構成する点群。 |
| **5 ~ 7** | **左眉 (LEFT_EYEBROW)** | 3点 | 左の眉毛。 |
| **8 ~ 10** | **右眉 (RIGHT_EYEBROW)** | 3点 | 右の眉毛。 |
| **11 ~ 16** | **左目 (LEFT_EYE)** | 6点 | 11~13: 上瞼 (LEFT_EYE_TOP) / 14~16: 下瞼 (LEFT_EYE_BOTTOM) |
| **17 ~ 22** | **右目 (RIGHT_EYE)** | 6点 | 17~19: 上瞼 (RIGHT_EYE_TOP) / 20~22: 下瞼 (RIGHT_EYE_BOTTOM) |
| **23** | **鼻 (NOSE)** | 1点 | 鼻先の中心点。 |
| **24 ~ 27** | **口の輪郭 (MOUTH_OUTLINE)** | 4点 | 口周りの輪郭（口角や唇）。 |

## 実装概要

- `anime_face_detector.create_detector(device="cpu")` で検出器を初期化
- `LandmarkDetector` を `detector(image)` 形式で呼び出す
- ライブラリの `bbox` と `keypoints` を受け取り、顔パーツ領域を出力
- インデックスの仕様に基づいて `left_eye` / `right_eye` / `left_eyebrow` / `right_eyebrow` / `mouth` / `chin` のバウンディングボックスを直接スライスして高精度に算出
- 検出失敗時も空 bbox/空 landmarks を返してノードが落ちないようにしている

# ノード： FacePartsVisualizerNode

- 入力:
  - `image` (`IMAGE`)
  - `face_bbox` (`DICT`)
  - `left_eye_bbox` (`DICT`)
  - `right_eye_bbox` (`DICT`)
  - `left_eyebrow_bbox` (`DICT`)
  - `right_eyebrow_bbox` (`DICT`)
  - `mouth_bbox` (`DICT`)
  - `chin_bbox` (`DICT`)
  - `landmarks` (`LIST`)
- 出力: `image` (`IMAGE`)

## 実装概要

- 出力画像を `[1, H, W, C]` の `torch.Tensor` に変換
- `float32` かつ `0.0〜1.0` のレンジで返す
- 各パーツのバウンディングボックスおよびランドマークの可視化矩形を描画
- 空 bbox の場合はデフォルトの推定領域を描画するフォールバックを追加

# ノード： FacePartsCropperNode

- 入力:
  - `image` (`IMAGE`)
  - `left_eye_bbox` (`DICT`)
  - `right_eye_bbox` (`DICT`)
  - `left_eyebrow_bbox` (`DICT`)
  - `right_eyebrow_bbox` (`DICT`)
  - `mouth_bbox` (`DICT`)
  - `chin_bbox` (`DICT`)
- 出力:
  - `eye_left` (`IMAGE`)
  - `eye_right` (`IMAGE`)
  - `eyebrow_left` (`IMAGE`)
  - `eyebrow_right` (`IMAGE`)
  - `mouth` (`IMAGE`)
  - `chin` (`IMAGE`)

## 実装概要

- 入力された各パーツのバウンディングボックス座標から安全に画像をクロップ
- 出力画像サイズが空の場合は 1x1 の黒画像をフォールバックとして出力

# ノード： SaveFacePartsJsonNode

- 入力:
  - `image` (`IMAGE`)
  - `face_bbox` (`DICT`)
  - `left_eye_bbox` (`DICT`)
  - `right_eye_bbox` (`DICT`)
  - `left_eyebrow_bbox` (`DICT`)
  - `right_eyebrow_bbox` (`DICT`)
  - `mouth_bbox` (`DICT`)
  - `chin_bbox` (`DICT`)
  - `landmarks` (`LIST`)
  - `filename_prefix` (`STRING`)
  - `output_dir` (`STRING`, オプション)
- 出力: なし (ファイルを保存する終端ノード)

## 実装概要

- `image` から解像度（幅・高さ）を自動取得。
- `face_bbox`, `left_eye_bbox`, `right_eye_bbox`, `left_eyebrow_bbox`, `right_eyebrow_bbox`, `mouth_bbox`, `chin_bbox` の座標値を `{"x": float, "y": float, "w": float, "h": float}` 形式に標準化。
- `landmarks`（28点）を `{"x": float, "y": float}` のリスト形式に標準化。
- 同名ファイルが存在する場合は自動でインクリメントした連番（例: `face_parts_00001.json`）で保存。
- 実行完了時にUIイベント情報として `{"ui": {"json_file": [file_path]}}` を返却（WebSocket経由での外部アプリ連携用）。

# フォルダ構成

- `__init__.py`
- `anime_face_detector_node.py`
- `face_parts_visualizer_node.py`
- `face_parts_cropper_node.py`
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


