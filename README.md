# ComfyUI Desktop Ai Mascot Tools

このカスタムノードは、ComfyUI で `anime-face-detector` を利用してアニメ顔を検出し、顔領域・目・口・ランドマークを可視化します。

## ノード概要

- `AnimeFaceDetectorNode`
  - `anime-face-detector` の `LandmarkDetector` を使用
  - `bbox` と `keypoints` を取得して顔のパーツ領域を出力
- `FacePartsVisualizerNode`
  - 検出結果を画像上に描画
  - 出力は ComfyUI 互換の `torch.Tensor` 形式

## インストール

ComfyUI Portable 環境で次のコマンドを実行します。

```powershell
python_embeded\python.exe -m pip install --upgrade pip setuptools wheel
python_embeded\python.exe -m pip install --no-build-isolation git+https://github.com/sawarae/anime-face-detector.git
python_embeded\python.exe -m pip install opencv-python numpy
```

## 使い方

1. ComfyUI を再起動する
2. アニメ画像を読み込む
3. `AnimeFaceDetectorNode` を追加し、画像を接続する
4. `FacePartsVisualizerNode` を追加し、検出結果を接続する
5. 出力画像で顔 bbox、左右目 bbox、口 bbox、ランドマークが描画されることを確認する

## 実装のポイント

- `AnimeFaceDetectorNode` は `create_detector(device="cpu")` で検出器を初期化
- `LandmarkDetector` を `detector(image)` 形式で呼び出す
- モデル出力の `bbox` と `keypoints` を受け取り、`left_eye`, `right_eye`, `mouth` を推定
- 検出失敗時も空 bbox/空 landmarks を返してノードが落ちないようにしている
- `FacePartsVisualizerNode` は出力画像を `[1, H, W, C]` の `torch.Tensor` に変換し、`float32` かつ `0.0〜1.0` の範囲にする

## フォルダ構成

- `__init__.py`
- `anime_face_detector_node.py`
- `face_parts_visualizer_node.py`
- `requirements.txt`
- `README.md`
- `spec.md`

## requirements.txt

- anime-face-detector
- opencv-python
- numpy

> ComfyUI 側には `torch` が既に入っている前提です。
