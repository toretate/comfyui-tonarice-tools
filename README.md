# tonarice (ComfyUI Custom Nodes)

このカスタムノードは、ComfyUI で `anime-face-detector` を利用してアニメ顔を検出し、顔領域・目・眉・口・顎・顔輪郭およびランドマークの抽出や切り抜き、可視化を行います。

## ノード概要

- `AnimeFaceDetectorNode`
  - `anime-face-detector` の `LandmarkDetector` を使用
  - `bbox` と `keypoints` を取得して顔のパーツ領域を出力
- `FacePartsVisualizerNode`
  - 検出結果を画像上に描画
  - 出力は ComfyUI 互換の `torch.Tensor` 形式
- `SaveFacePartsJsonNode`
  - 検出された顔・両目・口のBBox、および28箇所のランドマーク座標、元画像の解像度をパースしてJSON形式で保存します。
  - 外部アプリ（PixiJSなど）とのWebSocket連携のために、書き出したファイルのパス情報をUIイベントとして応答します。

## 前提条件

- **Python** 3.12 以上
- **PyTorch** 2.2.0 以上と、対応する **torchvision** 0.17.0 以上

## インストール

ComfyUI Portable のルートで次のコマンドを実行します。

```powershell
python_embeded\python.exe -m pip install -r ComfyUI\custom_nodes\comfyui-tonarice-tools\requirements.txt
```

旧フォークを導入済みの場合は、先に `python_embeded\python.exe -m pip uninstall anime-face-detector` を実行してから、上記の手順で本家版を入れてください。

本家版の v0.1.0 以降は PyTorch ベースで動作します。このノードは CPU 上で YOLOv3 による顔検出と HRNetV2 による28点のランドマーク推定を実行します。モデルの重みは初回実行時に Hugging Face Hub から取得します。 [hysts/anime-face-detector](https://github.com/hysts/anime-face-detector)


## 使い方

1. ComfyUI を再起動する
2. アニメ画像を読み込む
3. `AnimeFaceDetectorNode` を追加し、画像を接続する
4. `FacePartsVisualizerNode` を追加し、検出結果を接続して可視化画像を確認する
5. `SaveFacePartsJsonNode` を接続し、画像および検出結果を接続してJSON出力を実行する
6. `ComfyUI/output` ディレクトリに `face_parts_XXXXX.json` が生成されることを確認する

### API連携による外部アプリ（PixiJS等）への引き渡し
`workflows/face_detection_api.json` をAPIフォーマットとして読み込み、外部アプリからComfyUIへ画像を送信後、WebSocketの `executed` イベントを購読することで、書き出されたJSONの保存パスを動的に取得し、PixiJS等のフロントエンドで顔パーツのアニメーションやモーフィング制御点として利用可能です。


## 実装のポイント

- `AnimeFaceDetectorNode` は `create_detector(face_detector_name="yolov3", device="cpu")` で検出器を初期化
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

- anime-face-detector>=0.1.0
- opencv-python-headless
- numpy

> ComfyUI 側には `torch` が既に入っている前提です。
