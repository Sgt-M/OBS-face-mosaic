# obs-face-mosaic v2 (OBS 33 対応・高性能版)

映像内の顔をリアルタイム検出してモザイク/ぼかしをかけるビデオフィルタ。
OBS 33 の新プラグイン配置構造に準拠。2K60で重かった v1 (OBSPLUGIN/) を
**4K60 安定動作**目標で作り直したもの。

## v1 との違い (性能の核心)

| | v1 (旧) | v2 (本プラグイン) |
|---|---|---|
| 処理経路 | 全面をCPUへreadbackし NV12→BGR→加工→I420 を毎フレーム (~5回/全面変換×2) | モザイクは**GPUシェーダ1パスのみ**。CPUが触れるのは検出用320x320サムネイルだけ |
| OpenCV依存 | 有 (全面変換) | **無** (縮小・変換はGPU/CPU簡易処理に置換) |
| 検出 | 全面BGR化→640x640 letterbox | GPUで320x320 letterbox→ステージreadback (フレームあたり160KB) |
| 同期 | graphics thread | ワーカスレッド検出 + IoUトラッキング(EMA平滑・グレース期) |
| CPUソース (キャプチャボード等) | 全面変換 | Y/UV平面の矩形ブロック平均のみ |

## 推論バックエンド (フィルタープロパティの「推論バックエンド」)

| 選択 | 実体 | yolo26x 実測 (RTX 5080) |
|---|---|---|
| CPU | ONNX Runtime std | ~340 ms |
| DirectML (GPU) | onnxruntime-directml 1.24 (runtimes\dml) | ~14 ms |
| CUDA (NVIDIA GPU) | onnxruntime-gpu 1.24 / CUDA 12 (runtimes\cuda) | ~7 ms |
| **TensorRT-RTX (NVIDIA GPU・エンジンキャッシュ)** | **NvTensorRTRTX EP + TensorRT for RTX 1.7 (runtimes\trtx)** | **~2 ms** |

TensorRT-RTX の要点:
- GeForce 向けの軽量 TensorRT。エンジンキャッシュが効き、2回目以降の起動は数秒
  (初回のみエンジンビルドで一時停止が入る)
- `runtimes\trtx` (~285MB) に TensorRT-RTX 本体と CUDA 13 ランタイム DLL が入る
  ため、**CUDA Toolkit のインストールは不要**。RTX 30 系以降 + 新しめドライバが必要
- 不要なら `runtimes\trtx` を削除してよい (選択時のみ読み込み、失敗時はCPUへフォールバック)
- 構成は std ONNX Runtime 1.32 (runtimes\cpu) に EP を後付け。ヘッダは 1.32 系
  (third_party/onnxruntime-1.32-headers) でビルドし、実行時に DLL ごとの
  GetApi フォールバックで 1.24 系 (dml/cuda) と同居させている

## FP16量子化モデル (yolo26x)

`検出モデル` の「yolo26x FP16量子化」は中間演算をFP16にした同梱版
(yolo26x-face-fp16.onnx、入出力はFP32のままなので前処理・出力解読は無変更)。
TRTX実測 fp32 8.15ms → **fp16 4.26ms (x1.91)**、lena.jpgで検出box・信頼度とも完全一致。
n/yunetは元々軽く FP16 化の利益が薄い (x1.08〜1.12) ため同梱は x のみ。
DML/CUDA では Cast オーバーヘッドで逆に遅くなることがあるため TRTX 推奨。
同一プラグインのフィルターを複数 TRTX で同時に使う場合、EP登録～device appendを
g_ort_mtx で直列化する必要がある (2026-11-27 修正。修正前は起動時に2インスタンスが
並列初期化されると片方が静かにCPUへフォールバックした)。

## ビルド

```
build.bat            # Release。成果物: build\dist\obs-face-mosaic\
```

前提:
- Visual Studio 2026 (Project 18) + CMake (`build.bat` 内の VsDevCmd パスを変更可)
- `third_party/obs-studio-libobs/` … OBS 33.0.2 の libobs ヘッダ + 手製 obsconfig.h
- `third_party/obs33/obs.lib` … OBS 33.0.2 obs.dll から生成したインポートライブラリ
- `third_party/onnxruntime-win-x64-1.27.0/` … ONNX Runtime CPU

## インストール (OBS 33 新ロケーション)

```
install.bat
→ C:\ProgramData\obs-studio\plugins\obs-face-mosaic\
     obs-face-mosaic.dll
     onnxruntime.dll
     data\ (effect, locale, models)
```

`bin\64bit\` 形式や Program Files への配置は OBS 34 で読み込まれなくなるため禁止。
ポータブル版を使う場合は `<OBS展開先>\plugins\obs-face-mosaic\` に同構造でコピー
(ProgramData 内プラグインはポータブル起動では無視される)。

## 使い方

1. 対象ソース(ウィンドウ/ゲーム/カメラキャプチャ等)の「フィルタ」→「顔モザイク」を追加
2. 設定はほぼ不要(同梱 YuNet が既定)。`検出モデル` に自分の yolov5/8-face 系 .onnx
   (`images`入力/`output0`出力, [1,5,N]) を指定することもできる
3. `Nフレームごとに検出` … 既定2。顔を全く見失うのが嫌なら1、さらに軽い120Hz環境なら4

## 制限 (v1既知事項)

- HDR (BT.2020) ソースではフィルタは素通しになる (OBS純正マスクフィルタと同じ方針)
- 最大8面まで (矩形が重なった順に先勝ち)
- 検出は遅延1〜2フレーム+トラッキング。高速な顔の動きでモザイクが少し遅れることがある

## 検証手順

- `detector_test <model.onnx> <jpg> [反復]` … 検出正しさと推論msの実測(OBS不要)
- OBS起動後 `logs/current.log` に `[face-mosaic] GPU path: …` 统计が5秒ごとに出る
  (render fps / 検出回数/秒 / 平均推論ms)
