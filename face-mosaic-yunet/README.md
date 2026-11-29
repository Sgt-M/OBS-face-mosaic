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

| 選択 | 実体 | YuNet 実測 (RTX 5080) |
|---|---|---|
| CPU | ONNX Runtime | ~30 ms |
| DirectML (GPU) | onnxruntime-directml 1.24 (runtimes\dml) | ~6 ms |

CUDA / TensorRT-RTX は **yolo26 版プラグイン専用**(同ディレクトリの
obs-face-mosaic-yolo26)。重いモデル(yolov8x 等)向けのバックエンドを
1プラグインだけが所有する構成にしており、2プラグインが同一プロセスで
共有ランタイムにまたがってセッションを組むとメモリ破壊が起きるため、
この YuNet 版は CPU / DirectML のみ提供する
(設定に CUDA/TensorRT が残っていても自動で DirectML に縮約される)
  (third_party/onnxruntime-1.32-headers) でビルドし、実行時に DLL ごとの
  GetApi フォールバックで 1.24 系 (dml/cuda) と同居させている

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
