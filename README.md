# OBS-face-mosaic
画面に表示されている人の顔にモザイクを入れるプラグイン

OBS Studio (33系) 用のリアルタイム顔検出モザイク/ぼかしフィルタ。
映像内の顔を検出して自動でモザイクまたはぼかしをかけます。検出はGPUシェーダで
縮小したサムネイル(640x640 letterbox)をONNX Runtimeで推論し、モザイク加工自体は
GPUシェーダ1パスで行うため、全面をCPUへreadbackする方式に比べて大幅に軽いです(4K60を視野)。

## 同梱プラグイン

- `face-mosaic-yunet/` — YuNet顔検出ベースの軽量版 (CPU / DirectML)
- `face-mosaic-yolo26/` — YOLO26顔検出ベースの高精度版 (CPU / DirectML / TensorRT-RTX)

推論バックエンド実測値などの詳細は各ディレクトリの `README.md` を参照してください。

## 必要依存関係 (このリポジトリには**同梱しません**)

ビルドには以下を各自で `third_party/` 以下に配置してください。

| 配置先 | 内容 | ライセンス |
|---|---|---|
| `third_party/obs-studio-libobs/` | libobs ヘッダ (OBS 33.0.x) | GPL-2.0-or-later |
| `third_party/obs33/obs.lib` | `dumpbin /exports obs.dll` → `.def` → `lib.exe` で自作 | (OBS SDKに同梱) |
| `third_party/onnxruntime-1.32-headers/` | ONNX Runtime C++ヘッダ一式 (6ファイル) | MIT |
| `third_party/onnxruntime-win-x64-1.27.0/lib/` | `onnxruntime.lib` (インポートライブラリ) | MIT |

実行時ランタイム(DirectML / CUDA / TensorRT-RTX の各DLL、cuDNN等)および
検出モデルファイル (`data/models/*.onnx`) もライセンス確認中のため現状同梱していません。
各プラグインの `CMakeLists.txt` / `install.bat` が参照する配置先は
`runtimes/` もしくは `_shared-runtimes/` ディレクトリです。

## ビルド

Windows + Visual Studio 2022 / 2026 (MSVC x64) が必要です。

```
cd face-mosaic-yolo26
build.bat
:: 成果物: build\dist\obs-face-mosaic-yolo26\
```

`install.bat` は `C:\ProgramData\obs-studio\plugins\` へ展開します。
OBS 33ではポータブル版の場合 `<OBS>\obs-studio\plugins\` 配下でも読み込まれます。

## 既知の制限

- **TensorRT-RTX バックエンドは、OBS本体のパスに日本語(非ASCII)を含むと
  エンジン生成に失敗します**(NVIDIA EP側の不具合と推定)。日本語パスでも
  DirectML / CPU は正常動作します。
- TensorRT-RTX は RTX 30系以降 + 新しいNVIDIAドライバが必要です。

## 検出モデル

本リポジトリにはモデルを実同梱しません。リリースページ (`Releases`) の
`obs-face-mosaic-models-agpl-*.zip` (YOLO26 n/s/m/x face + x FP16、AGPL-3.0、出所明記) を
ご利用いただくか、各自で準備してください。

- YuNet 顔検出 (`face_detection_yunet_2023mar.onnx`): **Apache-2.0** (OpenCV Zoo)
- YOLO26 face 系: **AGPL-3.0** (Ultralytics フレームワーク由来、
  https://github.com/akanametov/yolo-face 参照)。利用・再配布は AGPL-3.0 の
  条件に従う範囲で可能です。

## ライセンス

**AGPL-3.0-or-later** (リポジトリルートの `LICENSE` 参照)。

OBS 本体 (libobs) は GPL-2.0-or-later であり、「以降のバージョン」の選択肢を
介して AGPL-3.0 と互換です (FSF ライセンス互換性マトリックス参照)。

- 検出モデル (.onnx) も AGPL-3.0 派生物として同ライセンスで配布します。
- NVIDIA 製ライブラリ (TensorRT-RTX / CUDA 等) は本ライセンスの対象外で、
  各自が NVIDIA の SLA / EULA に従って取得するものとします
  (https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/reference/sla.html)。
- ONNX Runtime / DirectML は MIT、YuNet モデルは Apache-2.0 です。
