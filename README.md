# TPU-MLIR YOLO26



## **此项目全程由AI搞定，跟本人没啥关系**

全程使用 `claude` + `本地qwen3.6:27b` 自动搞定，本人只负责后期功能测试（没办法本地模型太慢了，而且 `claude` 没硬件环境）。

代码基于官方 [v1.28.1]([Release v1.28.1 · sophgo/tpu-mlir](https://github.com/sophgo/tpu-mlir/releases/tag/v1.28.1)) 进行修改，不保证其他版本可用。



[![Original Project](https://img.shields.io/badge/Original-sophgo/tpu--mlir-blue.svg)](https://github.com/sophgo/tpu-mlir)
[![Chip](https://img.shields.io/badge/Chip-BM1684X-green.svg)](https://github.com/sophgo/tpu-mlir)
[![License](https://img.shields.io/badge/License-BSD%202--Clause-blue.svg)](./LICENSE)

> 基于 [sophgo/tpu-mlir](https://github.com/sophgo/tpu-mlir) 的 YOLO26 NMS-Free (End-to-End) 适配补丁。

让 TPU-MLIR 模型转换工具链支持 YOLO26 End-to-End (NMS-Free) 模式的 ONNX 模型，并正确编译为 BM1684X 可用的 bmodel。

---

## 背景

TPU-MLIR 原生支持 YOLOv3/v5/v7/v8 等检测模型，通过 `--add_postprocess` 在 MLIR 阶段插入 NMS 算子。但 YOLO26 的 End-to-End 模式采用 **NMS-Free** 设计：检测头内部用 TopK + Gather + Concat 算子链完成候选框筛选，导出 ONNX 时已包含完整后处理逻辑，**外部无需再插 NMS**。

直接把 YOLO26 End-to-End 的 ONNX 丢给 TPU-MLIR 会失败，原因有两层：

### 问题一：缺少 `yolov26_end2end` 后处理类型

TPU-MLIR 的 `--add_postprocess` 参数没有 `yolov26_end2end` 选项。如果选 `yolov26`，MLIR 层会额外插入 YoloDetectionOp（NMS），导致输出被双重后处理；如果不传或传空，MLIR 层缺少 `postprocess` 属性标记，后续 lowering 流程无法正确识别模型类型。

### 问题二：INT64 张量类型不兼容

YOLO26 的 End-to-End 后处理链中，TopK 输出的 `indices` 是 INT64 类型，随后经过 Div / Mod / Gather / Tile / Unsqueeze 等算子传递。TPU-MLIR 的 lowering 路径**不支持 INT64 算术运算**，编译时会报 `mod operator not supported` 或类似错误。

---

## 解决方案

### 整体思路

```
┌─────────────────────────────────────────────────────────────────────┐
│  YOLO26 End-to-End ONNX                                             │
│  nc=3, input=[1,3,1024,1024], output=[1,300,6]                      │
│  内部后处理: Transpose → Split → TopK → Div → Mod → Gather → Concat   │
└───────────────────────┬─────────────────────────────────────────────┘
                        │
                        ▼
              ╔═══════════════════════════╗
              ║  Patch 1: INT64 → INT32   ║
              ║  OnnxOpt.py               ║
              ║  插入 Cast 节点, 保持拓扑排序 ║
              ╚═══════════════════════════╝
                        │
                        ▼
              ╔═══════════════════════════════╗
              ║  Patch 2: 跳过 NMS 插入         ║
              ║  AddPostprocess.cpp           ║
              ║  设置 postprocess 属性, 直接返回 ║
              ╚═══════════════════════════════╝
                        │
                        ▼
┌─────────────────────────────────────────────────────────────────────┐
│  bmodel on BM1684X                                                  │
│  input: images [1,3,1024,1024] float32                              │
│  output: output0_Concat [1,300,6] float32                           │
│  每行: [x_min, y_min, x_max, y_max, confidence, class_id]            │
└─────────────────────────────────────────────────────────────────────┘
```

### Patch 1: ONNX INT64 → INT32 转换

**文件:** `python/transform/OnnxOpt.py`

新增 `onnx_opt_int64_to_int32()` 函数，在 ONNX 图优化阶段自动执行：

1. 扫描图中所有 INT64 类型的中间张量（排除模型输入输出）
2. 对每个 INT64 中间张量的 producer 节点，在其**紧后方**插入 Cast 节点 (INT64 → INT32)
3. 将所有消费者节点的输入重定向到 Cast 输出
4. 处理被 Div/Mod/Add/Sub/Mul 消费 的 INT64 initializer 常量
5. 更新 value_info 元数据

**关键设计:**
- Cast 节点插入在 producer 节点之后，**保持拓扑排序**，不会触发 ONNX checker 错误
- 模型输入/输出不参与转换，确保外部接口不变
- 替换 protobuf 节点列表时使用 `del model.graph.node[:]` + `extend`，兼容 ONNX 1.x 的 protobuf API

### Patch 2: ONNX → MLIR 调用链

**文件:** `python/transform/OnnxConverter.py`

在 `onnx_opt()` 调用之后立即调用 `onnx_opt_int64_to_int32()`，确保 ONNX 导入 MLIR 之前 INT64 张量已被消除。

### Patch 3: 跳过 NMS 插入

**文件:** `lib/Dialect/Top/Transforms/AddPostprocess.cpp`

在 `addPostprocess()` 处理逻辑中，针对 `yolov26_end2end` 类型直接返回：

```cpp
if (post_type == "yolov26_end2end") {
  module::updateModuleTypes();
  module::setPostprocess(post_type);
  return;
}
```

仅设置 `postprocess` 属性标记为 `yolov26_end2end`，不插入 YoloDetectionOp。后续 lowering 流程会识别此标记，正确处理 End-to-End 模型的输出。

### Patch 4: 命令行参数注册

**文件:** `python/tools/model_transform.py`

在 `--add_postprocess` 的 choices 中添加 `yolov26_end2end` 选项，使用 `model_transform.py` 时指定 `--add_postprocess yolov26_end2end` 即可触发上述逻辑。

---

## 修改文件一览

| # | 文件 | 改动 | 类型 |
|---|------|------|------|
| 1 | `python/transform/OnnxOpt.py` | 新增 `onnx_opt_int64_to_int32()` 函数; 移除未使用的 `torch` 顶层导入 | Python |
| 2 | `python/transform/OnnxConverter.py` | 导入并调用 `onnx_opt_int64_to_int32()` | Python |
| 3 | `lib/Dialect/Top/Transforms/AddPostprocess.cpp` | 添加 `yolov26_end2end` 提前返回逻辑 | C++ |
| 4 | `python/tools/model_transform.py` | `--add_postprocess` choices 添加 `yolov26_end2end` | Python |

---

## 使用方法

### 1. 部署修改到已编译的 TPU-MLIR

```bash
# 将修改后的文件覆盖到 tpu-mlir 安装目录
cp python/transform/OnnxOpt.py     $TPUC_ROOT/python/transform/
cp python/transform/OnnxConverter.py $TPUC_ROOT/python/transform/
cp python/tools/model_transform.py   $TPUC_ROOT/python/tools/

# C++ 文件需要重新编译
cp lib/Dialect/Top/Transforms/AddPostprocess.cpp $TPU_MLIR_SRC/lib/Dialect/Top/Transforms/
cd $TPU_MLIR_SRC && source envsetup.sh && ./build.sh RELEASE CPU
```

PS：这里编译的时候建议按官方README.md里的步骤，使用docker进行。

### 2. 转换 YOLO26 End-to-End 模型

```bash
source $TPUC_ROOT/envsetup.sh

model_transform.py \
  --model_name yolo26_end2end \
  --model_def best.onnx \
  --input_shapes [[1,3,1024,1024]] \
  --input_type float32 \
  --mean 0.0,0.0,0.0 \
  --scale 0.0039216,0.0039216,0.0039216 \
  --pixel_format rgb \
  --add_postprocess yolov26_end2end \
  --mlir yolo26_end2end.mlir
```

或直接使用 `.pt` 文件：

```bash
model_transform.py \
  --model_name yolo26_end2end \
  --model_def best.pt \
  --input_shapes [[1,3,1024,1024]] \
  --input_type float32 \
  --mean 0.0,0.0,0.0 \
  --scale 0.0039216,0.0039216,0.0039216 \
  --pixel_format rgb \
  --add_postprocess yolov26_end2end \
  --mlir yolo26_end2end.mlir
```

### 3. 编译为 bmodel

```bash
model_deploy.py \
  --mlir yolo26_end2end.mlir \
  --quantize F32 \
  --processor bm1684x \
  --model yolo26_end2end_1684x.bmodel
```

### 4. 验证 bmodel

```bash
model_tool --info yolo26_end2end_1684x.bmodel
```

预期输出：

```
input:  images, [1, 3, 1024, 1024], float32
output: output0_Concat, [1, 300, 6], float32
```

### 5. 推理

参考仓库根目录的 `infer_yolo26_bm1684x.py`，或直接使用 TPU-MLIR 自带的 `model_runner.py`：

```bash
model_runner.py \
  --input yolo26_end2end_in_f32.npz \
  --model yolo26_end2end_1684x.bmodel \
  --output yolo26_end2end_output.npz
```

---

## YOLO26 End-to-End 输出格式

bmodel 输出 `[1, 300, 6]`，每行 6 个值：

| 索引 | 含义 | 范围 |
|------|------|------|
| 0 | x_min | 归一化坐标 [0, 1] |
| 1 | y_min | 归一化坐标 [0, 1] |
| 2 | x_max | 归一化坐标 [0, 1] |
| 3 | y_max | 归一化坐标 [0, 1] |
| 4 | confidence | 检测置信度 [0, 1] |
| 5 | class_id | 类别索引 [0, nc-1] |

因为是 NMS-Free 模型，TopK 已在内部完成框筛选，**推理后无需再做 NMS**，直接按 confidence 阈值过滤即可。

---

## 技术细节

### 为什么是 TopK 产生 INT64？

ONNX 规范中 TopK 算子的 `indices` 输出类型为 INT64（Opset ≥ 10）。YOLO26 用 TopK 选取每个类别置信度最高的 100 个候选框，后续 Div/Mod 计算类别索引，Gather 收集对应坐标。整条索引链都是 INT64，TPU-MLIR 的 lowering 不支持 INT64 算术，因此需要 Cast 到 INT32。

### INT64 张量数量

对于 nc=3, input=1024×1024 的 YOLO26 End-to-End 模型，转换前图中共有 **20 个 INT64 中间张量**，插入 **11 个 Cast 节点** 后可全部消除。

---

## 环境要求

- Ubuntu 22.04 + Python 3.10
- TPU-MLIR 编译工具链 (Docker: `sophgo/tpuc_dev:latest`)
- BM1684X 目标平台
- `onnx >= 1.14`, `onnxruntime >= 1.15`, `onnxsim >= 0.4`

---

## 原始项目

本项目基于 [sophgo/tpu-mlir](https://github.com/sophgo/tpu-mlir) 进行修改，以下详细内容请参阅原项目文档：

- [TPU-MLIR 原始 README](./src-readme.md) — 构建、安装、Docker 环境配置
- [TPU-MLIR 中文 README](./README_cn.md) — 中文技术文档
- [技术参考手册](https://tpumlir.org/developer_manual_en/index.html)
- [快速开始指南](https://tpumlir.org/quick_start_en/index.html)
- [论文: TPU-MLIR (arXiv 2210.15016)](https://arxiv.org/abs/2210.15016)

---

## 许可证

与原始 TPU-MLIR 项目一致，采用 [BSD 2-Clause License](./LICENSE)。
