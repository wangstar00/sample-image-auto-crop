# 批量自动裁剪实验样品图片

这是一个基于 Python + OpenCV 的本地批处理工具，用于自动识别实验照片中的深灰色样品板，并批量输出裁剪结果。

当前版本重点支持：
- 直接紧裁剪，尽量让裁剪结果中不含白色背景
- 输出文件与输入文件一一对应
- 自动生成 `mapping.csv`
- 可选按时间顺序重命名输入图片
- 命令行和桌面 GUI 两种使用方式

## 1. 环境依赖安装

建议使用 Python 3.10 到 3.13。

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

如果系统默认 `python` 版本不兼容，也可以直接使用虚拟环境解释器：

```bash
.venv\Scripts\python.exe crop.py
.venv\Scripts\python.exe app.py
```

## 2. 如何运行

### 命令行批处理

默认读取 `config.json`：

```bash
python crop.py
```

常用示例：

```bash
python crop.py --debug
python crop.py --input input --output output
python crop.py --output-mode tight_crop
python crop.py --output-mode crop
python crop.py --output-mode mask_white
python crop.py --output-mode mask_transparent
```

### 只重命名输入图片

按时间顺序重命名输入目录中的图片：

```bash
python crop.py --rename-input-only
```

如果希望先重命名再批处理：

```bash
python crop.py --rename-input
```

### GUI 方式

```bash
python app.py
```

也可以直接双击：
- `start_app.bat`
- `start_app.vbs`

GUI 中已经提供：
- 选择输入文件夹
- 选择输出文件夹
- 选择输出模式
- 输出 debug 预览图
- 按时间顺序重命名输入图片
- 开始批量处理

## 3. 一一对应方案

当前版本默认采用这套方案：

### 输出文件名保留原文件名

例如：

- 原图：`77b7ce3736d18c6ebcdb76f762ebf115.jpg`
- 输出：`77b7ce3736d18c6ebcdb76f762ebf115_crop.jpg`

如果输出模式是透明背景：

- 输出：`77b7ce3736d18c6ebcdb76f762ebf115_crop.png`

### 自动生成 `mapping.csv`

输出目录会自动生成 `mapping.csv`，记录：

- 原文件名
- 原文件路径
- 输出文件名
- 输出文件路径
- 处理状态
- 处理方式
- 裁剪框坐标

### 输入图片可选按时间顺序重命名

如果需要整理输入图片顺序，可以按时间排序后重命名，默认格式：

- `0001_原文件名.jpg`
- `0002_原文件名.jpg`

默认按 `修改时间` 排序，可在配置中改为 `创建时间`。

## 4. 输出模式说明

- `tight_crop`
  - 默认模式
  - 直接紧裁剪
  - 目标是让结果中尽量不含白色背景

- `crop`
  - 普通矩形裁剪
  - 保留较完整的主体框

- `mask_white`
  - 精细抠边后输出白底图

- `mask_transparent`
  - 精细抠边后输出透明背景 PNG

如果你不需要抠图，只想得到矩形裁剪结果，优先使用 `tight_crop`。

## 5. 主要配置项

### 基础项

- `input_dir`
- `output_dir`
- `margin_ratio`
- `debug`
- `output_mode`

### 输出命名

- `output_naming.mode`
  - `original`：保留原文件名并追加 `_crop`
  - `numbered`：输出为编号文件名

### 映射表

- `mapping_csv.enabled`
- `mapping_csv.filename`

### 输入重命名

- `input_rename.enabled`
- `input_rename.rename_only`
- `input_rename.sort_key`
  - `modified_time`
  - `created_time`
- `input_rename.padding`
- `input_rename.keep_original_name`
- `input_rename.strip_existing_sequence_prefix`
- `input_rename.mapping_filename`

### 检测与裁剪参数

- `min_area`
- `expected_aspect_ratio_range`
- `center_weight`
- `score_weights`
- `min_score_for_auto`
- `horizontal_suppression`
- `secondary_refine`
- `tight_crop_refine`

## 6. 适用图片类型

当前版本优先适合以下场景：

- 主体样品明显深于背景
- 样品板接近竖直放置
- 主体通常位于画面中间
- 背景整体较浅
- 画面中可能存在横向支撑杆、旁边样品、顶部夹持痕迹

支持输入格式：

- `.jpg`
- `.jpeg`
- `.png`

## 7. 已知局限

- 对于极端复杂背景，仍可能需要继续调参
- 如果白色背景与样品边缘过于接近，紧裁剪仍可能保留少量边缘背景
- 当前不做自动旋转和透视校正
- 如果同一目录中存在大量非图片文件，这些文件只会被跳过，不参与处理

## 8. 后续可升级方向

- 自动旋转矫正
- 统一尺寸输出
- 批量结果预览
- 更强的边缘规整策略
- 失败样本人工复核模式

## 9. 项目结构

```text
sample-auto-crop/
├── app.py
├── crop.py
├── config.json
├── requirements.txt
├── README.md
├── input/
├── output/
└── examples/
```
