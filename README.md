# 批量自动裁剪实验样品图片

这是一个基于 Python + OpenCV 的本地批处理小工具，用于自动识别实验照片中的深灰色样品板，并批量输出裁剪结果。

当前项目提供两种使用方式：
- 命令行批处理
- 桌面应用 GUI

V2 版本新增了“精细抠边输出”能力，用来解决“继续缩裁剪框会吃边，不缩又会留白”的问题。

## 1. 环境依赖安装

建议使用 Python 3.10 到 3.13。

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

如果你的系统默认 `python` 版本不兼容，也可以直接使用虚拟环境里的解释器：

```bash
.venv\Scripts\python.exe crop.py
.venv\Scripts\python.exe app.py
```

## 2. 如何运行

### 命令行方式

默认读取 `config.json`：

```bash
python crop.py
```

常用示例：

```bash
python crop.py --debug
python crop.py --input input --output output
python crop.py --margin 0.02
python crop.py --output-mode mask_transparent
python crop.py --output-mode mask_white
python crop.py --output-mode crop
```

### 桌面应用方式

```bash
python app.py
```

也可以直接双击：
- `start_app.bat`
- `start_app.vbs`

GUI 中可以直接：
- 选择输入文件夹
- 选择输出文件夹
- 调整边距比例
- 选择输出模式
- 选择是否输出 debug 预览图
- 点击“开始批量处理”

## 3. 参数说明

### 基础配置

- `input_dir`：输入图片目录
- `output_dir`：输出图片目录
- `margin_ratio`：主检测框额外扩边比例
- `debug`：是否输出 debug 预览图
- `output_mode`：输出模式

### 输出模式

- `crop`
  - 普通矩形裁剪
  - 保留矩形外接框
  - 兼容性最好

- `mask_white`
  - 精细抠边后输出白底图
  - 比单纯裁剪更少留白
  - 适合继续做文档或汇报图

- `mask_transparent`
  - 精细抠边后输出透明背景 PNG
  - 最适合保留真实边缘
  - 推荐作为 V2 默认模式

### 检测参数

- `min_area`：候选区域最小面积，小于等于 `1` 时按整图面积比例解释
- `expected_aspect_ratio_range`：主体期望高宽比，语义是 `height / width`
- `center_weight`：主体位于画面中心的评分权重
- `score_weights`：面积、中心、长宽比、填充度的评分权重
- `min_score_for_auto`：自动检测最低得分，低于该值时启用兜底中心裁剪
- `fallback_center_crop_ratio`：自动检测失败时的中心固定比例裁剪
- `horizontal_suppression`：横向支撑杆抑制参数
- `secondary_refine`：初始矩形框的二次精修参数
- `mask_refine`：V2 抠边输出的精细前景分割参数
- `dark_threshold`：固定暗色阈值，作为 Otsu 的辅助分支

### 命令行参数

- `--config`：指定配置文件
- `--input`：覆盖输入目录
- `--output`：覆盖输出目录
- `--debug`：开启 debug 模式
- `--margin`：覆盖 `margin_ratio`
- `--output-mode`：覆盖输出模式，可选 `crop`、`mask_white`、`mask_transparent`

命令行参数优先级高于 `config.json`。

## 4. 适用图片类型

当前版本优先适合以下图片：

- 主体样品明显比背景更暗
- 主体是近似竖直放置的深灰或黑灰矩形板
- 主体通常位于画面中间或接近中间
- 背景整体偏浅色
- 画面中可能有左右其他样品、横向支撑杆、顶部夹持痕迹

支持输入格式：

- `.jpg`
- `.jpeg`
- `.png`

## 5. 输出说明

- 输出目录默认是 `output/`
- 默认文件名按编号输出，例如：
  - `crop_0001.png`
  - `crop_0002.png`
- 当 `output_mode=mask_transparent` 时，输出格式会自动使用 `.png`
- 开启 `debug` 后，会额外生成 `output/debug/` 下的预览图
- debug 图中：
  - 绿色框是最终外层裁剪区域
  - 紫色框是 V2 抠边后的紧框区域

程序批处理结束后会输出：

- 总图片数
- 成功数量
- 自动检测数量
- 兜底中心裁剪数量
- 失败数量
- 失败文件名和原因

## 6. 已知局限

- V2 的精细抠边仍然基于传统视觉方法，不是深度学习分割模型
- 如果背景中也存在大面积深色区域，仍然可能干扰主体识别
- 当前不做自动旋转矫正
- 当前不做透视校正
- 如果样品和背景灰度非常接近，抠边质量会下降
- 透明背景输出虽然更贴边，但边缘仍可能保留少量自然阴影

## 7. 后续可升级方向

- 加入自动旋转和倾斜矫正
- 加入统一尺寸画布输出
- 加入失败样本人工复核模式
- 加入批处理结果预览
- 加入模板化参数方案
- 后续可升级为更强的前景分割模型

## 8. 项目结构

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

## 9. 使用建议

- 如果你想最大限度避免吃边，优先用 `mask_transparent`
- 如果你需要普通文档图片，优先用 `mask_white`
- 如果你只是要最快速批量裁剪，使用 `crop`
- 第一轮建议先开 `--debug` 检查检测框和抠边框是否稳定
- 如果结果偏松或偏紧，优先调整 `margin_ratio`
- 如果抠边太保守或太激进，再调整 `mask_refine`
