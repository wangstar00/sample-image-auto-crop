# 批量自动裁剪实验样品图片

一个基于 Python + OpenCV 的本地工具，支持两种使用方式：

- 命令行批处理
- 桌面应用 GUI 批处理

它用于自动识别实验照片中的深灰色近矩形样品板，并输出裁剪后的单样品图片。

## 1. 环境依赖安装方法

建议使用 Python 3.10 到 3.13。

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## 2. 如何运行

### 桌面应用方式

```bash
python app.py
```

也可以直接双击项目根目录下的 `start_app.bat` 启动。
如果希望无黑框启动，也可以双击 `start_app.vbs`。

打开后可以：

- 选择输入文件夹
- 选择输出文件夹
- 调整边距比例
- 选择是否输出 debug 预览图
- 点击按钮直接批量处理

当前版本不支持拖拽导入。

### 命令行方式

默认读取 `config.json` 中的配置：

```bash
python crop.py
```

也可以覆盖部分配置：

```bash
python crop.py --input input --output output --debug
python crop.py --margin 0.03
```

## 3. 参数说明

### `config.json`

- `input_dir`：输入图片目录
- `output_dir`：输出图片目录
- `margin_ratio`：检测框四周额外扩边比例，默认 `0.03`
- `debug`：是否输出带检测框的预览图
- `output_naming`：输出命名规则，默认按编号输出，例如 `crop_0001.jpg`
- `min_area`：最小候选面积；小于等于 `1` 时按整图面积比例解释，大于 `1` 时按像素面积解释
- `expected_aspect_ratio_range`：期望的主体高宽比范围，语义为 `height / width`
- `center_weight`：中心位置评分权重
- `score_weights`：候选综合评分权重
- `min_score_for_auto`：自动检测最低得分阈值，低于该值时启用兜底中心裁剪
- `fallback_center_crop_ratio`：兜底中心裁剪区域比例
- `horizontal_suppression`：横向细长结构抑制参数
- `secondary_refine`：二次精修裁剪参数
- `dark_threshold`：固定暗色阈值，用于辅助 Otsu 阈值

### 命令行参数

- `--config`：指定配置文件路径
- `--input`：覆盖输入目录
- `--output`：覆盖输出目录
- `--debug`：开启 debug 模式
- `--margin`：覆盖 `margin_ratio`

命令行参数优先级高于 `config.json`。

## 4. 适用图片类型

当前版本优先适配以下图片：

- 主体样品颜色明显深于背景
- 主体为近似竖直放置的深灰色或黑灰色矩形板
- 主体通常位于画面中间或接近中间
- 背景整体偏浅色
- 图片中可能存在左右其他样品、横向支撑杆、顶部夹持痕迹

支持输入格式：

- `.jpg`
- `.jpeg`
- `.png`

## 5. 输出结果与 debug 说明

- 输出文件保存到 `output/`
- 默认输出文件按编号命名，例如 `crop_0001.jpg`、`crop_0002.jpg`
- 如果把 `output_naming.mode` 改成 `original`，则恢复为原文件名追加 `_crop`
- 开启 debug 后，会在 `output/debug/` 中生成对应的 `_debug` 预览图
- debug 图会标出最终裁剪框，并显示使用的是 `auto` 还是 `fallback_center_crop`

程序在批处理结束后会输出：

- 总图片数
- 成功数量
- 自动检测数量
- 兜底中心裁剪数量
- 失败数量
- 失败文件名与原因

## 6. 已知局限

- V1 假设主体整体比背景更暗，如果背景也有大面积深色区域，误检概率会升高
- 当前不做自动旋转矫正，若样品明显倾斜，检测效果可能下降
- 当前不做透视校正，主要基于外接矩形直接裁剪
- 当主体严重偏离画面中心时，中心加权策略可能导致误判
- 当多个暗色矩形大小接近且都接近中心时，仍可能选错主体

## 7. 后续可升级方向

- 增加图片结果预览与人工确认
- 增加失败图片人工复核模式
- 增加自动旋转与倾斜矫正
- 增加统一输出尺寸与版式
- 增加基于模板或学习型方法的更强检测器

## 8. 项目结构

```text
sample-auto-crop/
├─ app.py
├─ crop.py
├─ config.json
├─ requirements.txt
├─ README.md
├─ input/
├─ output/
└─ examples/
```

## 9. 使用建议

- 先放 5 到 20 张代表性图片到 `input/` 做一轮测试
- 先开启 `--debug` 检查检测框是否稳定
- 如果裁得过紧或过松，优先调 `margin_ratio`
- 如果常把侧边样品选进去，优先调 `center_weight`、`min_score_for_auto` 和 `expected_aspect_ratio_range`
- 如果自动检测经常失败，可适当调低 `min_score_for_auto`，或先接受兜底中心裁剪结果
