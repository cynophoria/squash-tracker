# Squash Tracker

输入一个壁球视频，程序默认输出带标注的视频：

- 检测壁球运动员
- 绘制人体骨架模型
- 不启用壁球识别与跟踪，避免误检影响结果

项目参考了 `parkerdixon/squash-vision` 的任务方向。当前稳定功能聚焦在运动员检测和姿态骨架；壁球检测代码暂时保留为实验功能，需要显式开启。

## 安装

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .
```

首次运行会自动下载 `yolov8n-pose.pt`。

## 使用

```powershell
squash-analyze input.mp4 --output output.mp4
```

处理时实时显示结果：

```powershell
squash-analyze input.mp4 --output output.mp4 --show
```

处理完成后回放输出结果：

```powershell
squash-analyze input.mp4 --output output.mp4 --show-result
```

黑色背景，只显示骨架：

```powershell
squash-analyze input.mp4 --output skeleton.mp4 --render-mode skeleton
```

## 常用参数

- `--pose-model`: 姿态模型，默认 `yolov8n-pose.pt`
- `--conf`: 姿态检测置信度，默认 `0.35`
- `--imgsz`: 姿态模型推理尺寸，默认 `960`
- `--device`: 推理设备，例如 `cpu`、`0`、`cuda:0`
- `--render-mode`: 显示模式，`overlay` 为原视频叠加，`skeleton` 为黑底只显示骨架
- `--show`: 处理时弹窗预览，按 `q` 停止
- `--show-result`: 处理完成后回放输出视频，按 `q` 停止

## 实验性球追踪

壁球检测和跟踪现在默认关闭。如果以后需要重新测试，可以显式开启：

```powershell
squash-analyze input.mp4 --output output.mp4 --enable-ball-tracking --csv ball_track.csv
```

可配合这些参数调试：

- `--ball-model`: 可选，自定义球检测 YOLO 模型
- `--ball-hsv`: 可选 HSV 范围，格式 `hmin,hmax,smin,smax,vmin,vmax`
- `--ball-roi`: 只在指定区域检测球，格式 `x1,y1,x2,y2`
- `--max-ball-area`: 球候选最大面积，默认 `180`
- `--min-ball-radius`: 球候选最小半径，默认 `1.5`
- `--max-ball-radius`: 球候选最大半径，默认 `10`
- `--player-mask-pad`: 从小球检测中排除运动员框周围的像素，默认 `32`
- `--max-track-jump`: 已锁定轨迹后，普通运动检测候选允许跳动的最大像素距离，默认 `120`
- `--trail`: 绘制球轨迹的帧数，默认 `60`
