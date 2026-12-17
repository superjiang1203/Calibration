# 相机标定工作台

## 工作台功能

| 模块 | 用途 |
| --- | --- |
| Galaxy 灰度 | 查看灰度画面，调整曝光和增益，检查靶标是否清晰。 |
| Vcamera RGB | 查看图漾相机的彩色画面，检查设备连接和成像效果。 |
| IMU 预览 | 对比 IMU 和视觉测得的姿态，观察静止时的漂移。 |
| 普通内参 | 获取相机的焦距、主点和畸变参数，用于校正图像和估计位姿。 |
| 双目外参 | 确定两台相机的相对位置和朝向，将两路测量结果转换到同一坐标系。 |
| Marker 几何标定 | 确定各码角点在导航棒上的三维位置。可按顶部 ID 选择多支导航棒同拍，分别导出几何结果。标定后可加载几何 YAML 或结果目录，独立拍摄验证组并检查重投影误差。 |
| 竖轴定位 | 确定红宝石球心相对导航棒原点的位置，用于实时定位末端。 |
| IMU 标定 | 确定 IMU 与导航棒坐标系之间的旋转关系，用于辅助姿态追踪。 |

两种相机预览都支持识别 ArUco 和 AprilTag、检查各角点的重投影误差，以及追踪已标定的导航棒和末端。

Galaxy 配置中的 `marker_optics` 对应 HN-P-1224-20M-C1.1/1 镜头、F/8 和 2.74 μm 像元。新标定的 4×4 ArUco 导航棒使用内外黑白边界联合定位。竖轴定位和追踪会读取几何 YAML 中的角点模型，旧文件保留原角点检测方式。

## 启动

在工程根目录按相机连接位置选择启动方式。

| 相机连接位置 | 启动命令 |
| --- | --- |
| 本机 | `python python/scripts/calibrate.py studio --local` |
| 远端主机 | `python python/scripts/calibrate.py studio --ssh camera-lab` |

采集数据保存在相机所在主机的 `data/`，标定结果保存在 `output/`。

<details>
<summary>首次安装与配置</summary>

在连接相机的主机上激活项目环境，安装依赖和对应的相机 SDK。

```powershell
python -m pip install -r requirements-calibration.txt
python -m python.scripts.install_sdks galaxy vcamera
```

- 相机 SDK 可按设备选择 `galaxy`、`vcamera` 或 `orbbec`。另见 [IMU 安装说明](python/scripts/imu_calibration/README.md)。
- 各模块的默认配置见 [configs/studio.json](configs/studio.json)，相机参数见 [configs/cameras/](configs/cameras/)。
- `camera-lab` 是工作台中远端主机的配置名，保存在 `configs/ssh.local.json`，可参考 [SSH 配置模板](configs/ssh.example.json)。

</details>

<details>
<summary>Python 模块分工</summary>

| 位置 | 职责 |
| --- | --- |
| `python/scripts/workflow/` | 读取工作流配置，调度命令行和 Studio |
| `python/scripts/sensor_capture/` | 设备适配、相机选项、帧读取和实时预览 |
| `python/scripts/sensor_intrinsics/` | 棋盘采集会话、角点测量、内参拟合与验证 |
| `python/scripts/stereo_calibration/` | 传感器配对标定、固定参数复核和质量报告 |
| `python/scripts/marker_calibration/` | ArUco 采集会话、marker 几何和尖端标定 |
| `python/scripts/imu_calibration/` | IMU 数据读取、姿态预览与安装旋转标定 |
| `python/scripts/session_storage.py` | 会话路径、图像与标定结果落盘 |

</details>
