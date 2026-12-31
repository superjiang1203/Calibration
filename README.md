# 相机标定工作台

## 工作台功能

| 模块 | 用途 |
| --- | --- |
| Galaxy 灰度 | 查看单目或 Galaxy Stereo 画面，调节曝光和增益，追踪导航棒与末端。 |
| Vcamera RGB | 查看图漾相机的彩色画面，检查设备连接和成像效果。 |
| IMU 预览 | 对比 IMU 和视觉测得的姿态，观察静止时的漂移。 |
| 普通内参 | 获取相机的焦距、主点和畸变参数，用于校正图像和估计位姿。 |
| 双目外参 | 求解两台相机间的变换、基线长度和对称极线误差。未拍验证组时只报告训练精度。 |
| Marker 几何标定 | 用单目或 Galaxy Stereo 联合求解各码角点在导航棒上的三维位置。可按顶部 ID 选择多支导航棒同拍，分别导出几何结果。标定后可加载几何 YAML 或结果目录，独立拍摄验证组并检查重投影误差。 |
| 竖轴定位 | 确定红宝石球心相对导航棒原点的位置。纯视觉模式用训练组自动比较原算法与加权算法，验证组只用于检验。 |
| IMU 标定 | 确定 IMU 与导航棒坐标系之间的旋转关系，用于辅助姿态追踪。 |

复制几何标定结果时，请将同名的 `.covariance.npz` 与几何 YAML 放在一起，供竖轴定位估算角点的不确定度。旧 YAML 仍可使用，缺少匹配文件时只估算视觉位姿的不确定度。

两种相机预览都支持识别 ArUco 和 AprilTag、检查各角点的重投影误差，以及追踪已标定的导航棒和末端。

采集预览只标示码框和 ID。拍照时用原图核对 ID，几何标定、几何验证和竖轴定位求解时再精化角点。IMU 安装标定仅对选入采样窗口的帧精化角点。日常位姿追踪使用轻量算法。

## Galaxy Stereo

[基线、极线约束与联合优化的数学模型](python/scripts/stereo_calibration/geometry.md)

1. 在「双目外参」选择「Galaxy Stereo」。默认设备 1 为左、2 为右，按实物核对画面。顺序相反时，在 [双目配置](configs/extrinsics/galaxy_pair.json) 交换两个 `sensor_index`。使用 11×8 内角点、35 mm 棋盘，左右内参可分别指定或一起留空估计。更换相机或调整支架后重新标定。
2. 在「Marker 几何标定」选择「Galaxy Stereo」，填入上一步的结果目录。左右都要看到完整棋盘和同名码。组内只移动整个相机支架，停稳后保存。续拍与复算使用会话中保存的内外参。
3. 在「Galaxy 灰度」的「相机数量」中选择单机或双机。双机可直接点击「仅预览双机」，追踪时再填写双目结果目录和几何或末端 YAML。位置以原始左相机为准，两路共同拟合一个位姿。双机追踪预览在 4504×4504 的 gxipy 配置下使用 2×2 硬件像素合并，输出 2248×2248 并换算内参。标定仍用原分辨率。双目有效追踪帧率统计最近两秒成功解出的位姿。

界面显示主机收帧时间差，仅供参考，双大恒两路各有新帧即可配对，标定时请停稳后保存。运动追踪时两机曝光可能错开，精密动态测量建议使用同源硬件触发。

## 启动

在工程根目录按相机连接位置选择启动方式。

| 相机连接位置 | 启动命令 |
| --- | --- |
| 本机 | `python python/scripts/calibrate.py studio --local` |
| 远端主机 | `python python/scripts/calibrate.py studio --ssh camera-lab` |

采集数据保存在相机所在主机的 `data/`，标定结果保存在 `output/`。

标定、采集和验证的控制台输出按任务追加到启动主机的 `logs/YYYY-MM-DD.log`，包含错误信息和退出码。直接在 Linux 上运行时请查看 Linux 工程目录。通过 Studio SSH 运行时请查看启动 Studio 的主机。相机预览和帧率诊断单独写入 `logs/diagnostics/YYYY-MM-DD.log`。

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
