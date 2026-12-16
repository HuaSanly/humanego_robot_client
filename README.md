# HumanEgo 机器人客户端工作区

工作区包含进程控制台、双目推理客户端、ROS 电机桥接和手眼标定四个子包。

## 启动脚本

以下命令从仓库根目录（`~/ROS/ego_ws/src`）执行。

启动本机 Web 控制台：

```bash
./scripts/start_control_center.sh
```

启动 ROS 电机桥接：

```bash
./scripts/start_ros_adapter.sh
```

启动远端推理客户端：

```bash
./scripts/start_client.sh
```

启动键盘点动（默认执行模式，按回车保存到 `humanego_client/config/home_pose.yaml`）：

```bash
./scripts/start_jog.sh
```

启动键盘点动并录包：

```bash
./scripts/start_jog.sh --record-dir runs/ep1
```

手眼标定（完整步骤见 [手眼标定说明](humanego_hand_eye_calib/README.md)）：

```bash
./scripts/start_hand_eye_calib.sh board
```

验证当前生效的手眼外参（可附加 `--hand-eye <路径>` 或 `--camera-source teleop_ros`）：

```bash
./scripts/verify_hand_eye.sh
```

推理、键盘点动、手眼标定采集与验证共用 `humanego_client/config/client.yaml` 的 `robot.head`。默认偏航 `0°`、俯仰 `30°`。执行模式在启动时等待头部到位，后续推理和点动命令保持配置目标。`record_only` 启动时仅记录目标与实测角度。采集和验证可用 `--skip-head-init` 保留当前头部姿态。

如需通过 ROS 适配器单独设置头部角度，可从仓库根目录执行以下命令。省略角度时使用配置中的目标，`HEAD_TARGET_DEG` 和 `HEAD_YAW_DEG` 可提供默认覆盖值。

```bash
./scripts/move_head.sh
./scripts/move_head.sh 35
./scripts/move_head.sh --yaw-deg 10 35 --config humanego_client/config/client.yaml
```

ROS 启动脚本自动加载 `ego_ws/devel/setup.bash`，支持仓库位于 `ego_ws` 或 `ego_ws/src` 下。

## 子包与配置

- `humanego_control_center`（本机进程管理）：配置 [`tasks.json`](humanego_control_center/tasks.json)，说明 [控制台](humanego_control_center/README.md)
- `humanego_client`（双目采集、远端推理与键盘点动）：配置 [`config/client.yaml`](humanego_client/config/client.yaml)、[`camera.yaml`](humanego_client/config/camera.yaml)、[`calibration/stereo.yaml`](humanego_client/config/calibration/stereo.yaml)、[`calibration/hand_eye.yaml`](humanego_client/config/calibration/hand_eye.yaml)，说明 [客户端](humanego_client/README.md)
- `humanego_ros_adapter`（ROS 电机反馈与命令桥接）：配置 [`config/adapter.yaml`](humanego_ros_adapter/config/adapter.yaml)，说明 [ROS 适配器](humanego_ros_adapter/README.md)
- `humanego_hand_eye_calib`（头部左相机外参标定）：配置 [`config/calib_config.yaml`](humanego_hand_eye_calib/config/calib_config.yaml)，说明 [手眼标定](humanego_hand_eye_calib/README.md)
