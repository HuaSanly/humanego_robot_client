# HumanEgo 机器人客户端

在 Conda 的 `humanego` 环境中采集双目图像、调用远端推理并支持键盘点动。

## 配置

- [`config/client.yaml`](config/client.yaml)
- [`config/camera.yaml`](config/camera.yaml)
- [`config/calibration/stereo.yaml`](config/calibration/stereo.yaml)
- [`config/calibration/hand_eye.yaml`](config/calibration/hand_eye.yaml)

`server.arm_mode` 可设为 `single_right`、`single_left` 或 `bimanual`，也可用 `--arm-mode` 覆盖。客户端和服务端须使用同一模式。各臂的运动学和 Home 分别配置在 `robot.arms` 和 `episode.home_joint_positions_rad`，可通过 `control.arms` 覆写各臂控制参数。

`robot.head` 配置头部偏航 `yaw_deg`（默认 `0.0`）和俯仰 `pitch_deg`（默认 `30.0`），以及到位容差、连续反馈样本数、超时和发布频率。旧配置省略此段时使用相同默认值。推理和点动在 `execute` 模式下先等待头部到位，后续命令槽位 11 和 12 始终使用配置目标弧度。`record_only` 启动时读取实测角度，按配置角度生成后续记录命令。手眼标定采集与验证也使用此配置，可传 `--skip-head-init` 保留当前头部姿态。

点动以 TCP 局部坐标系控制（`W/S` 前后、`A/D` 左右、`Q/E` 上下、`J/L/I/K/U/O` 旋转，`X` 退出）。按 `Tab` 切换左右臂，按空格开闭当前夹爪，按回车保存双臂实测 Home（默认写入 `config/home_pose.yaml`，使用 `--config` 时写在所选配置同目录下）。

## 启动

在本包目录创建环境。

```bash
conda env create -f environment.yml
```

启动 [ROS 适配器](../humanego_ros_adapter/README.md) 后，按需执行推理、点动或点动录包。

```bash
./start_client.sh
./start_client.sh --jog --control-mode execute
./start_client.sh --jog --control-mode execute --record-dir runs/ep1
./start_client.sh --init-head --head-yaw-deg 10 --head-pitch-deg 35
```

也可从仓库根目录运行 `./scripts/start_client.sh`、`./scripts/start_jog.sh`，或用 `./scripts/move_head.sh [俯仰角] [--yaw-deg 偏航角] [--config 路径]` 单独初始化头部。
