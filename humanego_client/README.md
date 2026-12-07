# HumanEgo 机器人客户端

在 Conda 的 `humanego` 环境中采集双目图像、调用远端推理并支持键盘点动。

## 配置

- [`config/client.yaml`](config/client.yaml)
- [`config/camera.yaml`](config/camera.yaml)
- [`config/calibration/stereo.yaml`](config/calibration/stereo.yaml)
- [`config/calibration/hand_eye.yaml`](config/calibration/hand_eye.yaml)

`server.arm_mode` 可设为 `single_right`、`single_left` 或 `bimanual`，也可用 `--arm-mode` 覆盖。客户端和服务端须使用同一模式。各臂的运动学和 Home 分别配置在 `robot.arms` 和 `episode.home_joint_positions_rad`，可通过 `control.arms` 覆写各臂控制参数。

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
```

也可从仓库根目录运行 `./scripts/start_client.sh` 或 `./scripts/start_jog.sh`。
