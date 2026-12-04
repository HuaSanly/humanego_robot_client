# HumanEgo 机器人客户端工作区

工作区包含进程控制台、双目推理客户端、ROS 电机桥接和手眼标定四个子包。

## 启动脚本

以下命令从仓库根目录执行。

| 脚本 | 启动命令 | 用途 |
| --- | --- | --- |
| [`start_control_center.sh`](scripts/start_control_center.sh) | `./scripts/start_control_center.sh` | 启动本机控制台 |
| [`start_ros_adapter.sh`](scripts/start_ros_adapter.sh) | `./scripts/start_ros_adapter.sh` | 启动 ROS 电机桥接 |
| [`start_client.sh`](scripts/start_client.sh) | `./scripts/start_client.sh` | 启动远端推理客户端 |
| [`start_jog.sh`](scripts/start_jog.sh) | `./scripts/start_jog.sh` | 启动键盘点动，默认执行模式 |
| [`start_hand_eye_calib.sh`](scripts/start_hand_eye_calib.sh) | `./scripts/start_hand_eye_calib.sh board` | 生成标定板，其他子命令见包内说明 |
| [`move_head.sh`](scripts/move_head.sh) | `./scripts/move_head.sh 30` | 将头部调整到指定角度，单位为度 |

ROS 启动脚本读取 `ego_ws/devel/setup.bash`，支持仓库位于 `ego_ws` 或 `ego_ws/src` 下。

## 子包与配置

| 包名 | 职责 | 配置路径 | 说明 |
| --- | --- | --- | --- |
| `humanego_control_center` | 本机进程管理 | [`tasks.json`](humanego_control_center/tasks.json) | [控制台](humanego_control_center/README.md) |
| `humanego_client` | 双目采集、远端推理与键盘点动 | [`config/client.yaml`](humanego_client/config/client.yaml) 及下列相机配置 | [客户端](humanego_client/README.md) |
| `humanego_ros_adapter` | ROS 电机反馈与命令桥接 | [`config/adapter.yaml`](humanego_ros_adapter/config/adapter.yaml) | [ROS 适配器](humanego_ros_adapter/README.md) |
| `humanego_hand_eye_calib` | 头部左相机外参标定 | [`config/calib_config.yaml`](humanego_hand_eye_calib/config/calib_config.yaml) | [手眼标定](humanego_hand_eye_calib/README.md) |

客户端相机配置位于 `humanego_client/config/`。

- [`camera.yaml`](humanego_client/config/camera.yaml)
- [`calibration/stereo.yaml`](humanego_client/config/calibration/stereo.yaml)
- [`calibration/hand_eye.yaml`](humanego_client/config/calibration/hand_eye.yaml)

## 键盘点动录包

从仓库根目录执行。

```bash
./scripts/start_jog.sh --record-dir runs/ep1
```

点动时按回车，将原位写入默认配置旁的 `humanego_client/config/home_pose.yaml`。
