# HumanEgo 头部左相机 Eye-to-Hand 标定

该包标定 `EYEL_Link` 到头部双目左相机原始光学坐标系的变换。可以单独使用右臂或左臂采集，也可以用两组数据估计一个共享的相机外参。ROS 图像桥接使用 Noetic 的 `/usr/bin/python3`，其余工具使用 Conda 环境 `humanego`。采集和验证仅读取电机反馈，机器人姿态由操作者通过现有控制方式调整。

## 1. 生成、打印和安装标定板

把包放在 `~/ROS/ego_ws/src/humanego_hand_eye_calib`，与现有的 `humanego_client` 和 `humanego_ros_adapter` 并列。从包目录执行以下标定工具命令。

```bash
cd ~/ROS/ego_ws/src/humanego_hand_eye_calib
scripts/run_generate_board.sh
```

默认在 `data/board/` 生成 `charuco_a4.pdf` 和 300 DPI 的 `charuco_a4.png`。PDF 使用精确的 A4 页面和毫米尺寸。用 **A4、实际大小 / 100%** 打印 PDF，关闭「适应页面」。实测 50 mm 和 100 mm 刻度、18 mm 单格及 90 × 126 mm 有效区。若尺寸偏离，重新调整打印比例。

沿虚线裁切，保留白边和下方夹持舌片。将纸平贴在刚性、平整、哑光的衬板上，再用夹爪固定舌片。右臂用 `LinearclampinggripperJZ01_Link`，左臂用 `LinearclampinggripperJZ02_Link`。每一组采集中保持板与夹爪刚性连接。同一只夹爪一旦重装、滑移或改变夹紧位置，就重新采集该臂的整组数据。双臂数据允许使用各自的安装位置。

默认目标是 5 × 7 格 ChArUco，字典 `DICT_4X4_50`，标记边长 13.5 mm。可将 `config/calib_config.yaml` 中的 `board.type` 改为 `chessboard` 并重新生成目标。普通棋盘格采集时让印有 `TOP` 的边始终朝图像上方、保持完整棋盘可见，将绕光轴的旋转控制在 ±45° 内，以保持角点编号一致。

## 2. 准备 ROS 和选择相机输入

在 ROS 终端使用 Noetic 环境。首次加入此包后构建并加载工作区。

```bash
cd ~/ROS/ego_ws
source /opt/ros/noetic/setup.bash
catkin_make -DPYTHON_EXECUTABLE=/usr/bin/python3
source devel/setup.bash
```

通过现有流程启动底层电机驱动和 ROS Master，确认两个反馈话题都有数据。腰部 FK 与客户端一样按三个腰部关节为零计算，采集期间保持既有的腰部零位约定。

```bash
rostopic echo -n1 /feedback_damiao_joint_states
rostopic echo -n1 /feedback_feetech_joint_states
roslaunch humanego_ros_adapter adapter.launch
```

电机桥接默认使用 `tcp://127.0.0.1:5557`。每种相机模式只启动一个设备读取者，并在切换模式之前释放相机。

- **直接模式**。让采集或验证程序独占 `/dev/video0`。按 `humanego_client/config/camera.yaml` 打开 5184 × 1944 MJPG 拼接流，切出原始左目后缩放。退出采集或验证会释放设备。
- **ROS 模式**。在另一个已加载 Noetic 工作区的终端运行下列命令，启动现有双目 launch 和图像桥。若 `camera_stereo.launch` 已运行，则省去 `include_stereo:=true`。图像桥只转发 `/stereo/left/image_raw`，默认端口为 `tcp://127.0.0.1:5558`。系统端需要 `rospy`、`sensor_msgs`、`cv_bridge`、`numpy` 和 `zmq`；工具端所需的 OpenCV、SciPy、NumPy、IKPy、PyZMQ 和 PyYAML 都在 `humanego` 环境中。

```bash
roslaunch humanego_hand_eye_calib hand_eye_calib.launch include_stereo:=true
rostopic hz /stereo/left/image_raw
```

GUI 需要可用的图形会话和带 HighGUI 支持的 OpenCV。工具默认在 2400 × 1800 原始左目图像上计算，预览窗口为 1200 × 900。内参从 `stereo.yaml` 的 640 × 480 按宽、高分别缩放，畸变系数保持原值。若有原始左目的 ROS `left.yaml`，可在采集和验证时都传入 `--left-intrinsics-yaml /path/to/left.yaml`，或在配置中设置 `camera.left_intrinsics_yaml`。配置里的内参覆盖路径相对于配置文件目录，`client_config_path` 相对于配置目录的上一级。建议两臂使用相同的分辨率与内参来源。

## 3. 采集右臂和左臂数据

以下示例采集右臂时使用直接模式，采集左臂时使用 ROS 模式。也可让两次采集使用同一种模式。给每组数据指定新的目录，或省略 `--output-dir`，以 UTC 时间和臂名自动创建目录。

```bash
scripts/run_collect.sh --arm right --camera-source direct --output-dir data/right_01
scripts/run_collect.sh --arm left --camera-source ros --output-dir data/left_01
```

让板覆盖画面的不同位置和距离，绕至少两个非平行轴改变板相对头部的方向。头部也可在相邻样本间改变朝向。避免全部样本来自同一深度、近似正对相机或仅做平移。每臂推荐 20 个有效姿态，默认最少 15 个。

- `Space` 或 `s` 保存画面中的当前姿态。HUD 显示角点、PnP 像素误差、距离、静止状态及最近已保存姿态。默认要求至少 6 个角点、PnP RMSE 不超过 2.0 px（2400 × 1800），且头部及所选臂的反馈在 0.35 秒窗口内满足速度阈值。相近姿态只提示，可继续保存。
- `d` 或 Backspace 撤销最近样本；`c` 在终端预览单臂求解；`q` 或 Esc 退出。
- 每个样本包含原始和标注 PNG。`samples.json` 记录内参、角点、两路原始电机反馈和时间戳、各 FK 矩阵及板到原始光学系的 PnP 位姿。图像和反馈通过同机单调时钟配对；直接模式的时间是 OpenCV 取帧时刻，因此仍需在停稳后采集。默认 `data/` 已被 Git 忽略。

## 4. 离线求解

单臂默认将报告写到对应会话目录。双臂可通过 `--output-dir` 指定输出位置。

```bash
scripts/run_solve.sh --session data/right_01
scripts/run_solve.sh --right-session data/right_01 --left-session data/left_01 \
  --output-dir data/dual_01
```

每臂计算 Tsai、Park、Horaud、Andreff、Daniilidis、Shah、Li。初值按角点重投影误差选择，配置的首选方法距最小误差在 1% 内时优先。默认使用 SciPy 鲁棒最小二乘优化角点重投影。独立解先用于左右臂交叉检查，随后双臂共同优化一个相机外参和两个独立板位姿。双臂拟合使用各自图像的原生像素残差。

- `calibration_report.yaml` 包含每种方法的 3D 平移与旋转一致性、2D 重投影误差、逐帧残差、左右臂独立解的差异、联合解和 URDF 标称差异。3D 一致性以各帧隐含板位姿与其均值的距离计算；2D RMSE 是所有角点的二维欧氏误差的均方根。
- `hand_eye_solved.yaml` 可直接交给验证工具。其 `T_optical_from_urdf_camera` 是 `T_{C←H}`，米制；客户端运行时再左乘 stereo `R1`。
- 比较方法间、两臂间和逐帧误差。若有超过默认 3.0 px（按 2400 × 1800 折算）的明显异常帧，可加 `--drop-outliers`。它按每臂首次拟合的残差筛除帧并重新求解，仍要求每臂有足够数量与角度分布的有效姿态。报告保留被筛掉的帧及其重新拟合后的误差。若多帧集中在相近姿态或同一时段异常，先检查板固定、图像帧和电机反馈。

## 5. 验证并应用

使用采集时相同的相机输入和内参覆盖，在多个静止姿态下比较夹爪与 TCP 的投影位置、方向，检查移动头部后也能一致对准。

```bash
scripts/run_verify.sh --arm both --camera-source direct \
  --hand-eye data/dual_01/hand_eye_solved.yaml
```

`EE` 表示 URDF 夹爪坐标系，`TCP` 表示客户端配置的 HumanEgo 手坐标系，含右手的 `origin_offset_m`，轴颜色为 X 红、Y 绿、Z 蓝。按 `t` 切换灰标及暗色坐标轴的 URDF 标称叠加，`r` 切换原始/校正图像（或以 `--rectified` 启动），`s` 保存当前叠加图至 `data/verification/`。有定制标称 YAML 时，可在配置中设置 `nominal_hand_eye_yaml`。

完成视觉检查后，用相同的输入和筛选参数重跑求解并加 `--apply`。该操作先将现用 `humanego_client/config/calibration/hand_eye.yaml` 备份为带 UTC 时间戳的 `hand_eye.yaml.<UTC>.bak`，再写入新外参。

```bash
scripts/run_solve.sh --right-session data/right_01 --left-session data/left_01 \
  --output-dir data/dual_01 --apply
```

重新启用策略执行之前，复核 `humanego_client/config/client.yaml` 的 `robot.control_offset_baselink_m`。若该项曾补偿旧外参的偏差，记录原值并以 `[0.0, 0.0, 0.0]` 重新核查，再决定保留多少独立的控制补偿。`--apply` 只替换外参文件。

## 6. VR 遥操共存模式（`teleop_ros`）

### 启动图像桥

按遥操的现有流程运行 `teleop_robot_bridge`，并启动 `humanego_ros_adapter` 提供电机反馈。在已加载 Noetic 工作区的 ROS 终端运行图像桥。切换前关闭占用同一图像桥端口的旧实例。遥操继续独占 `/dev/video0`，标定图像桥订阅已去畸变和校正的 `/data/left_eye_image` 与 `/data/right_eye_image`。保持 `include_stereo:=false`。

```bash
LD_PRELOAD=/lib/aarch64-linux-gnu/libgomp.so.1 \
  roslaunch humanego_hand_eye_calib hand_eye_calib.launch teleop:=true
```

左右图像使用 ROS 消息时间戳配对，默认最大时间差为 0.05 秒。采集、验证默认读取 `/home/nvidia/ROS/tele_ws/src/teleop_robot_bridge/config/calibration_stereo.yaml`，可用 `--teleop-calib-yaml` 指向遥操实际使用的标定文件。默认按收到的分辨率缩放左右投影矩阵，可直接处理 1920 × 1080、1280 × 720 或 640 × 360。若需要固定工作分辨率，同时设置 `camera.teleop_work_width` 和 `camera.teleop_work_height`。使用原生分辨率时，修改遥操输出尺寸后请新建采集会话。

### 采集左右臂并求解

使用同一块 5 × 7 格、18 mm 的 ChArUco 板。尽量让两目都能看到标定板，并等待反馈显示静止后捕获。预览并排显示左、右目及各自的角点数量。双目均检测成功时联合拟合板位姿。仅左目成功时可保留左目观测。每个样本保存两目的原始和标注 PNG，双目元数据写入 `schema_version: 2` 会话。640 × 360 下，采集与求解的误差阈值下限均为 1.0 px。

```bash
scripts/run_collect.sh --arm right --camera-source teleop_ros --output-dir data/right_teleop
scripts/run_collect.sh --arm left --camera-source teleop_ros --output-dir data/left_teleop
scripts/run_solve.sh --right-session data/right_teleop --left-session data/left_teleop \
  --output-dir data/dual_teleop
```

### 验证并恢复遥操配置

先在遥操模式下检查两目的 EE 和 TCP 叠加。按 `t` 对照标称 URDF 投影。画面标为 `TELEOP RECTIFIED`，按 `r` 时保持当前校正视图。

```bash
scripts/run_verify.sh --arm both --camera-source teleop_ros \
  --hand-eye data/dual_teleop/hand_eye_solved.yaml
```

随后停止遥操并释放相机，再用直接模式交叉验证。按 `r` 检查使用 `humanego_client/config/calibration/stereo.yaml` 的校正叠加，也检查原始左目叠加。两个模式都完成视觉检查后，再用相同的会话及求解参数加 `--apply`。

```bash
scripts/run_verify.sh --arm both --camera-source direct \
  --hand-eye data/dual_teleop/hand_eye_solved.yaml
```

标定完成后，将遥操的参数文件从备份恢复。下次启动遥操时会读取恢复后的参数。

```bash
cd /home/nvidia/ROS/tele_ws/src/teleop_robot_bridge/config
cp -p params.yaml.pre_hand_eye_calib.bak params.yaml
```

## 坐标关系

下标记法 `T_A_from_B` 表示把 B 中的点变换到 A。记 H 为 `EYEL_Link`，E 为所选臂的 URDF 夹爪，C 为原始左目 optical（X 向右、Y 向下、Z 向前），T 为板。

- `T_H_from_E = inv(T_base_from_H) @ T_base_from_E`
- 五种手眼算法使用 `T_E_from_H` 和 `T_C_from_T`，返回 `T_H_from_C`，写入前取逆。
- Shah 和 Li 使用 `T_C_from_T @ T_T_from_E = T_C_from_H @ T_H_from_E`，第一组输出为 `T_T_from_E`，第二组输出为可直接写入的 `T_C_from_H`。
- 重投影使用 `T_C_from_T = T_C_from_H @ T_H_from_E @ T_E_from_T`；校正视图则使用 `T_Crect_from_base = diag(R1,1) @ T_C_from_H @ inv(T_base_from_H)`。
- 遥操模式用遥操的 `R1` 将位姿从原始左目转换到校正左目，右目投影再左乘 `T_right_from_left`，将位姿从校正左目转换到校正右目。单帧板位姿经 `R1.T` 转回原始左目，求解输出仍为 `T_C_from_H`。

[OpenCV 4.13 手眼标定与机器人世界手眼标定接口](https://docs.opencv.org/4.13.0/d9/d0c/group__calib3d.html)
