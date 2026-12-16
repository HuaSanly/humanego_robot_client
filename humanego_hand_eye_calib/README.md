# HumanEgo 手眼标定

对头部双目左相机进行 Eye-to-Hand 外参标定。

配置文件为 [`config/calib_config.yaml`](config/calib_config.yaml)。默认以 `camera_frame: base_link` 和 `direct` 直采模式标定固定头部姿态下的 `T_optical_from_base`。在此模式下，推理与验证直接使用相对于 `base_link` 的外参。动态头部模式可将 `camera_frame` 设为 `EYEL_Link`，或在采集时传入 `--camera-frame EYEL_Link`。

采集和验证在打开相机前，使用 `client_config_path` 指向的 `client.yaml` 中的 `robot.head` 初始化头部。该目标与推理、键盘点动共用，默认偏航 `0°`、俯仰 `30°`。头部已连续到位时跳过命令发布。采集和验证均支持 `--skip-head-init`，固定头部标定使用该选项时须确认当前姿态与外参对应。修改 `robot.head` 的角度后，需在新姿态下重新标定固定头部外参。

## 标定命令（推荐：固定头部 + direct + 键盘点动）

以下命令从仓库根目录执行。采集和验证前确保底层电机驱动与 [ROS 适配器](../humanego_ros_adapter/README.md)（`./scripts/start_ros_adapter.sh`）已启动，且不要同时运行占用 `/dev/video0` 的遥操图像节点。

可用 `./scripts/move_head.sh` 单独将头部移至与标定相同的配置目标。

1. （可选）新终端启动键盘点动程序，用于移动右臂采集多组位姿（不占用相机）：

   ```bash
   ./scripts/start_jog.sh
   ```

2. 采集右臂样本（直采 `direct` + 固定头部 `base_link`）：

   ```bash
   ./scripts/start_hand_eye_calib.sh collect --arm right --camera-source direct --output-dir data/right_direct
   ```

3. 求解外参（可加 `--drop-outliers` 自动剔除超阈值外点）：

   ```bash
   ./scripts/start_hand_eye_calib.sh solve --session data/right_direct --drop-outliers
   ```

4. 验证求解结果（默认验证当前生效外参，按 `r` 切换原图和双目校正图）：

   ```bash
   ./scripts/verify_hand_eye.sh --arm right --camera-source direct --rectified --hand-eye data/right_direct/hand_eye_solved.yaml
   ```

5. 验证通过后应用外参（会自动备份原 `hand_eye.yaml`）：

   ```bash
   ./scripts/start_hand_eye_calib.sh solve --session data/right_direct --drop-outliers --apply
   ```

> 其它可选模式：`board` 生成标定板；`bridge stereo` / `bridge teleop` 启动 ROS 图像桥（对应 `--camera-source ros` / `teleop_ros`）。使用 `--right-session ... --left-session ...` 时默认保存两臂的独立外参，添加 `--joint` 可为两臂保存同一联合解。单臂 `--apply` 会保留另一臂的外参。
