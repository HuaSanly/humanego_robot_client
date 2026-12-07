# HumanEgo 手眼标定

对头部双目左相机进行 Eye-to-Hand 外参标定。

配置文件为 [`config/calib_config.yaml`](config/calib_config.yaml)。默认使用固定头部 `camera_frame: base_link` + `direct` 直采模式（头部通过 `./scripts/move_head.sh` 固定在默认低头角后，直接标定 `T_optical_from_base`，推理与验证均不经过头部 FK 链路）。如需改回动态头部 `EYEL_Link` 模式，可将 `camera_frame` 设为 `EYEL_Link` 或传入 `--camera-frame EYEL_Link`。

## 标定命令（推荐：固定头部 + direct + 键盘点动）

以下命令从仓库根目录执行。采集和验证前确保底层电机驱动与 [ROS 适配器](../humanego_ros_adapter/README.md)（`./scripts/start_ros_adapter.sh`）已启动，且不要同时运行占用 `/dev/video0` 的遥操图像节点。

1. 将头部固定到默认低头角（`30°`）：

   ```bash
   ./scripts/move_head.sh
   ```

2. （可选）新终端启动键盘点动程序，用于移动右臂采集多组位姿（不占用相机）：

   ```bash
   ./scripts/start_jog.sh
   ```

3. 采集右臂样本（直采 `direct` + 固定头部 `base_link`）：

   ```bash
   ./scripts/start_hand_eye_calib.sh collect --arm right --camera-source direct --output-dir data/right_direct
   ```

4. 求解外参（可加 `--drop-outliers` 自动剔除超阈值外点）：

   ```bash
   ./scripts/start_hand_eye_calib.sh solve --session data/right_direct --drop-outliers
   ```

5. 验证求解结果（不加 `--hand-eye` 时默认验证当前生效外参；按 `r` 切换原图/双目校正图）：

   ```bash
   ./scripts/verify_hand_eye.sh --arm right --camera-source direct --rectified --hand-eye data/right_direct/hand_eye_solved.yaml
   ```

6. 验证通过后应用外参（会自动备份原 `hand_eye.yaml`）：

   ```bash
   ./scripts/start_hand_eye_calib.sh solve --session data/right_direct --drop-outliers --apply
   ```

> 其它可选模式：`board` 生成标定板；`bridge stereo` / `bridge teleop` 启动 ROS 图像桥（对应 `--camera-source ros` / `teleop_ros`）。使用 `--right-session ... --left-session ...` 时默认保存两臂的独立外参，添加 `--joint` 可为两臂保存同一联合解。单臂 `--apply` 会保留另一臂的外参。
