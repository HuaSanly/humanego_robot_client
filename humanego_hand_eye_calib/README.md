# HumanEgo 手眼标定

对头部双目左相机进行 Eye-to-Hand 外参标定。

配置文件为 [`config/calib_config.yaml`](config/calib_config.yaml)。

## 标定命令

以下命令从仓库根目录执行。采集和验证前启动 [ROS 适配器](../humanego_ros_adapter/README.md)。

1. 生成标定板。

   ```bash
   ./scripts/start_hand_eye_calib.sh board
   ```
2. 按需启动图像桥。直接读取相机时跳过此步。

   ```bash
   ./scripts/start_hand_eye_calib.sh bridge stereo
   ./scripts/start_hand_eye_calib.sh bridge teleop
   ```

   已有 ROS 双目源时可用 `bridge`。对应的相机来源为 `ros` 和 `teleop_ros`。

3. 采集左右臂样本。以下示例使用直接读取模式。

   ```bash
   ./scripts/start_hand_eye_calib.sh collect --arm right --camera-source direct --output-dir runs/right
   ./scripts/start_hand_eye_calib.sh collect --arm left --camera-source direct --output-dir runs/left
   ```
4. 求解外参。

   ```bash
   ./scripts/start_hand_eye_calib.sh solve --right-session runs/right --left-session runs/left --output-dir runs/calib
   ```
5. 验证求解结果（不加 `--hand-eye` 时默认验证当前生效外参）。

   ```bash
   ./scripts/verify_hand_eye.sh --camera-source direct --hand-eye runs/calib/hand_eye_solved.yaml
   ```
6. 验证通过后应用外参。

   ```bash
   ./scripts/start_hand_eye_calib.sh solve --right-session runs/right --left-session runs/left --output-dir runs/calib --apply
   ```
