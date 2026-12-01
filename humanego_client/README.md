# HumanEgo local client

This package captures a USB stereo camera directly, rectifies the side-by-side UVC stream, reads robot state through a local ZeroMQ bridge, and uses the official LeRobot remote inference client. It does not use ROS camera topics.

## Environment

Create the isolated environment from this directory:

    conda env create -f environment.yml
    conda activate humanego

The environment pins Python 3.12.15, PyTorch 2.7.1, torchvision 0.22.1, and the LeRobot revision validated by the server branch. This Jetson client uses CPU PyTorch for remote request serialization and local FK/IK; the inference model and GPU work remain on the server. Create the environment with `conda env create -f environment.yml` and activate it with `conda activate humanego`.

## Configuration

1. Set config/camera.yaml to the UVC device and packed side-by-side mode. The reference USB camera is read at `5184x1944` (`2592x1944` per eye), each eye is downsampled to `640x480`, then rectified and sent as RGB. The device advertises `5184x1944`; `5194x1944` is not a supported mode.
2. Fill config/calibration/stereo.yaml with measured intrinsics, distortion, relative rotation and translation in metres. Set calibration_validated: true only after checking rectification.
3. `config/calibration/hand_eye.yaml` defines the axis conversion from the URDF `EYEL_Link` to the raw left optical frame. The client combines it with live URDF FK from the head feedback and OpenCV's left rectification rotation `R1` for every observation. Head feedback is used for camera localization only; head joints are never action targets, so normal head motor noise does not stop the client. The transform currently assumes the `EYEL_Link` origin is at the left optical center; verify that translation against the camera CAD or a hand-eye calibration.
4. `config/client.yaml` is preconfigured for `tcp/192.168.5.16:7447`, deployment `humanego-pick-cube-anchor`, and the exported HumanEgo semantics string. Images are JPEG-encoded at quality 85 before transport and decoded by the remote inference protocol to the same RGB feature shape. `humanego_brx` is the server `robot_type`, not the Zenoh deployment name. A local `server.yaml` is optional when these three values are present.
5. Start the ROS-side adapter described below. Leave control.mode as record_only until the robot adapter, IK, limits, calibrations and emergency stop have been checked. Change to execute only for supervised low-speed commissioning.

Start the ROS adapter first with `roslaunch humanego_ros_adapter adapter.launch`, then run `launch/humanego_client.sh` from a second terminal. Do not launch `camera_stereo.launch`: the client process owns `/dev/video0` and reads the packed USB stream directly. Missing calibration values deliberately prevent startup.

## Initial pose and episode reset

Complete console bring-up and let the controlled arm reach the raised posture before starting the client in `execute` mode. The client waits for steady feedback from the head and the controlled arm, then solves a joint target using that arm's measured TCP position and the fixed `episode.initial_pose.right_hand_rotation_in_base` orientation. By default the right hand's X points forward, Y points left, and Z points up in the robot base frame. The startup planner mirrors the fixed orientation when used for a left arm. The deployed policy controls the right arm. The client checks each endpoint against the joint limits and Cartesian workspace before publishing it with the right gripper's open target. The camera opens for observation after feedback confirms final arrival within tolerance.

During policy execution, a background thread captures and rectifies stereo pairs and keeps the three latest pairs in memory. The client selects the newest unused pair when it needs to request inference and combines it with the current feedback. It uses the earlier of the frame and feedback timestamps for the observation age. Action playback runs at the configured control interval and can consume valid queued actions between camera frames.

The client drops observations and action replies that exceed the observation age limit, then samples again. A client-side inference timeout also triggers resampling. If a server-side deadline faults the inference session, the client opens a new session and sends fresh observations. If there are no fresh queued actions, the robot waits at its last commanded target. The client drains valid actions from the final chunk when its `done_prob` reaches `done_threshold` (default 0.99). At the episode-wide `timeout_s` (default 120), it stops sending policy actions and clears the queue.

The client sends the same controlled-arm targets once on episode completion or timeout. It opens the right gripper after the arm target is reached. The full motor vector carries measured positions for the inactive arm. The configured reset timeout and joint tolerance also apply to the startup arrival check. `record_only` observes the current physical posture and sends no startup or reset motion.

The default `episode.initial_pose.tcp_drop_m: 0.10` targets a 10 cm descent in three equal steps after the orientation move. The three targets use the position and orientation measured after that first move as their common reference. The client sends one arm target per step and uses the arrival feedback to seed the next IK solve. The relative descent allows up to 10 cm of vertical error and 15 cm of horizontal error. For a fixed base-frame height, use `tcp_z_in_base_m` in place of `tcp_drop_m`.

For configurations using a saved right-arm home, omit `initial_pose` and set `home_joint_positions_rad` from `./launch/humanego_client.sh --capture-home-pose`. The saved right-arm target is used at both startup and reset.

Keep `repeat_delay_s: null` to exit after reset, or set a delay in seconds to repeat. The server clears episode state before the next observation. The operator can use the delay to prepare the scene for the next round.

Set `control.gripper_close_delay_s` to hold the right gripper open after the first debounced policy close request of each episode. Arm targets continue during the delay. Once the delay expires, the next valid action requesting closure sends the close command. An open request cancels a pending close and a later close request starts the timer again. Subsequent closures after the first close command are immediate. The default `0.0` disables the delay.

### Jog and save the right-arm home

Start the ROS adapter and exit the regular inference client. In an interactive terminal, run

    ./launch/humanego_client.sh --jog-home-pose --control-mode execute

Use `W/S` for X, `A/D` for Y, and `R/F` for Z in the robot base frame. X points forward, Y points left, and Z points up. Use `J/L` to rotate about the current TCP's Z axis (yaw), `I/K` about its X axis (pitch), and `U/O` about its Y axis (roll). The first key in each pair applies a positive increment. Rotation targets keep the current TCP origin fixed. The display and saved YPR use base-frame ZYX angles in degrees. Press `1` for 5 mm and 2° steps or `2` for 10 mm and 5° steps. Each motion key solves from fresh feedback and publishes the resulting joint target within the URDF bounds. The next key can be handled as soon as the ROS adapter acknowledges publication.

Press Enter to save the settled pose to `home_pose.yaml` in the current directory. Each save replaces the previous export in that file. Copy its `initial_pose: null` and `home_joint_positions_rad` entries into the existing `episode` mapping in `config/client.yaml`, replacing the old entries. The XYZ and YPR comment is for reference. Press `Q` to exit before restarting the inference client.

### Record one manual episode

With the ROS adapter running and the regular inference client stopped, run from this directory:

    conda activate humanego
    ./launch/humanego_client.sh --jog-home-pose --control-mode execute --record-dir runs/pick_cube_001

Wait for `Recording NPZ`, then use the jog keys above. Press `G` to open the right gripper, `H` to close it, and `Q` to finish recording. Use a new output directory for each episode. Choose `--control-mode record_only` to capture observations with movement and gripper commands disabled.

Each numbered `.npz` contains `left` and `right` rectified RGB images (`uint8`, `480 × 640 × 3`) and the measured `state` (`float32`, `10`) in the client data contract below. Frames with unavailable or stale feedback are skipped. The recorder uses the stereo camera and local ROS bridge.

## ROS bridge protocol

The ROS-side process runs in the existing ROS Noetic environment. It subscribes only to the Damiao arm and Feetech head/arm feedback topics, then publishes the complete motor vector to `/command_joint_states`; it does not perform FK or IK and does not publish end-effector targets. The HumanEgo Conda environment does not import rospy. The adapter listens on the configured ZeroMQ REP endpoint and accepts JSON requests:

    {"protocol":"humanego_ros_bridge_v1","id":"...","sequence":1,"operation":"get_state"}

It replies with the same id, ok: true, and feedback containing `captured_at_monotonic` plus `damiao[8]` and `feetech[10]` radian arrays. Timestamps use the host monotonic clock. For `record_command` and `publish_command`, requests contain the complete 21-position motor vector in the established order: three waist positions fixed at zero, eight Damiao positions, then ten Feetech positions. Only the explicit `execute` mode publishes a command.

The ROS topic names and fixed motor order were read from `robot_ego_client`; its implementation was not copied. The HumanEgo client owns the robot URDF FK/IK and maps the solved right-arm joints into the motor vector before sending it to the ROS adapter.

## Client data contract

The client sends RGB uint8 arrays shaped [480,640,3] for each rectified eye and a hand state `[x,y,z,R00,R01,R10,R11,R20,R21,gripper]` in left rectified optical coordinates (X image-right, Y image-down, Z forward). With the right wrist camera facing up and the fingertips pointing forward, hand +X runs left to right along the slide rail (JawBlock02 to JawBlock01), +Y runs from the finger roots to the fingertips, and +Z points up along X × Y. In `config/client.yaml`, `robot.T_urdf_ee_from_hand` maps the nominal right-hand frame, centered at the midpoint between the nominally closed fingertips, into the URDF `LinearclampinggripperJZ01_Link` frame. `robot.origin_offset_m` shifts that origin by `[X, Y, Z]` along the hand's local axes, in metres. The default `[0.0, 0.0, 0.02]` shifts the origin 20 mm along +Z. The client sends the hand pose in optical coordinates and converts each returned TCP target to the robot base frame for local IK. The server returns 50 absolute actions of the same pose layout plus continuous grasp. Positions are metres. Waist joints use the fixed zero pose for FK and commands. Each target is checked against Cartesian and joint limits, then assembled into the full motor vector.

`robot.control_offset_baselink_m` adds `[dX, dY, dZ]` in metres to each model target's XYZ after conversion to `base_link` and before motion checks and IK. The axes are +X forward, +Y left, and +Z up. The supplied `[0.035, 0.0, -0.02]` moves the target 35 mm forward and 20 mm down.

Policy IK solves for the configured hand origin (TCP) in `base_link`. It prioritizes TCP position and reuses the existing joint and Cartesian limits. If the FK position error exceeds 5 mm, it retries with position alone. A step that still misses the target or has no admissible solution is skipped. The motor controller retains the previous target and the client continues processing the remaining actions. Without grasp leveling, `control.grasp_rotation_tolerance_deg` (default 25 degrees) limits the orientation error between the IK result and the model target when closing the gripper. If the error exceeds this tolerance, the arm may continue moving with the gripper open.

`control.chunk_blend_steps` in `config/client.yaml` controls the TCP pose transition at each aligned chunk switch. The default is `8`, about 0.4 seconds at 20 played steps per second. `0` switches directly, and `1` blends the first incoming target halfway. During a longer transition the first target follows the valid old tail and the last follows the incoming chunk. A suffix with one usable action keeps its exact endpoint. Position and orientation are blended in the base frame. Each tick consumes one incoming action. The incoming grasp value still goes through the usual debounce and closing checks.

`control.grasp_leveling_enabled: true` in `config/client.yaml` enables grasp leveling. The client looks ahead up to eight valid queued actions for two consecutive close requests and starts the five-command leveling ramp during approach. The correction follows the model heading in `base_link` and uses the existing per-step rotation limit. Neither the preview nor the ramp sends a close command.

In execute mode, once `control.grasp_debounce_steps` is met and the current IK result passes the closing orientation check, that frame supplies the fixed arm target. When a leveling reference is active, the IK result must be within `control.grasp_level_rotation_tolerance_deg` (default 25 degrees) of the horizontal reference. The client publishes the arm target with the gripper open and pauses dequeuing. It sends close when fresh TCP feedback is within 5 mm of the held IK pose and its orientation error relative to that pose is within the applicable closing tolerance, capped at 0.20 rad (about 11.5 degrees). The close command changes only the gripper target.

The client resumes after distinct gripper feedback shows closing travel and a stable aperture for 0.10 s. A stable partial close is accepted after at least 5% closing travel. Inference replies still merge during the pause and new requests follow the normal refill threshold. Playback resumes from the valid buffered actions, blending from the measured TCP. If the arm cannot settle within one second or the source observation expires before close, the client requests a new observation with the gripper open. If closure feedback times out, the episode ends with the last arm and gripper command held. Grasp leveling defaults to `false`.

## Inference run logs

Every inference launch creates a time-stamped directory under `runs/client_logs` in the client checkout. The terminal prints its full path as `RUN_LOGS directory=...`.

- `client.log` contains the client's DEBUG messages, including chunk scheduling, queue status and errors. The terminal defaults to INFO.
- `events.jsonl` contains numeric observations, actions, control timings and feedback. It contains no camera images.

Use `--trace-dir` to choose a different parent directory. For example, from the client checkout:

    conda activate humanego
    ./launch/humanego_client.sh --control-mode record_only --trace-dir runs/client_logs

The files are saved in both `record_only` and `execute` mode.

| Event | What it records |
| --- | --- |
| `refill_requested` | Startup or refill decision, queue depth, configured and effective refill threshold, observation cursor, frame and feedback timestamps, and camera read and image processing timings. |
| `observation_sent` | Send time, observation age, and the exact 10-value state published with the observation. Join to `refill_requested` by request identity. |
| `chunk_received`, `chunk_merged` | Full decoded canonical action matrix, completion probability if valid, receipt time, then the aligned merge decision and counts for trimmed, replaced and added steps. A received chunk can be rejected without entering the queue. |
| `chunk_transition` | Transition step and weight, old pose source, incoming TCP target, and blended TCP target before optional grasp leveling. The raw incoming action remains in `action_dequeued`. |
| `grasp_leveling` | Leveling weight, input TCP pose, horizontal reference and adjusted IK target. `grasp_deferred` identifies the IK or feedback orientation check that delayed closing. |
| `grasp_settle_started`, `grasp_settle_ended`, `grasp_hold_started`, `grasp_hold_ended` | The fixed TCP target at debounce, an aborted settle, the close command acknowledgment and the closure feedback outcome. The gripper-only command has `grasp_close_only` and `held_action_index`. |
| `grasp_playback_resumed`, `grasp_replan` | The queue depth and blend length when playback resumes, or the reason the client discarded the queue to retry a grasp. |
| `action_dequeued`, `action_rejected` | The action and its source row, plus the reason when safety, IK, command construction or the episode deadline prevents dispatch. |
| `ik_solution`, `grasp_deferred` | Requested TCP pose, FK of the candidate, TCP position and rotation residuals, solver duration, whether the position-only retry was used, and whether the closing request was held for orientation. The URDF end-effector position error is kept for comparison with older logs. The position acceptance threshold applies to `tcp_position_error_m`. |
| `command_sent`, `command_result` | Motor command, target hand pose, grasp before and after the close delay, control-stage timings and the bridge reply. Join these rows by `command_id`. |
| `robot_feedback` | Measured joint positions and grasp, feedback time, the FK hand pose in the base frame and the camera transform used by the policy control loop. |
| Queue, request and session events | Empty and resumed queues, expired steps, failed or discarded requests, session resets and reconnects, and episode totals. |

Each row has a sequence number `seq` and a local monotonic timestamp `t_mono_s`. Use `episode_id` to select a round and `(session_id, generation, request_id)` to connect an observation, its reply, the merge and the actions. `chunk_step` is a zero-based row in `chunk_received.actions`. `command_sent.feedback_captured_at_s` identifies the feedback sample used to calculate the command. The header records both coordinate frames, units, vector ordering and run settings. Clients and servers can join by request identity and compute local elapsed times using their own clocks.

`published` means the bridge reported publication to ROS. Compare command targets with later `robot_feedback` to assess motion. `recorded` is the bridge's dry-run response. `unknown` can mean the command reached the bridge but the client did not receive a usable acknowledgment. A timeout during the local send has status `not_sent`.

The background writer flushes both files periodically and drains its queue on shutdown. The `trace_end` footer reports `complete`, `dropped_events` and `dropped_log_lines`. Check the footer and terminal warnings before using a capture to investigate missing steps.

## Checks

If test files are available locally, run them with:

    PYTHONPATH=src python -m unittest discover -s tests -v

These checks do not validate camera calibration, robot IK, server task success, or the real-robot safety envelope.
