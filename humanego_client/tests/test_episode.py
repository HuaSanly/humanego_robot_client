from contextlib import ExitStack
from contextvars import ContextVar
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch
from lerobot.inference import ActionChunk, ActionProvenance
from lerobot.remote_inference.client import RemoteClient
from lerobot.remote_inference.protocol import MessageType, ProtocolError

from humanego_client import main, runtime
from humanego_client.action_safety import ActionSafety
from humanego_client.config import load_config
from humanego_client.episode import EpisodeConfig, capture_home_pose, initialize_arms, move_arms
from humanego_client.head import HeadConfig, HeadInitResult
from humanego_client.ik import (
    GRIPPER_COMMAND_INDEX, MOTOR_COMMAND_INDEX, RIGHT_ARM_JOINTS, MotorCommandHold, joint_feedback_map,
)
from humanego_client.remote import ACTION_STEPS, LoggedRemoteClient
from humanego_client.runtime import RemoteChunkRunner


HOME = dict.fromkeys(RIGHT_ARM_JOINTS, 0.0)
RIGHT_JOINTS = {"right": RIGHT_ARM_JOINTS}
RIGHT_GRIPPER = GRIPPER_COMMAND_INDEX["right"]
SERVER = {
    "action_interval_s": 0.1, "refill_seconds": 1.0, "max_observation_age_s": 5.0,
    "action_timeout_s": 10.0, "startup_timeout_s": 20.0, "action_starvation_grace_s": 3.0,
}
CONTROL = {
    "min_position_m": [-1] * 3, "max_position_m": [1] * 3,
    "max_position_step_m": 0.1, "max_rotation_step_rad": 0.8, "max_joint_delta_rad": 0.9,
}


class EpisodeRunnerTests(unittest.TestCase):
    def make_runner(self, probabilities):
        self.clock = SimpleNamespace(now=10.0)
        self.clock.monotonic = lambda: self.clock.now
        self.enterContext(patch.object(runtime, "time", self.clock))

        def infer(request, *, require_done, on_observation_sent, cancelled, **kwargs):
            self.assertTrue(require_done)
            self.assertFalse(cancelled())
            on_observation_sent()
            observation = request.observation
            provenance = ActionProvenance(
                observation.capture_time, observation.task, observation.task_version,
                observation.observation_id, request.request_id, request.generation,
                "session", "instance", "artifact",
            )
            return ActionChunk(None, torch.zeros(ACTION_STEPS, 10), provenance, ACTION_STEPS), next(probabilities)

        client = SimpleNamespace(generation=3, session_id="session", instance_id="instance",
                                 artifact_identity="artifact", infer=Mock(side_effect=infer))
        config = EpisodeConfig.load({}, "record_only", RIGHT_JOINTS)
        runner = RemoteChunkRunner(client, SERVER, "pick_cube", "record_only", episode=config)
        self.addCleanup(runner.wait_for_worker)
        self.addCleanup(runner.close, "test")
        return runner

    def request(self, runner):
        self.clock.now += 0.01
        runner.request_if_needed(lambda: ({}, self.clock.now, {}))
        runner.future.result(timeout=2)

    def test_high_score_drains_the_last_chunk_and_stops_refilling(self):
        runner = self.make_runner(iter([0.2, 0.995]))
        arm = runner.arm_state()
        self.request(runner)
        runner.request_if_needed(lambda: None)
        for _ in range(ACTION_STEPS - 1):
            self.assertIsNotNone(runner.pop_action())
        self.request(runner)
        runner.request_if_needed(lambda: None)
        self.assertTrue(arm.draining)
        self.assertEqual(3, arm.runtime.generation)
        remaining = arm.runtime.queue.qsize()
        self.assertGreater(remaining, 1)
        for _ in range(remaining):
            self.assertFalse(runner.finished_draining())
            self.assertIsNotNone(runner.pop_action())
        self.assertTrue(runner.finished_draining())
        self.assertEqual(2, runner.client.infer.call_count)

    def test_timeout_discards_buffer_and_ignores_finished_late_reply(self):
        runner = self.make_runner(iter([0.2, 0.999]))
        arm = runner.arm_state()
        self.request(runner)
        runner.request_if_needed(lambda: None)
        for _ in range(ACTION_STEPS - 1):
            self.assertIsNotNone(runner.pop_action())
        self.request(runner)
        runner.deadline = self.clock.now
        runner.request_if_needed(lambda: None)
        self.assertFalse(arm.draining)
        self.assertTrue(runner._inference_cancelled(runner.request, runner._request_cancelled))
        self.assertEqual(1, runner.close("timeout"))
        self.assertEqual(0, arm.runtime.queue.qsize())
        self.assertEqual(1, arm.chunks_received)

    def test_done_field_is_validated_only_for_episode_requests(self):
        client = LoggedRemoteClient.__new__(LoggedRemoteClient)
        client.transport = SimpleNamespace(on_observation_sent=ContextVar("on_sent"))
        chunk = object()

        def base_infer(self, request):
            self._exchange()
            return chunk

        with patch.object(RemoteClient, "infer", base_infer):
            for body in ({}, {"done_prob": True}, {"done_prob": float("nan")}, {"done_prob": 2}):
                response = SimpleNamespace(message_type=MessageType.ACTION, body=body)
                with self.subTest(body=body), patch.object(RemoteClient, "_exchange", return_value=response):
                    with self.assertRaises(ProtocolError):
                        client.infer(None, require_done=True)
                    self.assertIs(chunk, client.infer(None))
            response = SimpleNamespace(message_type=MessageType.ACTION, body={"done_prob": 0.995})
            with patch.object(RemoteClient, "_exchange", return_value=response):
                self.assertEqual((chunk, 0.995), client.infer(None, require_done=True))


class HomeMoveTests(unittest.TestCase):
    def simulated_move(self, *, follow=True, send_failure=None, freeze_damiao=False):
        clock = SimpleNamespace(now=0.0)
        clock.monotonic = lambda: clock.now

        def advance(seconds):
            clock.now += seconds

        clock.sleep = advance
        feedback = {"damiao": np.array([0.2] * 4 + [0.06] * 4), "feetech": np.zeros(10)}
        feedback["feetech"][:2] = [0.1, -0.1]
        positions = []

        def get_state(max_age, *, require_motor_timestamps):
            self.assertTrue(require_motor_timestamps)
            return {
                "feedback": {name: values.copy() for name, values in feedback.items()},
                "motor_feedback_at": {"damiao": 0.0 if freeze_damiao else clock.now, "feetech": clock.now},
            }

        def send_command(command, mode):
            self.assertEqual("execute", mode)
            positions.append(command.copy())
            if send_failure:
                raise send_failure
            if follow:
                feedback["damiao"] = command[3:11].copy()
                feedback["feetech"] = command[11:].copy()
                feedback["feetech"][:2] = 0.0

        bridge = SimpleNamespace(get_state=get_state, send_command=send_command)
        ik = SimpleNamespace(
            side="right", active_joint_names=RIGHT_ARM_JOINTS,
            joint_limits=dict.fromkeys(RIGHT_ARM_JOINTS, (-1.0, 1.0)),
            forward=lambda values: np.eye(4),
        )
        episode = EpisodeConfig.load(
            {"home_joint_positions_rad": {"right": HOME}, "reset_timeout_s": 2.0}, "execute", RIGHT_JOINTS,
        )
        safeties = {"right": ActionSafety(CONTROL, np.eye(4))}
        hold = MotorCommandHold()
        start = joint_feedback_map(feedback)

        def run(*, initialize=False, expected_start=start):
            with patch("humanego_client.episode.time", clock):
                move = initialize_arms if initialize else move_arms
                kwargs = {} if initialize else {"expected_start": expected_start}
                return move(bridge, [(ik, np.eye(4))], safeties, episode, expected_start if initialize else HOME,
                            max_state_age=0.1, open_angles={"right": 0.04}, command_hold=hold, **kwargs)

        return run, positions, hold

    def test_initialize_moves_to_saved_home_and_opens_gripper_in_one_command(self):
        run, positions, hold = self.simulated_move()
        self.assertEqual(HOME, run(initialize=True))
        command, = positions
        np.testing.assert_array_equal(command[[MOTOR_COMMAND_INDEX[name] for name in HOME]], list(HOME.values()))
        np.testing.assert_array_equal(command[11:13], [0.1, -0.1])
        self.assertAlmostEqual(command[RIGHT_GRIPPER], 0.04)
        np.testing.assert_array_equal(hold.current, command)

    def test_move_opens_gripper_after_joints_arrive_and_holds_other_motors(self):
        run, positions, hold = self.simulated_move()
        reached = run()
        self.assertEqual(HOME, {name: reached[name] for name in HOME})
        arm_command, gripper_command = positions
        self.assertEqual(0.0, arm_command[RIGHT_GRIPPER])
        self.assertAlmostEqual(gripper_command[RIGHT_GRIPPER], 0.04)
        np.testing.assert_array_equal(gripper_command[11:13], [0.1, -0.1])
        np.testing.assert_array_equal(hold.current, gripper_command)

    def test_stalled_arm_times_out_without_opening(self):
        run, positions, _ = self.simulated_move(follow=False)
        with self.assertRaisesRegex(TimeoutError, "max joint error"):
            run()
        self.assertEqual(1, len(positions))
        self.assertEqual(0.0, positions[0][RIGHT_GRIPPER])

    def test_move_stops_after_send_failure(self):
        run, positions, hold = self.simulated_move(send_failure=TimeoutError("bridge timed out"))
        with self.assertRaisesRegex(TimeoutError, "bridge timed out"):
            run()
        self.assertEqual(1, len(positions))
        self.assertIsNone(hold.current)

    def test_arrival_requires_fresh_feedback_from_both_sources(self):
        run, positions, _ = self.simulated_move(freeze_damiao=True)
        with self.assertRaisesRegex(TimeoutError, "no fresh feedback"):
            run()
        self.assertEqual(1, len(positions))
        self.assertEqual(0.0, positions[0][RIGHT_GRIPPER])

    def test_initialize_checks_drift_before_sending(self):
        run, positions, _ = self.simulated_move()
        with self.assertRaisesRegex(RuntimeError, "arms moved"):
            run(initialize=True, expected_start=HOME)
        self.assertFalse(positions)

    def test_capture_uses_measured_raised_angles_after_both_arms_settle(self):
        clock = SimpleNamespace(now=0.0)
        clock.monotonic = lambda: clock.now

        def advance(seconds):
            clock.now += seconds

        clock.sleep = advance

        def get_state(max_age, *, require_motor_timestamps):
            self.assertTrue(require_motor_timestamps)
            now = clock.monotonic()
            left = 0.0 if now < 0.2 else 0.3
            damiao = np.array([left] * 4 + [0.11, 0.22, 0.33, 0.44])
            feetech = np.array([0.0] * 5 + [0.55, 0.66, 0.77, 0.0, 0.0])
            return {
                "feedback": {"damiao": damiao, "feetech": feetech},
                "motor_feedback_at": {"damiao": now, "feetech": now},
            }

        bridge = Mock(get_state=get_state)
        with patch("humanego_client.episode.time", clock):
            pose = capture_home_pose(bridge, RIGHT_ARM_JOINTS, 0.1)
        self.assertEqual(dict(zip(RIGHT_ARM_JOINTS, [0.11, 0.22, 0.33, 0.44, 0.55, 0.66, 0.77])), pose)
        self.assertGreaterEqual(clock.now, 1.2)
        bridge.send_command.assert_not_called()

    def test_execute_requires_a_saved_home_pose(self):
        with self.assertRaisesRegex(ValueError, r"home_joint_positions_rad\.right.*active_joint_names"):
            EpisodeConfig.load({}, "execute", RIGHT_JOINTS)

    def test_rejects_removed_initial_pose_even_when_null_or_disabled(self):
        for value in (None, {}):
            with self.subTest(value=value), self.assertRaisesRegex(
                ValueError, r"episode\.initial_pose has been removed; configure episode\.home_joint_positions_rad instead",
            ):
                EpisodeConfig.load({"enabled": False, "initial_pose": value}, "execute", RIGHT_JOINTS)


class EpisodeLifecycleTests(unittest.TestCase):
    def simulated_client(self, *, delay=None, reset_failure=None, mode="execute", episode_enabled=True):
        config, _ = load_config(Path(__file__).resolve().parents[1] / "config" / "client.yaml")
        config["episode"]["repeat_delay_s"] = delay
        if not episode_enabled:
            config["episode"] = None
        config["control"]["mode"] = mode
        config["server"]["arm_mode"] = "single_right"
        stack = self.enterContext(ExitStack())
        remote = Mock(generation=0)

        def control(operation, generation):
            self.assertEqual("reset", operation)
            remote.generation = generation

        remote.control.side_effect = control
        stack.enter_context(patch.object(main, "load_yaml"))
        stack.enter_context(patch.object(main, "load_calibrations", return_value=(
            {}, {"right": {"urdf_camera_frame": "base_link"}},
        )))
        spec = SimpleNamespace(ik=Mock(), hand=np.eye(4), gripper_open_angle=0.89, T_optical_from_urdf_camera=np.eye(4))
        stack.enter_context(patch.object(main.ArmObservationSpec, "from_config", return_value=spec))
        self.bridge = stack.enter_context(patch.object(main, "RosBridgeClient")).return_value
        camera = stack.enter_context(patch.object(main, "BufferedStereoCamera"))
        stack.enter_context(patch.object(main, "connect_remote", return_value=(remote, None)))

        def init_head(bridge, head_config, *, max_state_age, mode, command_hold):
            target = head_config.target_rad
            command_hold.set_head_targets(*target)
            command_hold.latch({"damiao": np.zeros(8), "feetech": np.zeros(10)})
            return HeadInitResult(target, (0.0, 0.0), target, moved=mode == "execute")

        self.head_startup = stack.enter_context(patch.object(main, "initialize_head", side_effect=init_head))
        feedback = {"damiao": np.full(8, 0.05), "feetech": np.full(10, 0.01)}
        self.stable = stack.enter_context(patch.object(main, "wait_for_stable_feedback", return_value={"feedback": feedback}))
        startup = stack.enter_context(patch.object(main, "initialize_arms", return_value=HOME))
        reset = stack.enter_context(patch.object(main, "move_arms", side_effect=reset_failure))
        generations = []

        def new_runner(client, *args, **kwargs):
            generations.append(client.generation)
            return Mock(client=client)

        stack.enter_context(patch.object(main, "RemoteChunkRunner", side_effect=new_runner))
        playback = stack.enter_context(patch.object(main, "_play_episode"))
        self.lifecycle = Mock()
        for label, operation in (("head", self.head_startup), ("stable", self.stable), ("arms", startup),
                                 ("camera", camera), ("playback", playback)):
            self.lifecycle.attach_mock(operation, label)
        return config, playback, generations, startup, reset, remote, camera

    def test_repeat_starts_new_generations_and_reopens_camera(self):
        config, playback, generations, startup, reset, remote, camera = self.simulated_client(delay=0)
        playback.side_effect = ["model_done", "timeout", KeyboardInterrupt()]
        with self.assertRaises(KeyboardInterrupt):
            main._run(config)
        self.assertEqual([0, 1, 2], generations)
        startup.assert_called_once()
        reset.assert_called_once()
        self.assertEqual(HOME, reset.call_args.args[4])
        self.assertIs(startup.call_args.kwargs["command_hold"], reset.call_args.kwargs["command_hold"])
        self.assertIs(self.head_startup.call_args.kwargs["command_hold"], reset.call_args.kwargs["command_hold"])
        self.assertEqual(2, remote.control.call_count)
        self.assertEqual(3, camera.call_count)

    def test_completed_episode_does_not_move_home_again(self):
        config, playback, generations, startup, reset, remote, _ = self.simulated_client()
        playback.return_value = "model_done"
        self.assertEqual("model_done", main._run(config))
        self.assertEqual([0], generations)
        startup.assert_called_once()
        reset.assert_not_called()
        remote.control.assert_not_called()

    def test_reset_failure_cannot_start_another_round(self):
        config, playback, generations, startup, reset, remote, _ = self.simulated_client(
            delay=0, reset_failure=TimeoutError("reset stalled"),
        )
        playback.return_value = "timeout"
        with self.assertRaisesRegex(TimeoutError, "reset stalled"):
            main._run(config)
        self.assertEqual([0], generations)
        startup.assert_called_once()
        reset.assert_called_once()
        remote.control.assert_not_called()

    def test_record_only_skips_physical_home_moves(self):
        config, playback, _, startup, reset, remote, _ = self.simulated_client(mode="record_only")
        playback.return_value = "timeout"
        self.assertEqual("timeout", main._run(config))
        startup.assert_not_called()
        reset.assert_not_called()
        remote.control.assert_not_called()

    def test_head_initializes_before_stable_feedback_arms_and_camera(self):
        config, playback, _, startup, _, _, _ = self.simulated_client()
        playback.return_value = "model_done"
        trace = Mock()
        self.assertEqual("model_done", main._run(config, trace=trace))

        self.assertEqual(["head", "stable", "arms", "camera", "playback"],
                         [call[0] for call in self.lifecycle.mock_calls if "." not in call[0]])
        self.stable.assert_called_once_with(self.bridge, config["ipc"]["max_state_age_s"],
                                           list(RIGHT_ARM_JOINTS), include_head=True)
        hold = self.head_startup.call_args.kwargs["command_hold"]
        self.assertIs(hold, startup.call_args.kwargs["command_hold"])
        self.assertIs(hold, playback.call_args.kwargs["command_hold"])
        target = HeadConfig.from_robot_config(config["robot"]).target_rad
        np.testing.assert_array_equal(hold.current[3:11], np.full(8, 0.05))
        np.testing.assert_array_equal(hold.current[11:13], target)
        events = [(call.args[0], call.kwargs) for call in trace.emit.call_args_list]
        self.assertEqual({"yaw_deg": 0.0, "pitch_deg": 30.0}, events[0][1]["head"])
        self.assertEqual([
            ("phase_start", dict(phase="head_init", episode_id=1)),
            ("phase_end", dict(phase="head_init", episode_id=1, status="complete", moved=True,
                               target_rad=target, measured_rad=(0.0, 0.0), held_rad=target)),
        ], [event for event in events if event[1].get("phase") == "head_init"])

    def test_head_initializes_without_episode_and_in_record_only(self):
        for mode, episode_enabled in (("execute", False), ("record_only", False), ("record_only", True)):
            with self.subTest(mode=mode, episode_enabled=episode_enabled):
                config, playback, _, startup, _, _, _ = self.simulated_client(mode=mode, episode_enabled=episode_enabled)
                playback.return_value = "timeout"
                trace = Mock()
                self.assertEqual("timeout", main._run(config, trace=trace))
                startup.assert_not_called()
                self.stable.assert_not_called()
                self.assertEqual(["head", "camera", "playback"],
                                 [call[0] for call in self.lifecycle.mock_calls if "." not in call[0]])
                hold = playback.call_args.kwargs["command_hold"]
                head_config = HeadConfig.from_robot_config(config["robot"])
                self.head_startup.assert_called_once_with(self.bridge, head_config,
                                                          max_state_age=config["ipc"]["max_state_age_s"],
                                                          mode=mode, command_hold=hold)
                np.testing.assert_array_equal(hold.current[11:13], head_config.target_rad)
                phases = [call for call in trace.emit.call_args_list if call.kwargs.get("phase") == "head_init"]
                self.assertEqual(2 if mode == "execute" else 0, len(phases))


if __name__ == "__main__":
    unittest.main()
