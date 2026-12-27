"""Standard library only, so these run anywhere."""

import asyncio
import json
import os
import subprocess
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import Mock, patch

import websockets

from ekido_agent.agent import Agent, AgentConfig
from ekido_agent.spawner import DockerOptions, Runner, container_name, docker_run_args, reap_orphans
from ekido_agent.tailer import EventTailer
from ekido_agent.telemetry import native_bf16, parse_nvidia_smi


class Telemetry(unittest.TestCase):
    def test_parses_a_real_line(self):
        line = "NVIDIA GeForce RTX 3060 Laptop GPU, GPU-abc, 6144, 769, 29, 66, 25.03, 8.6, 581.80"
        sample = parse_nvidia_smi(line)[0]
        self.assertEqual(sample.name, "NVIDIA GeForce RTX 3060 Laptop GPU")
        self.assertEqual((sample.memory_total_mib, sample.memory_used_mib, sample.util_pct, sample.temp_c, sample.power_w), (6144, 769, 29, 66, 25.03))
        self.assertEqual((sample.compute_cap, sample.driver), ("8.6", "581.80"))

    def test_unknown_values_stay_unknown_not_zero(self):
        sample = parse_nvidia_smi("Tesla T4, GPU-x, 15360, 0, [N/A], [Not Supported], [N/A], [N/A], 550.1")[0]
        self.assertIsNone(sample.util_pct)
        self.assertIsNone(sample.temp_c)
        self.assertIsNone(sample.power_w)
        self.assertIsNone(sample.compute_cap)
        self.assertEqual(sample.memory_used_mib, 0)

    def test_garbage_is_skipped(self):
        self.assertEqual(parse_nvidia_smi("command not found\n\n"), [])

    def test_multiple_gpus(self):
        lines = "A, u1, 1, 1, 1, 1, 1, 8.0, d\nB, u2, 2, 2, 2, 2, 2, 7.5, d"
        self.assertEqual([s.name for s in parse_nvidia_smi(lines)], ["A", "B"])

    def test_bf16_native_only_from_ampere(self):
        self.assertTrue(native_bf16("8.6"))
        self.assertTrue(native_bf16("9.0"))
        self.assertFalse(native_bf16("7.5"))  # T4 emulates it, which is what this check exists for.
        self.assertIsNone(native_bf16(None))
        self.assertIsNone(native_bf16("bad"))


class DockerSecurity(unittest.TestCase):
    args = docker_run_args("n", "/work", DockerOptions())

    def flag_value(self, flag):
        return self.args[self.args.index(flag) + 1]

    def test_isolation_flags_are_present(self):
        self.assertEqual(self.flag_value("--network"), "none")
        self.assertEqual(self.flag_value("--cap-drop"), "ALL")
        self.assertEqual(self.flag_value("--security-opt"), "no-new-privileges")
        self.assertIn("--read-only", self.args)
        self.assertEqual(self.flag_value("--user"), "1000")

    def test_resource_limits_are_present(self):
        for flag in ("--memory", "--cpus", "--pids-limit"):
            self.assertIn(flag, self.args)

    def test_never_privileged_or_host_network(self):
        joined = " ".join(self.args)
        for bad in ("--privileged", "--network host", "docker.sock", "--pid host"):
            self.assertNotIn(bad, joined)

    def test_runs_only_the_runtime_module(self):
        self.assertEqual(self.args[-4:], ["python", "-m", "ekido_runtime.run", "/run_data/config.json"])

    def test_code_mounts_are_read_only(self):
        args = docker_run_args("n", "/work", DockerOptions(code_mounts=(("/src", "/app"),)))
        self.assertIn("/src:/app:ro", args)

    def test_gpu_can_be_off_for_cpu_fallback(self):
        self.assertNotIn("--gpus", docker_run_args("n", "/work", DockerOptions(gpu=False)))

    def test_container_name_is_unique_per_attempt(self):
        self.assertNotEqual(container_name("abc", 1), container_name("abc", 2))

    def test_startup_does_not_kill_other_agents_containers(self):
        with patch("ekido_agent.spawner.subprocess.run") as docker:
            self.assertEqual(reap_orphans(), [])
            docker.assert_not_called()


class RunnerConfig(unittest.TestCase):
    def test_docker_paths_use_container_view(self):
        with tempfile.TemporaryDirectory() as tmp:
            final = Runner("job", 1, Path(tmp)).write_config({"resume_from": r"C:\host\ckpt", "x": 1})
            self.assertEqual(final["workdir"], "/run_data")
            self.assertEqual(final["lease_file"], "/run_data/lease")
            self.assertEqual(final["resume_from"], "/run_data/resume")
            self.assertEqual(json.loads((Path(tmp) / "config.json").read_text())["x"], 1)
            self.assertTrue((Path(tmp) / "lease").exists())

    def test_process_paths_use_host_view(self):
        with tempfile.TemporaryDirectory() as tmp:
            final = Runner("job", 1, Path(tmp), mode="process").write_config({})
            self.assertEqual(final["workdir"], tmp)

    def test_unknown_mode_refused(self):
        with self.assertRaises(ValueError):
            Runner("job", 1, Path("."), mode="vm")

    def test_checkpoint_request_creates_marker(self):
        with tempfile.TemporaryDirectory() as tmp:
            Runner("job", 1, Path(tmp)).request_checkpoint()
            self.assertTrue((Path(tmp) / "checkpoint_now").exists())


class Tailer(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "events.jsonl"

    def append(self, data: bytes):
        with open(self.path, "ab") as handle:
            handle.write(data)

    def test_missing_file_is_empty(self):
        self.assertEqual(EventTailer(self.path).read_new(), [])

    def test_reads_only_new_lines(self):
        tailer = EventTailer(self.path)
        self.append(b'{"kind":"a"}\n')
        self.assertEqual([e["kind"] for e in tailer.read_new()], ["a"])
        self.assertEqual(tailer.read_new(), [])
        self.append(b'{"kind":"b"}\n')
        self.assertEqual([e["kind"] for e in tailer.read_new()], ["b"])

    def test_waits_for_a_complete_line(self):
        tailer = EventTailer(self.path)
        self.append(b'{"kind":"pa')
        self.assertEqual(tailer.read_new(), [])
        self.append(b'rtial"}\n')
        self.assertEqual(tailer.read_new()[0]["kind"], "partial")

    def test_malformed_lines_are_counted_not_fatal(self):
        tailer = EventTailer(self.path)
        self.append(b'not json\n[1,2]\n{"no":"kind"}\n{"kind":"ok"}\n')
        self.assertEqual([e["kind"] for e in tailer.read_new()], ["ok"])
        self.assertEqual(tailer.malformed, 3)


class RunLease(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch("ekido_agent.agent.LEASE_RENEW_SECONDS", 0.01))
        self.agent = Agent(AgentConfig("ws://coordinator", "provider", "0x" + "11" * 32, "0x" + "22" * 32, root))
        self.agent.ws = object()
        self.agent.job_id, self.agent.fencing_token = "job", 1
        self.runner = self.agent.runner = Mock(workdir=root)
        self.runner.poll.return_value = None
        (root / "events.jsonl").write_text('{"kind":"checkpoint.ready"}\n')
        started = asyncio.Event()
        self.renewed = asyncio.Event()
        self.runner.renew_lease.side_effect = self.renewed.set

        async def upload(*args):
            started.set()
            await asyncio.Event().wait()

        self.agent.upload_checkpoint = upload
        self.task = self.agent.run_task = asyncio.create_task(self.agent.follow_run(self.runner, "job", 1))
        self.addAsyncCleanup(self.cancel_run)
        await asyncio.wait_for(started.wait(), 1)
        self.renewed.clear()
        await asyncio.wait_for(self.renewed.wait(), 1)

    async def cancel_run(self):
        self.task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await self.task

    async def assert_lapsed(self):
        self.renewed.clear()
        await asyncio.sleep(0.05)
        self.assertFalse(self.renewed.is_set())

    async def test_slow_upload_keeps_renewing(self):
        self.renewed.clear()
        await asyncio.wait_for(self.renewed.wait(), 1)
        self.assertFalse(self.task.done())

    async def test_stop_during_upload(self):
        await self.agent.stop_run(1, "cancelled")
        await self.assert_lapsed()
        self.assertTrue(self.task.cancelled())

    async def test_follow_cancelled_with_assignment_still_set(self):
        await self.cancel_run()
        await self.assert_lapsed()

    async def test_a_short_disconnect_does_not_stop_the_run(self):
        self.agent.ws = None
        self.renewed.clear()
        await asyncio.wait_for(self.renewed.wait(), 1)

    async def test_one_failed_renewal_is_tried_again(self):
        failed = asyncio.Event()

        def fail_once():
            self.runner.renew_lease.side_effect = self.renewed.set
            failed.set()
            raise PermissionError("in use")

        self.runner.renew_lease.side_effect = fail_once
        await asyncio.wait_for(failed.wait(), 1)
        self.renewed.clear()
        await asyncio.wait_for(self.renewed.wait(), 1)

    async def test_fenced_during_upload(self):
        self.agent.fencing_token = 2
        await self.assert_lapsed()

    async def test_exit_during_upload(self):
        self.runner.poll.return_value = 0
        await self.assert_lapsed()


class ProviderKit(unittest.TestCase):
    def test_setup_uses_pinned_language_model(self):
        from ekido_core.job_spec import LLM_BASES, MODEL_REVISIONS

        kit = Path(__file__).resolve().parents[2] / "provider-kit"
        base = LLM_BASES[0]
        for script in ("setup.sh", "setup.ps1"):
            with self.subTest(script=script), patch.object(sys, "path", sys.path.copy()):
                code = (kit / script).read_text().split('-c "\n')[1].split('"')[0]
                transformers = Mock()
                with patch.dict(sys.modules, transformers=transformers):
                    exec(code, {})
                for loader in (transformers.AutoTokenizer, transformers.AutoModelForCausalLM):
                    loader.from_pretrained.assert_called_once_with(base, revision=MODEL_REVISIONS[base])

    @unittest.skipIf(os.name == "nt", "setup.sh is for macOS and Linux")
    def test_setup_says_how_to_add_a_missing_venv(self):
        script = Path(__file__).resolve().parents[2] / "provider-kit" / "setup.sh"
        with tempfile.TemporaryDirectory() as tmp:
            folder, python = Path(tmp, "kit"), Path(tmp, "bin", "python3.12")
            folder.mkdir()
            python.parent.mkdir()
            (folder / "setup.sh").write_bytes(script.read_bytes().replace(b"\r\n", b"\n"))
            python.write_text('#!/bin/sh\ncase "$2" in *ensurepip*) exit 1;; *print*) echo 3.12;; *version_info*) exit 0;; *) exit 9;; esac\n')
            python.chmod(0o755)
            env = {**os.environ, "PATH": f"{python.parent}:{os.environ['PATH']}"}
            done = subprocess.run(["bash", str(folder / "setup.sh")], env=env, capture_output=True, text=True, timeout=30)
            self.assertEqual(done.returncode, 1, done.stderr)
            self.assertIn("sudo apt install python3.12-venv", done.stdout)
            self.assertFalse((folder / ".venv").exists())


class Sending(unittest.IsolatedAsyncioTestCase):
    async def test_a_closed_socket_doesnt_stop_the_run_being_followed(self):
        class ClosedSocket:
            async def send(self, _):
                raise websockets.ConnectionClosed(None, None)

        agent = Agent(AgentConfig("ws://coordinator", "provider", "0x" + "11" * 32, "0x" + "22" * 32, Path(".")))
        agent.ws = ClosedSocket()
        with self.assertLogs("gpuchain.agent", "WARNING"):
            await agent.send("run.progress", {"step": 1})


class CoordinatorRestarts(unittest.IsolatedAsyncioTestCase):
    """The coordinator restarts on every deploy. A run must not be stopped by that, and its end must not go unreported."""

    async def asyncSetUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch("ekido_agent.agent.RETRY_SECONDS", 0.01))
        self.agent = Agent(AgentConfig("ws://coordinator", "provider", "0x" + "11" * 32, "0x" + "22" * 32, self.root))
        self.sent = []

        class Socket:
            async def send(_, raw):
                self.sent.append(json.loads(raw))

        self.socket = Socket()
        (self.root / "weights").write_bytes(b"x")
        self.event = {"path": str(self.root), "step": 5, "manifest": {"files": {"weights": {"sha256": "a" * 64, "bytes": 1}}}}
        self.slept = []

    def reconnect(self):
        self.agent.ws, self.agent.upload_token = self.socket, "new"

    async def upload(self, outcomes):
        """Uploads one checkpoint. Each outcome is None (stored), or a function that returns the error to raise."""
        def attempt(path, digest):
            outcome = outcomes.pop(0)
            if outcome is not None:
                raise outcome()

        self.agent._upload = attempt
        with patch("ekido_agent.agent.asyncio.sleep", side_effect=self.note_sleep):
            return await asyncio.wait_for(self.agent.upload_checkpoint(Mock(workdir=self.root), self.event, "job", 1), 5)

    real_sleep = staticmethod(asyncio.sleep)

    async def note_sleep(self, seconds):
        self.slept.append(seconds)
        await self.real_sleep(0)

    @staticmethod
    def http(code):
        return lambda: urllib.error.HTTPError("http://coordinator", code, "refused", {}, None)

    async def test_the_end_of_a_run_is_reported_after_the_reconnect(self):
        waiting = asyncio.create_task(self.agent.deliver("run.exited", {"reason": "PROCESS_EXIT"}, job_id="job", fencing_token=1))
        await asyncio.sleep(0.05)
        self.assertFalse(waiting.done())
        self.reconnect()
        await asyncio.wait_for(waiting, 1)
        self.assertEqual([m["type"] for m in self.sent], ["run.exited"])

    async def test_progress_does_not_wait(self):
        self.assertTrue(await asyncio.wait_for(self.agent.forward(Mock(), {"kind": "run.progress", "step": 1}, "job", 1), 1))
        self.assertEqual(self.sent, [])

    async def test_an_upload_refused_because_of_the_restart_is_tried_again(self):
        self.agent.ws, self.agent.upload_token = self.socket, "old"

        def lost():  # the restarted coordinator does not know the old token
            self.agent.ws = self.agent.upload_token = None
            asyncio.run_coroutine_threadsafe(self.come_back(), loop)
            return self.http(401)()

        loop = asyncio.get_running_loop()
        self.assertTrue(await self.upload([lost, None]))
        self.assertEqual([m["type"] for m in self.sent], ["checkpoint.uploaded"])

    async def come_back(self):
        await self.real_sleep(0.02)
        self.reconnect()

    async def test_the_proxy_answering_for_a_stopped_coordinator_is_not_a_refusal(self):
        self.reconnect()
        self.assertTrue(await self.upload([self.http(502), self.http(503), None]))
        self.assertEqual(self.slept, [1, 2])

    async def test_a_refused_file_still_ends_the_run(self):
        self.reconnect()
        self.assertFalse(await self.upload([self.http(422)]))
        self.assertEqual([m["type"] for m in self.sent], ["run.warning"])

    async def test_a_store_that_stays_broken_ends_the_run(self):
        self.reconnect()
        self.assertFalse(await self.upload([self.http(500)] * 3))

    async def test_the_hello_comes_first_and_names_the_run(self):
        self.agent.runner, self.agent.job_id, self.agent.fencing_token = Mock(), "job", 7
        with patch("ekido_agent.agent.read_gpus", return_value=[]):
            await self.agent.hello(self.socket)
        self.assertIsNone(self.agent.ws)  # nothing else can be sent before it
        self.assertEqual(self.sent[0]["payload"]["running"], {"job_id": "job", "fencing_token": 7})
        self.agent.runner = None
        with patch("ekido_agent.agent.read_gpus", return_value=[]):
            await self.agent.hello(self.socket)
        self.assertIsNone(self.sent[1]["payload"]["running"])


class ResumeDownloads(unittest.TestCase):
    def test_unexpected_file_names_are_refused_before_any_download(self):
        for name in ("../escaped.py", "nested/file", r"..\escaped.py", r"C:\escaped.py", "/escaped.py", "extra.safetensors"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                agent = Agent(AgentConfig("ws://coordinator", "provider", "0x" + "11" * 32, "0x" + "22" * 32, Path(tmp)))
                agent._download = Mock()
                files = {n: {"sha256": "a" * 64, "bytes": 8} for n in ("trainable.safetensors", "optimizer.safetensors", name)}
                with self.assertRaises(ValueError):
                    agent._prepare_resume(Path(tmp), {"files": files})
                agent._download.assert_not_called()


if __name__ == "__main__":
    unittest.main()
