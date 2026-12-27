"""A device must not keep a customer's rows or model once its part of the job is over."""

import asyncio
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch
from uuid import uuid4

from ekido_agent.agent import Agent, AgentConfig
from ekido_agent.workdir import clear_leftovers, clear_run_directory, run_directory


def fill(folder: Path, age: float = 0) -> Path:
    """The files a run leaves in its folder."""
    for name in ("dataset.jsonl", "config.json", "lease", "runtime.log", "events.jsonl", "checkpoints/step_5/trainable.safetensors", "resume/optimizer.safetensors"):
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("customer data")
    stamp = time.time() - age
    for path in [*folder.rglob("*"), folder]:
        os.utime(path, (stamp, stamp))
    return folder


def left(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.iterdir())


class Folders(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()

    def test_only_the_two_logs_stay(self):
        folder = fill(run_directory(self.root, str(uuid4()), 1))
        self.assertTrue(clear_run_directory(folder))
        self.assertEqual(left(folder), ["events.jsonl", "runtime.log"])
        self.assertTrue(clear_run_directory(folder))
        self.assertTrue(clear_run_directory(self.root / "never-made"))

    def test_a_link_is_removed_but_what_it_points_to_is_not(self):
        outside = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (outside / "photo.jpg").write_text("not ours")
        folder = fill(run_directory(self.root, str(uuid4()), 1))
        try:
            (folder / "resume2").symlink_to(outside, target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest("directory symlink creation unavailable")
        clear_run_directory(folder)
        self.assertEqual(left(outside), ["photo.jpg"])

    def test_leftovers_of_a_crash_go_and_a_live_run_stays(self):
        crashed, alive, starting = (fill(run_directory(self.root, str(uuid4()), n), age=3600) for n in (1, 2, 3))
        (alive / "lease").touch()  # by another agent that shares this folder
        probe = fill(self.root / "probe_abc", age=3600)
        self.assertEqual(clear_leftovers(self.root, keep=starting), 2)
        self.assertEqual((left(crashed), left(probe)), (["events.jsonl", "runtime.log"],) * 2)
        self.assertIn("dataset.jsonl", left(alive))
        self.assertIn("dataset.jsonl", left(starting))
        self.assertEqual(clear_leftovers(self.root, keep=starting), 0)  # nothing left to do, nothing to report

    def test_folders_the_agent_did_not_make_are_never_touched(self):
        for name in ("Documents/attempt_1", "holiday/photos", "12345678-abc/other", "12345678-abc/attempt_x", "12345678-abcd/attempt_1"):
            fill(self.root / name, age=99999)
        self.assertEqual(clear_leftovers(self.root), 0)
        self.assertEqual(len(list(self.root.rglob("dataset.jsonl"))), 5)

    def test_a_folder_that_does_not_exist_yet_is_fine(self):
        self.assertEqual(clear_leftovers(self.root / "later"), 0)


class AfterARun(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.agent = Agent(AgentConfig("ws://coordinator", "provider", "0x" + "11" * 32, "0x" + "22" * 32, self.root, mode="process"))
        self.agent.send = AsyncMock(return_value=True)
        self.job = str(uuid4())
        self.folder = run_directory(self.root, self.job, 1)

    def running(self, exit_code=None):
        fill(self.folder)
        (self.folder / "events.jsonl").write_text("")
        self.runner = self.agent.runner = Mock(workdir=self.folder)
        self.runner.poll.return_value = exit_code
        self.agent.job_id, self.agent.fencing_token = self.job, 1

    async def settled(self):
        await asyncio.wait_for(asyncio.gather(*self.agent._clearing), 5)
        self.assertEqual(left(self.folder), ["events.jsonl", "runtime.log"])

    async def test_a_finished_run(self):
        self.running(exit_code=0)
        await self.agent.follow_run(self.runner, self.job, 1)
        await self.settled()

    async def test_a_stopped_run_once_its_process_is_gone(self):
        self.running()
        with patch("ekido_agent.agent.asyncio.sleep", AsyncMock(side_effect=lambda _: setattr(self.runner.poll, "return_value", -9))):
            await self.agent.stop_run(1, "replaced")
            self.runner.kill.assert_called_once()
            await self.settled()

    async def test_a_run_whose_checkpoint_was_refused(self):
        self.running()
        self.runner.kill.side_effect = lambda: setattr(self.runner.poll, "return_value", -9)
        self.agent._follow_events = AsyncMock(return_value=False)
        await self.agent.follow_run(self.runner, self.job, 1)
        await self.settled()

    async def test_a_run_that_could_not_start(self):
        config = {"job_id": self.job, "fencing_token": 1, "attempt": 1, "spec": {"template": "llm-lora/v1", "dataset": {"sha256": "a" * 64, "bytes": 3}}}

        def download(digest, target, size):
            target.write_text("customer data")
            raise OSError("cut off")

        self.agent._download = download
        await self.agent.start_run(config)
        await asyncio.wait_for(asyncio.gather(*self.agent._clearing), 5)
        self.assertEqual(left(self.folder), [])
        self.assertIsNone(self.agent.runner)
        self.assertIsNone(self.agent._starting)


if __name__ == "__main__":
    unittest.main()
