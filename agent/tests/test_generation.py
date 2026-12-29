"""Example generation (distill-gen/v1) through the agent: what it says it can do, and what it passes on."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from ekido_agent import agent as agent_module
from ekido_agent.agent import Agent, AgentConfig


class Generation(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.sent = []

    def agent(self, **changes):
        agent = Agent(AgentConfig(coordinator="ws://127.0.0.1:1", provider_id="p", wallet_key="0x" + "1" * 64, worker_key="0x" + "2" * 64,
                                  workdir=self.dir, mode="process", device="cpu", **changes))

        async def send(kind, payload=None, **fields):
            self.sent.append((kind, payload, fields))
            return True

        agent.send = send
        return agent

    async def forward(self, agent, event):
        return await agent.forward(SimpleNamespace(workdir=self.dir), event, "gen-1", 3)

    async def test_only_a_device_with_the_teacher_offers_it(self):
        for generate, expected in ((False, []), (True, ["distill-gen/v1"])):
            self.sent.clear()
            await self.agent(generate=generate).hello(None)
            self.assertEqual(self.sent[0][1]["workloads"], expected)

    async def test_progress_carries_the_saved_file(self):
        agent = self.agent()
        self.assertTrue(await self.forward(agent, {"kind": "gen.progress", "ts": 1, "step": 1, "total_steps": 3}))
        self.assertEqual(self.sent, [])  # nothing saved yet: skipped, and the run goes on
        (self.dir / "seed-progress.json").write_bytes('{"state":"कुछ"}\n'.encode())
        await self.forward(agent, {"kind": "gen.progress", "ts": 1, "step": 2, "total_steps": 3})
        self.assertEqual(self.sent, [("gen.progress", {"step": 2, "total_steps": 3, "progress": '{"state":"कुछ"}\n'}, {"job_id": "gen-1", "fencing_token": 3})])

    async def test_the_result_is_sent_as_the_exact_bytes(self):
        (self.dir / "generated.jsonl").write_bytes(b'{"label":"order","text":"a"}\n')
        (self.dir / "generation_report.json").write_text(json.dumps({"generated_rows": 1}))
        self.assertTrue(await self.forward(self.agent(), {"kind": "gen.ready", "ts": 1, "rows": 1}))
        self.assertEqual(self.sent[0][1], {"rows_jsonl": '{"label":"order","text":"a"}\n', "report": {"generated_rows": 1}})

    async def test_a_missing_or_huge_result_stops_the_run(self):
        self.assertFalse(await self.forward(self.agent(), {"kind": "gen.ready", "ts": 1, "rows": 1}))
        (self.dir / "generated.jsonl").write_bytes(b"x" * 100)
        (self.dir / "generation_report.json").write_text("{}")
        with mock.patch.object(agent_module, "MAX_GENERATION_BYTES", 50):
            self.assertFalse(await self.forward(self.agent(), {"kind": "gen.ready", "ts": 1, "rows": 1}))
        self.assertEqual(self.sent, [])

    async def test_it_starts_without_asking_for_a_job_key(self):
        agent = self.agent()
        job = "5f0c1a52-7c1e-4a86-9a65-0d6a3f1f2b11"  # as the Coordinator names them
        with mock.patch.object(agent_module.Runner, "start") as start, mock.patch.object(agent, "follow_run", mock.AsyncMock()):
            await agent.start_run({"job_id": job, "fencing_token": 1, "attempt": 1, "spec": {"template": "distill-gen/v1"}, "seeds_jsonl": "{}\n"})
            await agent.run_task
        self.assertEqual(self.sent, [])
        self.assertEqual(start.call_args.args[0]["seeds_jsonl"], "{}\n")


if __name__ == "__main__":
    unittest.main()
