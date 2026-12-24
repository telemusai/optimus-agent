import unittest
from unittest.mock import AsyncMock, patch

import rlm


class RlmSubagentFastTest(unittest.IsolatedAsyncioTestCase):
    async def test_fast_requests_only_change_child_service_tier(self) -> None:
        model = "openai-codex/gpt-6.3-astra"
        options = {"model": model, "thinking": "high"}
        handle = {"rlm_child_id": "child", "name": "review", "session_dir": "/tmp/review", "model": model}
        with patch.object(rlm, "host_request", new_callable=AsyncMock, return_value=handle) as host:
            for extra, wire in (({"fast": True}, {"serviceTier": "priority"}),
                                ({"fast": False}, {"serviceTier": "default"}), ({}, {})):
                with self.subTest(extra=extra):
                    await rlm.rlm("review", **options, **extra)
                    host.assert_awaited_with("rlm.run", {"prompt": "review", "kwargs": {**options, **wire}})

    async def test_invalid_fast_fails_before_admission(self) -> None:
        with patch.object(rlm, "host_request", new_callable=AsyncMock) as host:
            for invalid in (None, 0, 1, "false", "priority"):
                with self.subTest(invalid=invalid), self.assertRaisesRegex(TypeError, "fast must be bool"):
                    await rlm.run("review", fast=invalid)
            host.assert_not_awaited()

    async def test_wire_tier_is_not_a_public_option(self) -> None:
        with patch.object(rlm, "host_request", new_callable=AsyncMock) as host:
            for extra in ({}, {"fast": False}):
                with self.subTest(extra=extra), self.assertRaisesRegex(TypeError, "serviceTier"):
                    await rlm.run("review", serviceTier="priority", **extra)
            host.assert_not_awaited()
