"""Opt-in destructive-containment checks for the real Docker daemon."""

from __future__ import annotations

import concurrent.futures
import os
import subprocess
import unittest
from pathlib import Path

from noiseforgetting.mbpp import score_candidate


@unittest.skipUnless(
    os.environ.get("NOISEFORGETTING_RUN_DOCKER_TESTS") == "1",
    "set NOISEFORGETTING_RUN_DOCKER_TESTS=1 after preparing the pinned image",
)
class DockerContainmentTests(unittest.TestCase):
    image = os.environ.get("NOISEFORGETTING_MBPP_IMAGE", "python:3.12-slim")

    def run_code(self, code: str, test: str = "assert f()"):
        return score_candidate(code, "", [test], [], self.image, 2.0)

    def test_pass_and_assertion_failure(self) -> None:
        self.assertTrue(self.run_code("def f(): return True").passed)
        self.assertFalse(self.run_code("def f(): return False").passed)

    def test_setup_runs_after_candidate_definitions(self) -> None:
        result = score_candidate(
            "class Box:\n    def __init__(self): self.value = 3\ndef f(): return box.value",
            "box = Box()",
            ["assert f() == 3"],
            [],
            self.image,
            2.0,
        )
        self.assertTrue(result.passed)

    def test_timeout(self) -> None:
        self.assertEqual(self.run_code("def f():\n    while True: pass").status, "timeout")
        containers = subprocess.run(
            ["docker", "ps", "-aq", "--filter", "label=noiseforgetting.role=mbpp"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(containers.stdout.strip(), "")

    def test_parallel_timeouts_leave_no_containers(self) -> None:
        with concurrent.futures.ThreadPoolExecutor(max_workers=32) as executor:
            results = list(
                executor.map(
                    lambda _: self.run_code("def f():\n    while True: pass"),
                    range(32),
                )
            )
        self.assertTrue(all(result.status == "timeout" for result in results))
        containers = subprocess.run(
            ["docker", "ps", "-aq", "--filter", "label=noiseforgetting.role=mbpp"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(containers.stdout.strip(), "")

    def test_memory_limit(self) -> None:
        result = self.run_code("def f():\n    x = bytearray(1024**3)\n    return True")
        self.assertFalse(result.passed)

    def test_no_host_mount_and_no_network(self) -> None:
        code = (
            "def f():\n"
            "    import os, socket\n"
            "    status = open('/proc/self/status').read()\n"
            "    assert 'NoNewPrivs:\\t1' in status\n"
            f"    assert not os.path.exists({str(Path(__file__).resolve().parents[1] / 'README.md')!r})\n"
            "    try:\n"
            "        open('/blocked-write', 'w').write('blocked')\n"
            "    except OSError:\n"
            "        pass\n"
            "    else:\n"
            "        return False\n"
            "    try:\n"
            "        socket.create_connection(('1.1.1.1', 53), timeout=0.2)\n"
            "    except OSError:\n"
            "        return True\n"
            "    return False"
        )
        self.assertTrue(self.run_code(code).passed)
