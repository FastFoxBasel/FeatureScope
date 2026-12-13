import shutil
import subprocess
from pathlib import Path

import pytest


def test_guided_tour_transition_waits_for_interstitial():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js not available to verify guided tour behavior")

    test_script = Path(__file__).with_name("guided-tour.test.js")
    subprocess.run([node, "--test", str(test_script)], check=True)
