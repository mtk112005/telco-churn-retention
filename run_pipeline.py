"""Run every stage end to end: survival -> classifier -> uplift -> policy."""
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
warnings.filterwarnings("ignore")

from retention import classifier, policy, survival, uplift  # noqa: E402

if __name__ == "__main__":
    for stage in (survival, classifier, uplift, policy):
        t = time.time()
        stage.run()
        print(f"  done in {time.time() - t:.0f}s\n")
