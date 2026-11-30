"""EfficientFuse entry point: `python main.py <command>` (see `python main.py --help`)."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))  # works without `pip install -e .`

from efficientfuse.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main(root=ROOT))
