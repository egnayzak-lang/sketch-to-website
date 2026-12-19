"""Convert one sketch without the app. Same thing as `python -m sketch2web.cli`."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from sketch2web.cli import main  # noqa: E402

if __name__ == "__main__":
    main()
