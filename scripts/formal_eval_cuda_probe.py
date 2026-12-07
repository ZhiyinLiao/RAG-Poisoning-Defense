"""Compatibility entry for the Bouchet single-question diagnostic."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag_formal.__main__ import main

if __name__ == "__main__":
    main(["probe", *sys.argv[1:]])
