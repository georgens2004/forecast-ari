import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.build_research_datasets import build_research_datasets


def main() -> None:
    print(build_research_datasets())


if __name__ == "__main__":
    main()
