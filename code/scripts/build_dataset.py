import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.builder import build_canonical_epi_dataset
from src.utils.paths import FINAL_DIR, RAW_DIR


def main() -> None:
    input_path = RAW_DIR / "epi_weekly_2025_2019.xlsx"
    output_path = FINAL_DIR / "epi_weekly_canonical_long.csv"
    summary_path = FINAL_DIR / "epi_weekly_canonical_long.summary.json"
    build_canonical_epi_dataset(input_path, output_path, summary_path, data_version="v1")
    print(output_path)


if __name__ == "__main__":
    main()
