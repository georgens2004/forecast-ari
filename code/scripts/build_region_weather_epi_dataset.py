import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.region_weather_merge import build_and_save_federal_district_weather_epi_dataset
from src.utils.paths import FINAL_DIR, PROCESSED_DIR, RAW_DIR


def main() -> None:
    summary = build_and_save_federal_district_weather_epi_dataset(
        epi_path=RAW_DIR / "epi_weekly_2025_2019.xlsx",
        weather_path=PROCESSED_DIR / "regions_weekly_weather_2015_2019.csv",
        output_epi_path=FINAL_DIR / "federal_districts_weekly_epi_2015_2019_en.csv",
        output_weather_path=FINAL_DIR / "federal_districts_weekly_weather_2015_2019.csv",
        output_merged_path=FINAL_DIR / "federal_districts_weekly_weather_epi_2015_2019.csv",
        summary_path=FINAL_DIR / "federal_districts_weekly_weather_epi_2015_2019.summary.json",
    )
    print(summary)


if __name__ == "__main__":
    main()
