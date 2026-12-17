"""Load and prepare the Natural Resources Canada fuel consumption ratings."""
from pathlib import Path

import pandas as pd

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"

TARGET = "co2_g_km"

# Features known at the design stage of a car (no fuel-consumption test needed)
SPEC_CATEGORICAL = ["make", "vehicle_class", "trans_type", "fuel_type"]
SPEC_NUMERIC = ["model_year", "engine_size_l", "cylinders", "gears"]

# Fuel-consumption measurements: CO2 is almost a direct function of them
CONSUMPTION = ["city_l_100km", "hwy_l_100km", "comb_l_100km"]

FUEL_TYPES = {"X": "Regular gasoline", "Z": "Premium gasoline", "D": "Diesel", "E": "Ethanol (E85)"}
TRANS_TYPES = {"A": "Automatic", "AM": "Automated manual", "AS": "Automatic with select shift",
               "AV": "Continuously variable", "M": "Manual"}

RENAME = {
    "Model year": "model_year",
    "Make": "make",
    "Model": "model",
    "Vehicle class": "vehicle_class",
    "Engine size (L)": "engine_size_l",
    "Cylinders": "cylinders",
    "Transmission": "transmission",
    "Fuel type": "fuel_type",
    "City (L/100 km)": "city_l_100km",
    "Highway (L/100 km)": "hwy_l_100km",
    "Combined (L/100 km)": "comb_l_100km",
    "CO2 emissions (g/km)": TARGET,
}


def load_raw(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Read every yearly CSV and stack them (files mix UTF-8 and Latin-1)."""
    frames = [pd.read_csv(f, encoding="latin-1") for f in sorted(raw_dir.glob("*.csv"))]
    if not frames:
        raise FileNotFoundError(f"No CSV files in {raw_dir}")
    return pd.concat(frames, ignore_index=True)


def split_transmission(code: str) -> tuple[str, int]:
    """'AS8' -> ('AS', 8); 'AV' (no gears, continuously variable) -> ('AV', 0)."""
    letters = code.rstrip("0123456789")
    digits = code[len(letters):]
    return letters, int(digits) if digits else 0


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Rename columns, derive transmission features, drop unusable rows."""
    df = df.rename(columns=RENAME)[list(RENAME.values())].copy()
    df["trans_type"], df["gears"] = zip(*df["transmission"].astype(str).map(split_transmission))
    # Natural gas (N) has a single car in 11k rows: not enough to learn from
    df = df[df["fuel_type"].isin(FUEL_TYPES)]
    df = df.drop_duplicates()
    return df.reset_index(drop=True)


def load_dataset() -> pd.DataFrame:
    return prepare(load_raw())


if __name__ == "__main__":
    data = load_dataset()
    print(data.shape)
    print(data.head())
