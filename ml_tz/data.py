"""Download each dataset once, check it is the expected file, and tidy it for the lessons."""

import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = "https://raw.githubusercontent.com/"

# name: (web address pinned to one version, checksum)
SOURCES = {
    "crop_prices.csv": (
        RAW + "EiA2030-ex-ante/Tanzania-Price-Data/dbeeb4c987021bd90343b019193c5b108d002b5c"
        "/Data/Tanzania_Price_Data_AllCrops_with_Coordinates4.csv",
        "970e6d2f608f900350543b4b090856b7b64e7240f92bf06e78a42d66a9758a91"),
    "tourism.csv": (
        RAW + "willywairagu/Kenya-Hack---Tanzania-Tourism-Prediction-Challenge"
        "/0851d2639d1c7c3a180369bbf7179a3bdc8c9aa0/Train.csv",
        "97068704735b6b397c18deb86002c600cadf98ce09f40b3f99f3b7163f5fdb0d"),
    "pumps_values.csv": (
        RAW + "Haha89/Pump-it-Up/a11ebb54a69c0a94a38e7b80938fd17ebdd17426/data/train_values.csv",
        "d8ebe40f49fe749a851c8ea28601115cd92442f7b20025fbc33881595ae75f5d"),
    "pumps_labels.csv": (
        RAW + "Haha89/Pump-it-Up/a11ebb54a69c0a94a38e7b80938fd17ebdd17426/data/train_labels.csv",
        "ae9b4f893e8e89df3a2187d38cade75c61dfb1d1e156ecd7615fee14fdbe0a24"),
    "bank_accounts.csv": (
        RAW + "UDSM-AI/Bank-account-access-prediction/5a7f4760e3c00d3d8e0ead32c6d02c1b1f14a8a8"
        "/Training/Train.csv",
        "05c0e0801e85eaccd1457012a2af155da77d1ebb3c48371949faea231741ed34"),
    "bank_calls.csv": (
        RAW + "madmashup/targeted-marketing-predictive-engine"
        "/03d9b64a223c924aef11d045a1767c08fc071603/banking.csv",
        "555f0e9a89a07616c0c123500b8be17cc97818057a7db9826860f77df8d33bbf"),
    "seismic.csv": (
        RAW + "datasets/seismic-bumps/d52cbe0475e85606d3360332fc5ccd7b384bdecd"
        "/data/seismic-bumps.csv",
        "e41de6a3c2039ce5a50d081143bd573581f2b4c053a49e665145f5c16c1d1d7a"),
    "machines.csv": (
        RAW + "lingchenlijing/AI4I-2020-Predictive-Maintenance-Dataset"
        "/f1f51a553efffeada03684e23c7e7d2fb10f22b8/data/ai4i2020.csv",
        "59db4f1d9c34c58136d89e5a006ec190dcea19e9dbea74f6b3b0c6f22a44d183"),
    "drill_core.csv": (
        RAW + "markdlindsay/drilling/ed1db75649126c8d99a91344206c3b813e3eabad"
        "/data-raw/FiveYamarnaHoles_withID.csv",
        "fdf513b2316a33e50f9163eabcb7435688f2f97af2d2ab60d3b8fa38dd8713a0"),
    "gold.csv": (
        RAW + "datasets/gold-prices/bbb4a989923bdc37ac744624f05bc87322331ec9/data/monthly.csv",
        "0b66dff5a23699571989e278d27f26fadaf885c4aa869aae67acd94cc85228ba"),
    "crop_needs.csv": (
        RAW + "Gladiator07/Harvestify/aac427c1dc6adbadd4d8f16e77e74d6e323d39a1"
        "/Data-processed/crop_recommendation.csv",
        "808e1d84a544647f1ab2fdae04f434b1842692d6be09eee18a5c2d43eb78d77c"),
    "swahili_news_train.tsv": (
        RAW + "masakhane-io/masakhane-news/819be052e79e0a600e0ed4a7356594681cb5c4f3"
        "/data/swa/train.tsv",
        "90f6400a91164f734a37157acb2b3a3f06addd0ba818cb508cb74f4f926e5032"),
    "swahili_news_test.tsv": (
        RAW + "masakhane-io/masakhane-news/819be052e79e0a600e0ed4a7356594681cb5c4f3"
        "/data/swa/test.tsv",
        "6d7e076f2fb53e46c7b2ed855fd77aa5e3351435e2bddafcd07cceeceada61aa"),
}


def fetch(name: str) -> Path:
    """Return the local path of a dataset, downloading it the first time."""
    url, checksum = SOURCES[name]
    path = ROOT / "data" / name
    if not path.exists():
        print(f"Downloading {name} ...")
        with urllib.request.urlopen(url, timeout=180) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != checksum:
            raise RuntimeError(f"{name} does not match the expected checksum.")
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(content)
    return path


CROPS = ["maize", "rice", "sorghum", "bulrush_millet", "finger_millet", "wheat", "beans", "potatoes"]


def crop_prices() -> pd.DataFrame:
    """Wholesale prices per market and day, in TZS per 100 kg (middle of min and max)."""
    raw = pd.read_csv(fetch("crop_prices.csv"))
    prices = raw[["Region", "Market", "Latitude", "Longitude"]].copy()
    prices.columns = ["region", "market", "latitude", "longitude"]
    # The file spells two different markets "Majengo" and "majengo".
    prices["market"] = prices["market"].replace({"majengo": "Majengo (2)"})
    prices.insert(0, "date", pd.to_datetime(raw["Date"], format="%m/%d/%Y"))
    names = ["Maize", "Rice", "Sorghum", "Bulrush.Millet", "Finger.Millet", "Wheat", "Beans",
             "Irish.Potatoes"]
    for crop, name in zip(CROPS, names):
        ends = [pd.to_numeric(raw[f"{name}..{end}.price."].astype(str).str.replace(",", ""),
                              errors="coerce") for end in ("min", "max")]
        prices[crop] = pd.concat(ends, axis=1).mean(axis=1, skipna=False)
    return prices.drop_duplicates(["market", "date"]).sort_values(["market", "date"], ignore_index=True)


PACKAGE = ["international_transport", "accommodation", "food", "local_transport", "sightseeing",
           "guide", "insurance"]


def tourism() -> pd.DataFrame:
    """One row per group of visitors in the tourism survey. Spending is in TZS."""
    visits = pd.read_csv(fetch("tourism.csv")).drop(columns="ID")
    old = ["package_transport_int", "package_accomodation", "package_food", "package_transport_tz",
           "package_sightseeing", "package_guided_tour", "package_insurance"]
    visits = visits.rename(columns=dict(zip(old, PACKAGE)))
    visits[PACKAGE] = visits[PACKAGE] == "Yes"
    visits["people"] = visits.pop("total_female").fillna(0) + visits.pop("total_male").fillna(0)
    visits["nights"] = visits["night_mainland"] + visits["night_zanzibar"]
    visits["travel_with"] = visits["travel_with"].fillna("Not stated")
    visits["main_activity"] = visits["main_activity"].str.capitalize()
    return visits


def water_pumps() -> pd.DataFrame:
    """Rural water points, with `status` as recorded by the inspector."""
    pumps = pd.read_csv(fetch("pumps_values.csv"), low_memory=False)
    labels = pd.read_csv(fetch("pumps_labels.csv"))
    pumps = pumps.merge(labels, on="id", validate="one_to_one")
    pumps = pumps.rename(columns={"status_group": "status"})
    # Zeros here mean "not recorded".
    for column in ["longitude", "construction_year", "population", "gps_height"]:
        pumps[column] = pumps[column].where(pumps[column] != 0).astype(float)
    pumps["year_recorded"] = pd.to_datetime(pumps["date_recorded"]).dt.year
    pumps["age"] = (pumps["year_recorded"] - pumps["construction_year"]).clip(lower=0)
    return pumps


def bank_accounts() -> pd.DataFrame:
    """The Tanzanian part of the financial inclusion survey (2017)."""
    survey = pd.read_csv(fetch("bank_accounts.csv"))
    survey = survey[survey["country"] == "Tanzania"].drop(columns=["country", "year", "uniqueid"])
    survey["bank_account"] = survey["bank_account"] == "Yes"
    return survey.reset_index(drop=True)


def bank_calls() -> pd.DataFrame:
    """Phone calls a bank made to offer a savings product. `y` is 1 if the person said yes."""
    calls = pd.read_csv(fetch("bank_calls.csv"))
    # The length of a call is only known after it ends, so it can't be used to choose who to call.
    return calls.drop(columns="duration").rename(columns={"y": "said_yes"})


def seismic() -> pd.DataFrame:
    """One row per 8-hour shift in a coal mine. `danger` means a strong tremor in the next shift."""
    return pd.read_csv(fetch("seismic.csv")).rename(columns={"class": "danger"})


MACHINE_SENSORS = ["air_temp", "process_temp", "speed_rpm", "torque_nm", "tool_wear_min"]


def machines() -> pd.DataFrame:
    """Machine sensor readings, and whether the machine failed."""
    raw = pd.read_csv(fetch("machines.csv"))
    columns = ["Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]",
               "Torque [Nm]", "Tool wear [min]"]
    machines = raw[columns].set_axis(MACHINE_SENSORS, axis=1)
    machines["grade"] = raw["Type"]
    machines["failed"] = raw["Machine failure"] == 1
    return machines


def drill_core() -> pd.DataFrame:
    """Rock samples from five gold exploration drill holes."""
    core = pd.read_csv(fetch("drill_core.csv"), low_memory=False)
    return core[core["Hole"] != "DELETE_ROW"].reset_index(drop=True)


def gold() -> pd.Series:
    """Average gold price per month since 1990, in US dollars per ounce."""
    table = pd.read_csv(fetch("gold.csv"))
    dates = pd.to_datetime(table["Date"], format="%Y-%m")
    return pd.Series(table["Price"].to_numpy(float), index=dates, name="gold")["1990":]


SOIL = ["nitrogen", "phosphorus", "potassium", "temperature", "humidity", "ph", "rainfall"]


def crop_needs() -> pd.DataFrame:
    """Soil and weather that suited each of 22 crops."""
    return pd.read_csv(fetch("crop_needs.csv")).set_axis([*SOIL, "crop"], axis=1)


def swahili_news() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Swahili news articles as (training, test) tables."""
    return tuple(pd.read_csv(fetch(f"swahili_news_{part}.tsv"), sep="\t") for part in ("train", "test"))


def shop_orders() -> pd.DataFrame:
    """A year of orders from an online gift shop. One row per product in an order."""
    orders = pd.read_csv(ROOT / "datasets" / "online_retail_orders.csv.gz", parse_dates=["time"])
    names = pd.read_csv(ROOT / "datasets" / "online_retail_products.csv")
    names["name"] = names["name"].str.capitalize()
    orders = orders.merge(names, on="product")
    orders["spent"] = orders["quantity"] * orders["price"]
    return orders


def mobile_money(n: int = 20_000, fraud_share: float = 0.01, seed: int = 0) -> pd.DataFrame:
    """SIMULATED mobile money transfers. Real fraud records are private, so these are made up.

    Fraud looks like the well-known "account takeover": late at night, to a new contact,
    emptying most of the balance. Some honest customers do each of those things too.
    """
    rng = np.random.default_rng(seed)
    fraud = rng.random(n) < fraud_share
    balance = rng.lognormal(11.5, 1.0, n)
    share = np.where(fraud, rng.beta(6, 2, n), rng.beta(1.2, 4, n))
    hour = np.where(fraud, rng.normal(25, 3, n), rng.normal(14, 4, n)) % 24
    new_contact = rng.random(n) < np.where(fraud, 0.85, 0.15)
    sent_today = rng.poisson(np.where(fraud, 3.0, 0.8))
    return pd.DataFrame({"amount": (balance * share).round(-2), "balance": balance.round(-2),
                         "share_of_balance": share, "hour": hour, "new_contact": new_contact,
                         "already_sent_today": sent_today, "fraud": fraud})
