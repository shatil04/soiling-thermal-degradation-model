"""
Typical meteorological year (TMY) ingestion and plane-of-array transposition.

Reads PVGIS CSV, EnergyPlus EPW and NSRDB CSV files, together with two
recovery paths for PVGIS data that has been re-saved by a spreadsheet
application or by a browser. Returns a common schema:

    ghi, dni, dhi [W/m2]   temp_air [C]   wind_speed [m/s]

compute_poa() transposes to a fixed-tilt plane using the Hay-Davies model.

Hourly wind speed is retained because the soiling-induced temperature rise
scales as 1/U with U = U0 + U1*v; holding wind constant overstates the effect.
"""

import io
import re
import numpy as np
import pandas as pd
import pvlib

# --------------------------------------------------------------------------
# shared record extractor for whitespace-damaged sources
# --------------------------------------------------------------------------
_TS = re.compile(r"(\d{8}:\d{4},)")
_REC = re.compile(r"^(\d{8}:\d{4})((?:,-?\d+(?:\.\d+)?){9})")
_COLS = ["ts", "T2m", "RH", "Gh", "Gbn", "Gdh", "IRh", "WS10m", "WD10m", "SP"]


def _records_from_text(text):
    """
    Pull PVGIS hourly records out of text whose whitespace may have been lost.

    A timestamp is the only token containing a colon, and it is exactly
    8 digits + ':' + 4 digits, so we split immediately BEFORE each timestamp.
    That is unambiguous even when the previous record's last value has been
    concatenated onto it:  "95310.020220121:1700" -> "95310.0" + "20220121:1700".

    A plain findall gets this wrong: the trailing float greedily swallows the
    following timestamp, silently dropping every second record (8760 -> 4380).
    """
    text = _TS.sub(r"\n\1", text)
    rows = []
    for line in text.split("\n"):
        m = _REC.match(line)
        if m:
            rows.append([m.group(1)] +
                        [float(x) for x in m.group(2).strip(",").split(",")])
    if not rows:
        raise ValueError("No PVGIS hourly records found.")
    d = pd.DataFrame(rows, columns=_COLS).drop_duplicates("ts")
    out = pd.DataFrame({
        "ghi": d["Gh"].values,
        "dni": d["Gbn"].clip(lower=0).values,
        "dhi": d["Gdh"].values,
        "temp_air": d["T2m"].values,
        "wind_speed": d["WS10m"].values,
    })
    out.index = pd.date_range("2023-01-01", periods=len(out), freq="h", tz="UTC")
    return out


# --------------------------------------------------------------------------
# per-format readers
# --------------------------------------------------------------------------
def _load_mangled_xlsx(path):
    import openpyxl
    wb = openpyxl.load_workbook(path, read_only=True)
    blob = []
    for ws in wb.worksheets:
        for row in ws.iter_rows(values_only=True):
            for v in row:
                if v is not None:
                    blob.append(str(v))
    return _records_from_text("".join(blob))


def _load_mhtml(path):
    import email
    import html as htmlmod
    msg = email.message_from_bytes(open(path, "rb").read())
    chunks = []
    for part in msg.walk():
        if part.get_content_type() in ("text/html", "text/plain"):
            pl = part.get_payload(decode=True)
            if pl:
                chunks.append(pl.decode("utf-8", "ignore"))
    text = htmlmod.unescape(re.sub(r"<[^>]+>", "", "".join(chunks)))
    return _records_from_text(re.sub(r"\s+", "", text))


def _load_pvgis(path):
    with open(path, "r", errors="ignore") as f:
        lines = f.readlines()
    start = next(i for i, l in enumerate(lines) if l.startswith("time(UTC)"))
    end = start + 1
    while end < len(lines) and lines[end].strip() and "," in lines[end]:
        end += 1
    df = pd.read_csv(io.StringIO("".join(lines[start:end])))
    df.columns = [c.strip() for c in df.columns]
    out = pd.DataFrame({
        "ghi": df["G(h)"].astype(float),
        "dni": df["Gb(n)"].astype(float).clip(lower=0),
        "dhi": df["Gd(h)"].astype(float),
        "temp_air": df["T2m"].astype(float),
        "wind_speed": df["WS10m"].astype(float),
    })
    out.index = pd.to_datetime(df["time(UTC)"], format="%Y%m%d:%H%M", utc=True)
    return out


def _load_epw(path):
    df = pd.read_csv(path, skiprows=8, header=None, low_memory=False)
    out = pd.DataFrame({
        "ghi": df[13].astype(float),
        "dni": df[14].astype(float),
        "dhi": df[15].astype(float),
        "temp_air": df[6].astype(float),
        "wind_speed": df[21].astype(float),
    })
    out.index = pd.to_datetime(
        dict(year=2023, month=df[1].astype(int), day=df[2].astype(int),
             hour=df[3].astype(int) - 1), utc=True)
    return out


def _load_nsrdb(path):
    df = pd.read_csv(path, skiprows=2)
    out = pd.DataFrame({
        "ghi": df["GHI"].astype(float),
        "dni": df["DNI"].astype(float),
        "dhi": df["DHI"].astype(float),
        "temp_air": df["Temperature"].astype(float),
        "wind_speed": df["Wind Speed"].astype(float),
    })
    out.index = pd.to_datetime(
        dict(year=2023, month=df["Month"], day=df["Day"],
             hour=df["Hour"], minute=df.get("Minute", 0)), utc=True)
    return out


_READERS = {"pvgis": _load_pvgis, "epw": _load_epw, "nsrdb": _load_nsrdb,
            "mangled_xlsx": _load_mangled_xlsx, "mhtml": _load_mhtml}


def _sniff(path):
    p = str(path).lower()
    if p.endswith((".xlsx", ".xlsm")):
        return "mangled_xlsx"
    if p.endswith((".mhtml", ".mht")):
        return "mhtml"
    with open(path, "r", errors="ignore") as f:
        head = f.read(4000)
    if head.startswith("LOCATION,"):
        return "epw"
    if "time(UTC)" in head or "T2m" in head:
        return "pvgis"
    if "Source,Location ID" in head or "NSRDB" in head.upper():
        return "nsrdb"
    raise ValueError("Unrecognised TMY format.")


def load_tmy(path):
    fmt = _sniff(path)
    df = _READERS[fmt](path)
    df = df[~df.index.duplicated()].sort_index()
    if len(df) not in (8760, 8784):
        print(f"  WARNING: {len(df)} rows (expected 8760) in {path}")
    df.attrs["format"] = fmt
    return df


# --------------------------------------------------------------------------
# transposition + validation
# --------------------------------------------------------------------------
def compute_poa(df, lat, lon, tilt=None, azimuth=None, albedo=0.25):
    tilt = abs(lat) if tilt is None else tilt
    azimuth = (180 if lat >= 0 else 0) if azimuth is None else azimuth
    loc = pvlib.location.Location(lat, lon)
    sp = loc.get_solarposition(df.index)
    poa = pvlib.irradiance.get_total_irradiance(
        surface_tilt=tilt, surface_azimuth=azimuth,
        solar_zenith=sp["apparent_zenith"], solar_azimuth=sp["azimuth"],
        dni=df["dni"], ghi=df["ghi"], dhi=df["dhi"], albedo=albedo,
        model="haydavies", dni_extra=pvlib.irradiance.get_extra_radiation(df.index),
    )["poa_global"]
    return np.nan_to_num(np.clip(poa.values, 0, 1400))


def site_arrays(path, lat, lon, tilt=None):
    df = load_tmy(path)
    return (compute_poa(df, lat, lon, tilt),
            df["temp_air"].values, df["wind_speed"].values)


SITES_LATLON = {"Riyadh": (24.71, 46.68), "Jodhpur": (26.24, 73.02),
                "Dhaka": (23.81, 90.41), "Seville": (37.39, -5.99)}
