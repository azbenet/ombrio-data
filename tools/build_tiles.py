"""
Builds small air-quality tiles for the app from Copernicus Atmosphere Monitoring Service (CAMS)
forecasts (CC BY 4.0, "Generated using Copernicus Atmosphere Monitoring Service information").

  python build_tiles.py OUT_DIR            (needs ADS_API_KEY in the environment)
  python build_tiles.py OUT_DIR --local DIR (reuse global_single.zip, global_ml.zip, europe.zip)

Two sources:
  g/  CAMS global forecast, 0.4 degrees, every 3 h up to 120 h, 5x5-degree tiles
  e/  CAMS European ensemble, 0.1 degrees, every 3 h up to 96 h, 1x1-degree tiles

Tile file (gzip of):
  "AQT1", int64 run time (epoch s), u8 step hours, u8 steps, u8 pollutants, u8 rows, u8 cols,
  3 pad bytes, float32 first-row latitude, first-col longitude, row step, col step,
  then u8 codes [step][pollutant][row][col]: code = round(20*log2(1+c)), c in ug/m3, 255 = none.
Pollutants: PM2.5, PM10, O3, NO2, SO2; European tiles add 7 pollen types (grains/m3):
alder, birch, grass, hazel, mugwort, olive, ragweed. The app picks the nearest cell; no location leaves the
phone except the tile it asks for.
"""
import datetime as dt
import gzip
import json
import math
import os
import struct
import sys
import tempfile
import zipfile

import numpy as np
import xarray as xr

STEP_H = 3
POLLUTANTS = ["pm25", "pm10", "o3", "no2", "so2"]
# European tiles also carry pollen (grains/m3), after the pollutants, in this order.
POLLEN = ["alder", "birch", "grass", "hazel", "mugwort", "olive", "ragweed"]
ADS_URL = "https://ads.atmosphere.copernicus.eu/api"


def log(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------- download

def retrieve(client, dataset, request, target):
    log("request", dataset, json.dumps(request)[:300])
    client.retrieve(dataset, request).download(target)
    log("saved", target, os.path.getsize(target))


def download(work, date):
    import cdsapi
    c = cdsapi.Client(url=ADS_URL, key=os.environ["ADS_API_KEY"], quiet=True)
    day = date.strftime("%Y-%m-%d")
    common = {"date": [f"{day}/{day}"], "time": ["00:00"], "type": ["forecast"], "data_format": "netcdf_zip"}
    g_steps = [str(h) for h in range(0, 121, STEP_H)]
    e_steps = [str(h) for h in range(0, 97, STEP_H)]
    retrieve(c, "cams-global-atmospheric-composition-forecasts", dict(common,
        variable=["particulate_matter_2.5um", "particulate_matter_10um", "surface_pressure", "2m_temperature"],
        leadtime_hour=g_steps), f"{work}/global_single.zip")
    retrieve(c, "cams-global-atmospheric-composition-forecasts", dict(common,
        variable=["ozone", "nitrogen_dioxide", "sulphur_dioxide"], model_level=["137"],
        leadtime_hour=g_steps), f"{work}/global_ml.zip")
    retrieve(c, "cams-europe-air-quality-forecasts", dict(common,
        variable=["particulate_matter_2.5um", "particulate_matter_10um", "ozone", "nitrogen_dioxide", "sulphur_dioxide"]
        + [p + "_pollen" for p in POLLEN],
        model=["ensemble"], level=["0"], leadtime_hour=e_steps), f"{work}/europe.zip")


# ---------------------------------------------------------------- reading

def open_zip(path):
    """Merges every NetCDF file in a zip (or a plain NetCDF file) into one dataset."""
    d = tempfile.mkdtemp()
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            z.extractall(d)
            files = [os.path.join(d, n) for n in z.namelist() if n.endswith(".nc")]
    else:
        files = [path]
    parts = [xr.open_dataset(f) for f in files]
    for p in parts:
        log("file", p)
    return xr.merge(parts, compat="override", join="outer")


def find(ds, *keys):
    """The data variable whose name or long name contains one of the keys."""
    for k in keys:
        for name, v in ds.data_vars.items():
            text = (name + " " + str(v.attrs.get("long_name", "")) + " " + str(v.attrs.get("standard_name", ""))).lower()
            if k.lower() in text:
                return v
    raise KeyError(f"none of {keys} in {list(ds.data_vars)}")


def as_grid(v):
    """(time, lat, lon) float array with lat ascending and lon in [-180, 180)."""
    lat_name = next(n for n in v.dims if "lat" in n)
    lon_name = next(n for n in v.dims if "lon" in n)
    other = [n for n in v.dims if n not in (lat_name, lon_name)]
    for n in other:
        if v.sizes[n] == 1:
            v = v.isel({n: 0})
    other = [n for n in v.dims if n not in (lat_name, lon_name)]
    if len(other) != 1:
        raise ValueError(f"unexpected dims {v.dims}")
    v = v.transpose(other[0], lat_name, lon_name)
    lon = v[lon_name].values.astype(float)
    lon = np.where(lon >= 180, lon - 360, lon)
    order = np.argsort(lon)
    v = v.isel({lon_name: order})
    lat = v[lat_name].values.astype(float)
    if lat[0] > lat[-1]:
        v = v.isel({lat_name: slice(None, None, -1)})
        lat = lat[::-1]
    return v.values.astype(np.float32), lat, lon[order]


# ---------------------------------------------------------------- tiles

def encode(c):
    q = np.round(20 * np.log2(1 + np.clip(c, 0, None)))
    q = np.where(np.isfinite(c), np.clip(q, 0, 254), 255)
    return q.astype(np.uint8)


def write_tiles(out, kind, size, run, fields, lat, lon):
    """fields: (steps, pollutants, lat, lon) in ug/m3."""
    steps = fields.shape[0]
    codes = encode(fields)
    tlat = np.floor(lat / size).astype(int)
    tlon = np.floor(lon / size).astype(int)
    written = 0
    for a in np.unique(tlat):
        rows = np.where(tlat == a)[0]
        for b in np.unique(tlon):
            cols = np.where(tlon == b)[0]
            block = codes[:, :, rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
            if (block == 255).all():
                continue
            dlat = float(lat[1] - lat[0])
            dlon = float(lon[1] - lon[0])
            head = b"AQT1" + struct.pack("<qBBBBB3x4f", run, STEP_H, steps, fields.shape[1], len(rows), len(cols),
                                         float(lat[rows[0]]), float(lon[cols[0]]), dlat, dlon)
            path = os.path.join(out, kind, str(a * size), f"{b * size}.gz")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as f:
                f.write(gzip.compress(head + np.ascontiguousarray(block).tobytes(), 9, mtime=0))
            written += 1
    log(kind, "tiles", written)
    return written


def global_fields(work):
    s = open_zip(f"{work}/global_single.zip")
    m = open_zip(f"{work}/global_ml.zip")
    pm25, lat, lon = as_grid(find(s, "pm2p5", "2.5"))
    pm10, _, _ = as_grid(find(s, "pm10", "10 um", "10um"))
    sp, _, _ = as_grid(find(s, "sp", "surface pressure"))
    t2, _, _ = as_grid(find(s, "t2m", "2 metre temperature", "temperature"))
    rho = sp / (287.05 * t2)  # kg/m3 near the ground
    o3, _, _ = as_grid(find(m, "go3", "ozone"))
    no2, _, _ = as_grid(find(m, "no2", "nitrogen dioxide"))
    so2, _, _ = as_grid(find(m, "so2", "sulphur dioxide"))
    f = np.stack([pm25 * 1e9, pm10 * 1e9, o3 * rho * 1e9, no2 * rho * 1e9, so2 * rho * 1e9], axis=1)
    return f, lat, lon


def europe_fields(work):
    e = open_zip(f"{work}/europe.zip")
    pm25, lat, lon = as_grid(find(e, "pm2p5", "pm2.5", "2.5"))
    pm10, _, _ = as_grid(find(e, "pm10"))
    o3, _, _ = as_grid(find(e, "o3", "ozone"))
    no2, _, _ = as_grid(find(e, "no2", "nitrogen dioxide"))
    so2, _, _ = as_grid(find(e, "so2", "sulphur dioxide"))
    # CAMS short names: apg = alder pollen grains, bpg birch, gpg grass, hpg hazel, mpg mugwort, opg olive, rwpg ragweed.
    codes = {"alder": "apg", "birch": "bpg", "grass": "gpg", "hazel": "hpg", "mugwort": "mpg", "olive": "opg", "ragweed": "rwpg"}
    pollen = [as_grid(find(e, codes[p] + "_conc", p + " pollen"))[0] for p in POLLEN]
    return np.stack([pm25, pm10, o3, no2, so2] + pollen, axis=1), lat, lon


def summary(name, f):
    for i, p in enumerate((POLLUTANTS + POLLEN)[:f.shape[1]]):
        v = f[0, i]
        log(name, p, "min %.1f median %.1f max %.1f ug/m3" % (np.nanmin(v), np.nanmedian(v), np.nanmax(v)))


def main():
    out = sys.argv[1]
    local = sys.argv[3] if len(sys.argv) > 3 and sys.argv[2] == "--local" else None
    work = local or tempfile.mkdtemp()
    now = dt.datetime.now(dt.timezone.utc)
    # Today's 00 UTC run is usually published by about 10 UTC; before that use yesterday's.
    date = (now if now.hour >= 11 else now - dt.timedelta(days=1)).date()
    if not local:
        download(work, date)
    run = int(dt.datetime(date.year, date.month, date.day, tzinfo=dt.timezone.utc).timestamp())
    g, glat, glon = global_fields(work)
    summary("global", g)
    e, elat, elon = europe_fields(work)
    summary("europe", e)
    n = write_tiles(out, "g", 5, run, g, glat, glon) + write_tiles(out, "e", 1, run, e, elat, elon)
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump({"run": run, "runIso": date.isoformat() + "T00:00Z", "tiles": n,
                   "credit": "Generated using Copernicus Atmosphere Monitoring Service information %d" % date.year}, f)
    with open(os.path.join(out, "index.html"), "w") as f:
        f.write("<!doctype html><title>Ombrio air quality data</title><p>Air quality tiles for the Ombrio app. "
                "Generated using Copernicus Atmosphere Monitoring Service information %d (CC BY 4.0). "
                "Neither the European Commission nor ECMWF is responsible for any use of this information.</p>" % date.year)
        f.write("<p>Run: %s</p>" % (date.isoformat() + " 00 UTC"))
    with open(os.path.join(out, ".nojekyll"), "w") as f:
        f.write("")
    log("done", n, "tiles")


if __name__ == "__main__":
    main()
