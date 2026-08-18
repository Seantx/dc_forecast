"""
social_features_to_raster.py
================================================================================
Convert the social-resistance feature families (Civic/organizing capacity,
Proximity/amenity conflict, Political/environmental attitudes) into model-ready
GeoTIFF rasters, all byte-aligned to the project's canonical reference grid.

Design decisions carried over from the existing pipeline
--------------------------------------------------------
* All output transforms are DERIVED from a single canonical reference raster,
  guaranteeing byte-for-byte alignment across every layer.
* Canonical grid is EPSG:4326 @ 0.01 deg. Distance-based features are computed
  in EPSG:5070 (Albers equal-area) and then warped back to the 4326 grid --
  distances in degrees are meaningless.
* Continuous features are resampled BILINEAR; presence/label rasters use nearest.
* GeoTIFFs are written to a local /tmp path first, then copied to the Volume.
  FUSE-mounted object storage does not support the random-access seeks rasterio
  needs while building a file.
* "Absence != permissive": a cell with no source coverage is written as NODATA,
  never silently zero-filled.

Expected files in SOURCE_DIR (download these manually; the script reads them)
----------------------------------------------------------------------------
  Proximity:
    hifld_public_schools.geojson     HIFLD public + private school points
    padus_protected_areas.gpkg       USGS PAD-US (set PADUS_LAYER below)
    nrhp_points.geojson              National Register of Historic Places points
    tl_2020_us_uac20.shp             TIGER 2020 Urban Areas (residential proxy)
    viirs_ntl_annual.tif             VIIRS annual nighttime-lights composite
  Political:
    countypres_2000-2020.csv         MIT Election Lab county presidential returns
    YCOM_county.csv                  Yale Climate Opinion Maps, county level

Civic capacity (ACS) and TIGER geometries (tracts, counties) are pulled
programmatically -- ACS via the Census API (cached to SOURCE_DIR as parquet),
geometries via pygris. Any source that is missing is logged and SKIPPED rather
than crashing the run.

Required outbound network (whitelist in your Databricks egress if restricted):
  api.census.gov, www2.census.gov  (ACS + TIGER via pygris)

Python deps: rasterio geopandas pandas numpy scipy shapely pyproj requests
             scikit-learn pygris
================================================================================
"""

import os
import sys
import shutil
import logging
!pip install rasterio geopandas pandas numpy scipy shapely pyproj requests scikit-learn pygris
import numpy as np
import pandas as pd
import geopandas as gpd
import requests

import rasterio
from rasterio.features import rasterize
from rasterio.warp import calculate_default_transform, reproject, Resampling
from scipy.ndimage import distance_transform_edt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# ------------------------------------------------------------------ CONFIG ----
SOURCE_DIR = "/Volumes/csom_dbw_msba_6511_001_xcel_energy/default/social_data_source"
OUTPUT_DIR = "/Volumes/csom_dbw_msba_6511_001_xcel_energy/default/transformed_data_social_features"
LOCAL_TMP  = "/tmp/social_features"

# >>> SET THIS to your canonical reference raster (the grid every other model
# >>> layer is already aligned to -- e.g. your propensity or label raster).
REFERENCE_RASTER = os.path.join(OUTPUT_DIR, "reference_grid.tif")

EQUAL_AREA_CRS = "EPSG:5070"          # for distance computations only
NODATA = np.float32(-9999.0)
ACS_YEAR = 2023                        # latest stable ACS 5-yr; bump as released

# Dev convenience: run CO + MN only first, then flip to the full extent.
USE_DEV_SUBSET = True
DEV_STATES  = ["08", "27"]             # CO, MN
CONUS_STATES = [
    "01","04","05","06","08","09","10","11","12","13","16","17","18","19","20",
    "21","22","23","24","25","26","27","28","29","30","31","32","33","34","35",
    "36","37","38","39","40","41","42","44","45","46","47","48","49","50","51",
    "53","54","55","56",
]
STATE_FIPS = DEV_STATES if USE_DEV_SUBSET else CONUS_STATES

# Source filenames (edit if yours differ)
HIFLD_SCHOOLS    = "hifld_public_schools.geojson"
PADUS_FILE       = "padus_protected_areas.gpkg"
PADUS_LAYER      = None                # e.g. "PADUS4_0Combined_Proclamation_Marine"
NRHP_FILE        = "nrhp_points.geojson"
URBAN_AREAS_FILE = "tl_2020_us_uac20.shp"
VIIRS_FILE       = "viirs_ntl_annual.tif"
MEDSL_FILE       = "countypres_2000-2020.csv"
MEDSL_YEAR       = 2020
YCOM_FILE        = "YCOM_county.csv"
YCOM_VAR         = "worried"           # Yale variable to rasterize (e.g. worried, regulate)

CENSUS_API_KEY = os.environ.get("CENSUS_API_KEY")  # optional but recommended

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
log = logging.getLogger("social_features")


# ------------------------------------------------------------- REFERENCE ------
class RefGrid:
    """Canonical grid spec; every output inherits this transform/shape/CRS."""
    def __init__(self, path):
        with rasterio.open(path) as src:
            self.crs = src.crs
            self.transform = src.transform
            self.width = src.width
            self.height = src.height
            self.bounds = src.bounds
        if self.crs is None or self.crs.to_epsg() != 4326:
            log.warning("Reference CRS is %s, expected EPSG:4326.", self.crs)
        log.info("Reference grid: %d x %d @ %s", self.width, self.height, self.crs)

    def base_profile(self):
        return dict(
            driver="GTiff", dtype="float32", count=1, nodata=float(NODATA),
            crs=self.crs, transform=self.transform,
            width=self.width, height=self.height,
            compress="lzw", tiled=True, blockxsize=256, blockysize=256,
        )


def save_aligned(array, name, ref):
    """Write float32 raster to /tmp (needs seeks), then copy to the Volume."""
    os.makedirs(LOCAL_TMP, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    tmp_path = os.path.join(LOCAL_TMP, name)
    out_path = os.path.join(OUTPUT_DIR, name)
    arr = np.ascontiguousarray(array.astype("float32"))
    with rasterio.open(tmp_path, "w", **ref.base_profile()) as dst:
        dst.write(arr, 1)
    shutil.copy(tmp_path, out_path)
    valid = np.isfinite(arr) & (arr != float(NODATA))
    log.info("wrote %-32s  valid=%.1f%%  min=%.3g max=%.3g",
             name, 100 * valid.mean(),
             np.nanmin(arr[valid]) if valid.any() else np.nan,
             np.nanmax(arr[valid]) if valid.any() else np.nan)


# ----------------------------------------------------------- RASTER HELPERS ---
def rasterize_polygon_value(gdf, value_col, ref):
    """Burn a polygon attribute onto the reference grid (per-cell polygon value).

    Target cells (~0.01 deg) are finer than the source polygons (tracts /
    counties), so per-cell assignment is the correct move -- true areal
    weighting only matters when aggregating UP to coarser cells.
    """
    g = gdf.to_crs(ref.crs)
    g = g[g[value_col].notna() & g.geometry.notna() & ~g.geometry.is_empty]
    if g.empty:
        return None
    shapes = ((geom, float(val)) for geom, val in zip(g.geometry, g[value_col]))
    out = rasterize(
        shapes=shapes, out_shape=(ref.height, ref.width),
        transform=ref.transform, fill=float(NODATA),
        all_touched=False, dtype="float32",
    )
    return out


def distance_km_to(gdf, ref):
    """Distance (km) from every reference cell to the nearest feature.

    Presence is burned on an EPSG:5070 working grid, EDT is run there so the
    metric is honest, then the surface is warped back to the 4326 reference grid.
    """
    g = gdf.to_crs(EQUAL_AREA_CRS)
    g = g[g.geometry.notna() & ~g.geometry.is_empty]
    if g.empty:
        return None

    dst_transform, w_w, w_h = calculate_default_transform(
        ref.crs, EQUAL_AREA_CRS, ref.width, ref.height, *ref.bounds
    )
    presence = rasterize(
        shapes=((geom, 1) for geom in g.geometry),
        out_shape=(w_h, w_w), transform=dst_transform,
        fill=0, all_touched=True, dtype="uint8",
    )
    if presence.max() == 0:
        return None

    pixel_m = abs(dst_transform.a)
    dist_km = distance_transform_edt(presence == 0).astype("float32") * pixel_m / 1000.0

    out = np.full((ref.height, ref.width), float(NODATA), dtype="float32")
    reproject(
        source=dist_km, destination=out,
        src_transform=dst_transform, src_crs=EQUAL_AREA_CRS,
        dst_transform=ref.transform, dst_crs=ref.crs,
        resampling=Resampling.bilinear,
    )
    return out


def resample_continuous(src_path, ref):
    """Warp a continuous source raster onto the reference grid (bilinear)."""
    out = np.full((ref.height, ref.width), float(NODATA), dtype="float32")
    with rasterio.open(src_path) as src:
        band = src.read(1).astype("float32")
        if src.nodata is not None:
            band[band == src.nodata] = np.nan
        reproject(
            source=band, destination=out,
            src_transform=src.transform, src_crs=src.crs,
            dst_transform=ref.transform, dst_crs=ref.crs,
            src_nodata=np.nan, dst_nodata=float(NODATA),
            resampling=Resampling.bilinear,
        )
    return out


def read_vector(path, ref, to_4326=True):
    """Read a vector source clipped to the reference footprint. Missing -> None."""
    if not os.path.exists(path):
        log.warning("missing source, skipping: %s", path)
        return None
    try:  # fast path: let the driver spatial-filter on read
        gdf = gpd.read_file(path, bbox=tuple(ref.bounds))
    except Exception:
        gdf = gpd.read_file(path)
    if gdf.crs is None:
        log.warning("%s has no CRS; assuming EPSG:4326", os.path.basename(path))
        gdf = gdf.set_crs("EPSG:4326")
    if to_4326:
        gdf = gdf.to_crs("EPSG:4326")
    # final clip so bbox-unaware drivers are still bounded
    b = ref.bounds
    gdf = gdf.cx[b.left:b.right, b.bottom:b.top]
    return gdf if not gdf.empty else None


# ------------------------------------------------------- CIVIC / ACS SECTION --
ACS_VARS = [
    "B19013_001E",                                  # median household income
    "B15003_001E", "B15003_022E", "B15003_023E",    # education (total + BA/MA/
    "B15003_024E", "B15003_025E",                   #            prof/doctorate)
    "B25003_001E", "B25003_002E",                   # tenure total + owner
    "B25077_001E",                                  # median home value
    "B01003_001E",                                  # total population
]


def fetch_acs(states, year, ref):
    cache = os.path.join(SOURCE_DIR, f"acs_cache_{year}.parquet")
    if os.path.exists(cache):
        log.info("using cached ACS pull: %s", cache)
        return pd.read_parquet(cache)

    base = f"https://api.census.gov/data/{year}/acs/acs5"
    frames = []
    for st in states:
        params = {"get": ",".join(ACS_VARS), "for": "tract:*", "in": f"state:{st}"}
        if CENSUS_API_KEY:
            params["key"] = CENSUS_API_KEY
        r = requests.get(base, params=params, timeout=180)
        r.raise_for_status()
        rows = r.json()
        frames.append(pd.DataFrame(rows[1:], columns=rows[0]))
        log.info("ACS state %s: %d tracts", st, len(frames[-1]) )
    df = pd.concat(frames, ignore_index=True)

    for v in ACS_VARS:
        df[v] = pd.to_numeric(df[v], errors="coerce")
        df.loc[df[v] < -1e8, v] = np.nan          # Census jumbo-negative sentinels
    df["GEOID"] = df["state"] + df["county"] + df["tract"]

    out = pd.DataFrame({"GEOID": df["GEOID"]})
    out["median_income"] = df["B19013_001E"]
    out["pct_bachelors"] = (
        df[["B15003_022E", "B15003_023E", "B15003_024E", "B15003_025E"]].sum(axis=1)
        / df["B15003_001E"].replace(0, np.nan) * 100
    )
    out["homeownership"] = df["B25003_002E"] / df["B25003_001E"].replace(0, np.nan) * 100
    out["median_home_value"] = df["B25077_001E"]
    out["_pop"] = df["B01003_001E"]
    try:
        out.to_parquet(cache, index=False)
    except Exception as e:
        log.warning("could not cache ACS pull: %s", e)
    return out


def build_civic(ref):
    log.info("--- Civic / organizing capacity ---")
    try:
        from pygris import tracts
    except ImportError:
        log.error("pygris not installed; skipping civic section. `pip install pygris`")
        return

    acs = fetch_acs(STATE_FIPS, ACS_YEAR, ref)

    geoms = []
    for st in STATE_FIPS:
        g = tracts(state=st, year=ACS_YEAR, cache=True)
        geoms.append(g[["GEOID", "ALAND", "geometry"]])
    geo = pd.concat(geoms, ignore_index=True)
    geo = gpd.GeoDataFrame(geo, geometry="geometry", crs=geoms[0].crs)

    gdf = geo.merge(acs, on="GEOID", how="left")
    gdf["pop_density"] = gdf["_pop"] / (gdf["ALAND"] / 1e6).replace(0, np.nan)  # per km2

    civic_vars = ["median_income", "pct_bachelors", "homeownership",
                  "median_home_value", "pop_density"]

    # raw, interpretable rasters (standardize downstream if desired)
    for v in civic_vars:
        arr = rasterize_polygon_value(gdf, v, ref)
        if arr is not None:
            save_aligned(arr, f"civic_{v}.tif", ref)

    # optional single "civic capacity" component via PCA on the tract table,
    # oriented so higher = higher capacity. Fit on vectors, then rasterize.
    sub = gdf[civic_vars].copy()
    mask = sub.notna().all(axis=1)
    if mask.sum() >= 50:
        z = StandardScaler().fit_transform(sub[mask].values)
        score = PCA(n_components=1).fit_transform(z)[:, 0]
        if np.corrcoef(score, sub.loc[mask, "median_income"])[0, 1] < 0:
            score = -score                          # orient toward higher capacity
        gdf["civic_capacity_pca"] = np.nan
        gdf.loc[mask, "civic_capacity_pca"] = score
        arr = rasterize_polygon_value(gdf, "civic_capacity_pca", ref)
        if arr is not None:
            save_aligned(arr, "civic_capacity_pca.tif", ref)
    else:
        log.warning("too few complete tracts for PCA (%d); skipping composite", int(mask.sum()))


# ------------------------------------------------------- PROXIMITY SECTION ----
def build_proximity(ref):
    log.info("--- Proximity / amenity conflict ---")

    # vector distance-to-feature layers
    dist_sources = {
        "prox_dist_urban_km":     URBAN_AREAS_FILE,   # residential proxy (swap NLCD if wanted)
        "prox_dist_school_km":    HIFLD_SCHOOLS,
        "prox_dist_protected_km": PADUS_FILE,
        "prox_dist_historic_km":  NRHP_FILE,
    }
    for out_name, fname in dist_sources.items():
        path = os.path.join(SOURCE_DIR, fname)
        if fname == PADUS_FILE and os.path.exists(path) and PADUS_LAYER:
            try:
                gdf = gpd.read_file(path, layer=PADUS_LAYER, bbox=tuple(ref.bounds))
                gdf = gdf.to_crs("EPSG:4326").cx[ref.bounds.left:ref.bounds.right,
                                                 ref.bounds.bottom:ref.bounds.top]
                gdf = gdf if not gdf.empty else None
            except Exception as e:
                log.warning("PAD-US read failed (%s); skipping", e); gdf = None
        else:
            gdf = read_vector(path, ref)
        if gdf is None:
            continue
        arr = distance_km_to(gdf, ref)
        if arr is not None:
            save_aligned(arr, f"{out_name}.tif", ref)

    # nighttime lights -> continuous rural-amenity proxy (low light = high sensitivity)
    viirs = os.path.join(SOURCE_DIR, VIIRS_FILE)
    if os.path.exists(viirs):
        save_aligned(resample_continuous(viirs, ref), "prox_nightlights.tif", ref)
    else:
        log.warning("missing source, skipping: %s", viirs)


# ------------------------------------------------------- POLITICAL SECTION ----
def build_political(ref):
    log.info("--- Political / environmental attitudes ---")
    try:
        from pygris import counties
    except ImportError:
        log.error("pygris not installed; skipping political section.")
        return

    cty = counties(cb=True, year=ACS_YEAR, cache=True)[["GEOID", "geometry"]]
    cty = gpd.GeoDataFrame(cty, geometry="geometry", crs=cty.crs)

    # partisan lean from MIT Election Lab county returns
    medsl = os.path.join(SOURCE_DIR, MEDSL_FILE)
    if os.path.exists(medsl):
        df = pd.read_csv(medsl)
        df.columns = [c.lower() for c in df.columns]
        fips_col = "county_fips" if "county_fips" in df.columns else "fips"
        df = df[df["year"] == MEDSL_YEAR].copy()
        df[fips_col] = df[fips_col].astype("Int64").astype(str).str.zfill(5)
        df["party"] = df["party"].str.upper().str[0]     # D / R / (L, G, ...)
        piv = (df[df["party"].isin(["D", "R"])]
               .groupby([fips_col, "party"])["candidatevotes"].sum().unstack(fill_value=0))
        piv["partisan_lean"] = (piv.get("D", 0) - piv.get("R", 0)) / \
                               (piv.get("D", 0) + piv.get("R", 0)).replace(0, np.nan)
        piv = piv.reset_index().rename(columns={fips_col: "GEOID"})
        g = cty.merge(piv[["GEOID", "partisan_lean"]], on="GEOID", how="left")
        arr = rasterize_polygon_value(g, "partisan_lean", ref)
        if arr is not None:
            save_aligned(arr, "polit_partisan_lean.tif", ref)
    else:
        log.warning("missing source, skipping: %s", medsl)

    # Yale Climate Opinion Maps
    ycom = os.path.join(SOURCE_DIR, YCOM_FILE)
    if os.path.exists(ycom):
        df = pd.read_csv(ycom)
        geoid_col = next((c for c in df.columns if c.lower() in ("geoid", "fips", "geo_id")), None)
        var_col = next((c for c in df.columns if c.lower() == YCOM_VAR.lower()), None)
        if geoid_col and var_col:
            df["GEOID"] = df[geoid_col].astype(str).str.extract(r"(\d+)")[0].str.zfill(5)
            g = cty.merge(df[["GEOID", var_col]].rename(columns={var_col: "ycom"}),
                          on="GEOID", how="left")
            arr = rasterize_polygon_value(g, "ycom", ref)
            if arr is not None:
                save_aligned(arr, f"polit_ycom_{YCOM_VAR}.tif", ref)
        else:
            log.warning("YCOM: could not locate GEOID/'%s' columns", YCOM_VAR)
    else:
        log.warning("missing source, skipping: %s", ycom)


# -------------------------------------------------------------------- MAIN ----
def main():
    if not os.path.exists(REFERENCE_RASTER):
        log.error("REFERENCE_RASTER not found: %s\nSet it to your canonical grid.",
                  REFERENCE_RASTER)
        sys.exit(1)
    ref = RefGrid(REFERENCE_RASTER)
    os.makedirs(LOCAL_TMP, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    for section in (build_civic, build_proximity, build_political):
        try:
            section(ref)
        except Exception as e:
            log.exception("section %s failed: %s", section.__name__, e)

    log.info("done. rasters in %s", OUTPUT_DIR)


if __name__ == "__main__":
    main()
