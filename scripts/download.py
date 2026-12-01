"""Step 1.2: fetch the two raw files from Geoscience Australia and unzip the geodatabase.

Skips anything already downloaded, so rerunning is cheap.
"""
import shutil
import urllib.request
import zipfile
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
FILES = {
    "130587_00_1.zip": "https://d28rz98at9flks.cloudfront.net/130587/130587_00_1.zip",
    "149917_01_1.xlsx": "https://d28rz98at9flks.cloudfront.net/149917/149917_01_1.xlsx",
}


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        dest = RAW / name
        if dest.exists():
            print(f"skip {name} (already downloaded)")
            continue
        print(f"downloading {name} ...")
        tmp = dest.with_suffix(dest.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(dest)  # only a complete file gets the real name
        print(f"  done, {dest.stat().st_size / 1e6:.1f} MB")

    unzip_dir = RAW / "iocg_package"
    unzip(RAW / "130587_00_1.zip", unzip_dir)

    # The package nests two more zips holding the same layers as plain GeoTIFFs,
    # which are simpler to read than rasters inside a file geodatabase.
    pkg = unzip_dir / "TISA_IOCG_Prospectivity"
    for inner in ["IOCG_Input_Data.zip", "IOCG_Prospectivity.zip"]:
        unzip(pkg / inner, RAW / "tifs" / inner.removesuffix(".zip"), inner_folder=True)


def unzip(zip_path: Path, dest: Path, inner_folder: bool = False) -> None:
    """Extract into a temp folder and rename at the end, so an interrupted run never
    leaves a half-filled folder that later runs would skip."""
    if dest.exists():
        return
    tmp = dest.with_name(dest.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(tmp)
    # Inner zips hold a top folder with the same name as dest; lift it up one level.
    (tmp / dest.name if inner_folder else tmp).rename(dest)
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"unzipped {zip_path.name} -> {dest.relative_to(RAW)}")


if __name__ == "__main__":
    main()
