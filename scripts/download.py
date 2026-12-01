"""Step 1.2: fetch the two raw files from Geoscience Australia and unzip the geodatabase.

Skips anything already downloaded, so rerunning is cheap.
"""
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
    if not unzip_dir.exists():
        with zipfile.ZipFile(RAW / "130587_00_1.zip") as z:
            z.extractall(unzip_dir)
        print(f"unzipped to {unzip_dir}")

    # The package nests two more zips holding the same layers as plain GeoTIFFs,
    # which are simpler to read than rasters inside a file geodatabase.
    pkg = unzip_dir / "TISA_IOCG_Prospectivity"
    for inner in ["IOCG_Input_Data.zip", "IOCG_Prospectivity.zip"]:
        out = RAW / "tifs" / inner.removesuffix(".zip")
        if not out.exists():
            with zipfile.ZipFile(pkg / inner) as z:
                z.extractall(RAW / "tifs")
            print(f"unzipped {inner}")


if __name__ == "__main__":
    main()
