#!/usr/bin/env bash
# Run a project script with a conda environment on Windows (Git Bash), without "conda activate".
# Usage: ./run.sh scripts/01_build_composites.py [args]      (geoenv, default)
#        ENV=torchenv ./run.sh scripts/05_train_models.py
E="/c/Users/mon pc/.conda/envs/${ENV:-geoenv}"
export PATH="$E:$E/Library/mingw-w64/bin:$E/Library/usr/bin:$E/Library/bin:$E/Scripts:$PATH" PYTHONWARNINGS=ignore
if [ -f "$E/Library/share/proj/proj.db" ]; then
  export GDAL_DATA="$E/Library/share/gdal" PROJ_DATA="$E/Library/share/proj"
else  # pip-installed rasterio ships its own GDAL/PROJ data
  export GDAL_DATA="$E/Lib/site-packages/rasterio/gdal_data" PROJ_DATA="$E/Lib/site-packages/rasterio/proj_data"
fi
cd "$(dirname "$0")" && exec "$E/python.exe" -u "$@"
