#!/usr/bin/env bash
set -e
./run.sh scripts/01_prepare.py
./run.sh scripts/02_trends_drought.py
ENV=torchenv ./run.sh scripts/03_lstm_grace.py
./run.sh scripts/04_grace_nowcast.py
./run.sh scripts/05_web_map.py
