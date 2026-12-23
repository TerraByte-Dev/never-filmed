#!/bin/bash
# temple/make.sh         a rough 360 x 640 version, about ten minutes on four cores
# temple/make.sh final   the real one, 1080 x 1920, about three hours and 10 GB of disk
set -e; cd "$(dirname "$0")"; mkdir -p out
if [ "$1" = final ]; then W=1080 H=1920 STEP=1 FPS=30 S=24 RAYS=200; else W=360 H=640 STEP=2 FPS=15 S=8 RAYS=60; fi
g++ -O3 -march=native -ffast-math -std=c++17 src/lodge.cpp -o out/lodge -lembree4 -lpthread
python3 src/step.py out                       # the walk
python3 src/temple.py out                     # the place
python3 src/skin.py out                       # the surfaces, and the source code the walls turn into
out/lodge bake out 3 $RAYS 8                  # every group of lamps, lit on its own
mkdir -p out/$W; out/lodge shoot out out/path.bin 0 540 $STEP $W $H $S out/$W     # stop and start as you like, finished frames are kept
python3 src/sound.py out/sound.wav            # every sound, made from scratch
python3 src/film.py cut out/$W $W $H out/temple-$W.mp4 out/sound.wav $FPS
echo "temple/out/temple-$W.mp4"
