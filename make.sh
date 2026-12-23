#!/bin/bash
# ./make.sh         a rough 360 x 640 version, about five minutes on four cores
# ./make.sh final   the real one, 1080 x 1920, about two hours and 10 GB of disk
set -e; cd "$(dirname "$0")"; mkdir -p out
if [ "$1" = final ]; then W=1080 H=1920 STEP=1 FPS=30 S=16 BAKE="4 320"; else W=360 H=640 STEP=2 FPS=15 S=6 BAKE="3 60"; fi
g++ -O3 -march=native -ffast-math -std=c++17 src/walk.cpp -o out/walk -lembree4 -lpthread
python3 src/step.py out                       # the walk
python3 src/hall.py out                       # the place
python3 src/skin.py out                       # the surfaces, and the source code the walls turn into
out/walk bake out $BAKE                       # sunlight bouncing around the hall
mkdir -p out/$W; out/walk shoot out out/path.bin 0 540 $STEP $W $H $S out/$W      # stop and start as you like, finished frames are kept
python3 src/sound.py out/sound.wav            # every sound, made from scratch
python3 src/film.py cut out/$W $W $H out/walk-$W.mp4 1 out/sound.wav $FPS
echo "out/walk-$W.mp4"
