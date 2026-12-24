#!/bin/bash
# soane/make.sh         a rough 360 x 640 version, about five minutes on four cores
# soane/make.sh final   the real one, 1080 x 1920, about three hours and 10 GB of disk
set -e; cd "$(dirname "$0")"; mkdir -p out
if [ "$1" = final ]; then W=1080 H=1920 STEP=1 FPS=30 S=24 RAYS="256 64" COARSE=1; else W=360 H=640 STEP=2 FPS=15 S=8 RAYS="64 16" COARSE=2; fi
g++ -O3 -march=native -ffast-math -std=c++20 -w src/draw.cpp -o out/draw -lembree4 -lpthread
COARSE=$COARSE python3 src/room.py out        # the gallery, the room, and where every piece will fly
python3 src/step.py out                       # the walk
python3 src/skin.py out                       # the surfaces, and the source code inside the walls
out/draw bake out 5 $RAYS                     # the light, from every window and lamp
mkdir -p out/$W; out/draw shoot out out/path.bin 0 540 $STEP $W $H $S out/$W       # stop and start as you like, finished frames are kept
python3 src/sound.py out/sound.wav            # every sound, made from scratch
python3 src/film.py cut out/$W $W $H out/soane-$W.mp4 out/sound.wav $FPS
echo "soane/out/soane-$W.mp4"
