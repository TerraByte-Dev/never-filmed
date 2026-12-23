#!/bin/bash
# gym/make.sh         a rough 360 x 640 version, about six minutes on four cores
# gym/make.sh final   the real one, 1080 x 1920, about two hours and 10 GB of disk
set -e; cd "$(dirname "$0")"; mkdir -p out
if [ "$1" = final ]; then W=1080 H=1920 STEP=1 FPS=30 S=24 RAYS=200; else W=360 H=640 STEP=2 FPS=15 S=8 RAYS=60; fi
g++ -O3 -march=native -ffast-math -std=c++17 -w src/gym.cpp -o out/gym -lembree4 -lpthread
python3 src/gym.py out                        # the two rooms, and who is in them
python3 src/step.py out                       # the walk
python3 src/skin.py out                       # the surfaces, and the source code the walls turn into
out/gym bake out 3 $RAYS 8                    # every group of lamps, lit on its own
mkdir -p out/$W; out/gym shoot out out/path.bin 0 540 $STEP $W $H $S out/$W       # stop and start as you like, finished frames are kept
python3 src/sound.py out/sound.wav            # every sound, made from scratch
python3 src/film.py cut out/$W $W $H out/gym-$W.mp4 out/sound.wav $FPS
echo "gym/out/gym-$W.mp4"
