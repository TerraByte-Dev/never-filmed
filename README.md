<p align="center"><img src="docs/assets/walk.webp" width="860" alt="Walking down a stone hall with a star-painted ceiling. A green wave runs along the walls and leaves glowing source code behind it, then the stone comes back."></p>

# never-filmed

An 18-second walk down a marble hall. There is no camera, no footage, no photo, no game engine and no AI image in it.

It is 762 lines of code. Some of those lines are very long, almost 100 KB in all. They make the stone, the light, the leaves, the hand holding the phone, the footsteps and the birds. Four seconds in, a footstep lands and the hall turns into the thing it is made of: the text on the walls is those same 762 lines, comments included.

<p align="center"><img src="docs/assets/strip.jpg" width="860" alt="Six frames of the upright film: the stone hall, the garden, the green wave, the hall made of code, the stone coming back, the doorway that says TERRABYTE."></p>

## Make it yourself

Tested on Ubuntu 24.04 with four cores and 16 GB of memory. It runs on the processor, so you don't need a graphics card.

```bash
sudo apt install g++ libembree-dev ffmpeg python3-venv fonts-cardo fonts-jetbrains-mono fonts-inter
python3 -m venv venv && . venv/bin/activate && pip install -r requirements.txt

./make.sh          # rough version, about five minutes
./make.sh final    # 1080 x 1920, about two hours and 10 GB of disk
```

Stop it whenever you like. Finished frames are kept, and the next run picks up where it left off.

## What each file does

| File | Its job |
|---|---|
| `hall.py` | The place. Every column, leaf and paving stone, written as numbers. |
| `skin.py` | The marble, the cracked plaster, the gold paint and the carved letters. |
| `walk.cpp` | The light. It bounces sunlight around the hall, then follows it back into the camera. |
| `step.py` | The person holding the phone: 36 steps, a little sway, three glances. |
| `sound.py` | Every sound: footsteps, echoes, birds, a bell, and the blow that stops time. No recordings. |
| `film.py` | The phone. Exposure, glare, grain and the words on screen. |

## Things to look for

- The stars on the ceiling turn into asterisks. A tablet on the wall warns you.
- One arch has a note for people who pause, about eight seconds in.
- The left wall really is one line of code. It's in `hall.py`, and it says so.
- There is no cut. The last step lands where the first one started.
- Turn the sound up. While time is stopped, thirteen footsteps have no echo. When it starts again, they all come back at once.

## Build another walk

The shape of the place is in `hall.py`, its surfaces are painted in `skin.py`, and `surf()` in `walk.cpp` decides what goes where. Change those three for a subway station, a lighthouse or your grandmother's kitchen. The light, the footsteps and the phone can stay as they are. If you make one, open an issue with a link. I want to see it.

If you want more of these, a star tells me to keep going.

Building your own walk? [Come show me in the Discord](https://discord.gg/MXBYHMpWk8).

## Credits

Built by T8 at TerraByte Solutions with Claude. Rays are traced with [Embree](https://github.com/RenderKit/embree) (Apache 2.0). Coastlines on the bronze globe are from [Natural Earth](https://www.naturalearthdata.com) (public domain). Letters are set in Cardo, JetBrains Mono and Inter (all SIL Open Font License).

MIT license.
