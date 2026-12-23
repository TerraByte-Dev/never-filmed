<p align="center"><img src="docs/assets/walk.webp" width="860" alt="Walking down a stone hall with a star-painted ceiling. A green wave runs along the walls and leaves glowing source code behind it, then the stone comes back."></p>

# never-filmed

Walks through places where there was never a camera. There is no footage, no photo, no game engine and no AI image in any of them. Every stone, lamp and footstep is code you can read, and partway through, the place turns into that code.

| Walk | Lines | Length |
|---|---|---|
| [The hall](#the-hall) | 762 | 18 seconds, loops |
| [The hidden temple](#the-hidden-temple) | 867 | 18 seconds, loops |

## The hall

A walk down a marble hall with a star-painted ceiling and a garden outside.

It is 762 lines of code. Some of those lines are very long, almost 100 KB in all. They make the stone, the light, the leaves, the hand holding the phone, the footsteps and the birds. Four seconds in, a footstep lands and the hall turns into the thing it is made of: the text on the walls is those same 762 lines, comments included.

<p align="center"><img src="docs/assets/strip.jpg" width="860" alt="Six frames of the upright film: the stone hall, the garden, the green wave, the hall made of code, the stone coming back, the doorway that says TERRABYTE."></p>

- The stars on the ceiling turn into asterisks. A tablet on the wall warns you.
- One arch has a note for people who pause, about eight seconds in.
- The left wall really is one line of code. It's in `hall.py`, and it says so.
- Turn the sound up. While time is stopped, thirteen footsteps have no echo. When it starts again, they all come back at once.

## The hidden temple

<p align="center"><img src="docs/assets/temple.webp" width="860" alt="A dark Masonic temple. Lamps come on one by one, a gold star lights up in a blue dome, a gavel falls by itself, and the whole room turns into glowing source code."></p>

There is a Masonic temple inside a hotel next to Liverpool Street station in London. It was designed in 1912. It was reportedly walled up, forgotten, and found again in the 1990s, when the hotel was being renovated.

This is my version of it, in 867 lines. It starts in an ordinary corridor. Something knocks three times from inside the wall. The wall leaves, one letter at a time. Behind it is a room that has been dark for a long time.

I looked at photos of the real room to get its shapes and colors right. None of them is in the film. The corridor, the false wall and plenty of small things are made up.

<p align="center"><img src="docs/assets/temple-strip.jpg" width="860" alt="Six frames of the upright film: the corridor, the wall coming apart, the dark room, the gold star in the dome, the gavel in front of the throne, the star made of code."></p>

- Look twice at the carpet. Then look at the floor plan on the wall: one room is missing from it.
- Every lamp is one note on an organ. When a lamp goes out, it takes its note along.
- Nobody is holding the gavel.
- The words over the throne are the real ones. They mean: hear, see, be silent.
- Pause it at 16 seconds.

## Make them yourself

Tested on Ubuntu 24.04 with four cores and 16 GB of memory. It runs on the processor, so you don't need a graphics card.

```bash
sudo apt install g++ libembree-dev ffmpeg python3-venv fonts-cardo fonts-jetbrains-mono fonts-inter
python3 -m venv venv && . venv/bin/activate && pip install -r requirements.txt

./make.sh                 # the hall, rough version, about five minutes
./make.sh final           # the hall, 1080 x 1920, about two hours and 10 GB of disk

./temple/make.sh          # the temple, rough version, about ten minutes
./temple/make.sh final    # the temple, 1080 x 1920, about three hours and 10 GB of disk
```

Stop it whenever you like. Finished frames are kept, and the next run picks up where it left off.

## What each file does

| File | Its job |
|---|---|
| `hall.py`, `temple.py` | The place. Every column, chair and paving stone, written as numbers. |
| `skin.py` | The marble, the wood, the gold, the carpet and the carved letters. |
| `walk.cpp`, `lodge.cpp` | The light. It bounces around the room, then the program follows it back into the camera. |
| `step.py` | The person holding the phone: the steps, a little sway, where they look. |
| `sound.py` | Every sound: footsteps, echoes, a bell, an organ, and the blow that stops time. No recordings. |
| `film.py` | The phone. Exposure, glare and grain. |

The hall is in `src`, the temple is in `temple/src`. They don't share files, because each film has its own code on its walls.

## Build another walk

The shape of a place is in `hall.py` or `temple.py`, its surfaces are painted in `skin.py`, and `surf()` in the C++ file decides what goes where. Change those three for a subway station, a lighthouse or your grandmother's kitchen. The light, the footsteps and the phone can stay as they are. If you make one, open an issue with a link. I want to see it.

If you want more of these, a star tells me to keep going.

Building your own walk? [Come show me in the Discord](https://discord.gg/MXBYHMpWk8).

## Credits

Built by T8 at TerraByte Solutions with Claude. Rays are traced with [Embree](https://github.com/RenderKit/embree) (Apache 2.0). Coastlines on the bronze globe are from [Natural Earth](https://www.naturalearthdata.com) (public domain). Letters are set in Cardo, JetBrains Mono and Inter (all SIL Open Font License).

MIT license.
