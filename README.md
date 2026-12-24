<p align="center"><img src="docs/assets/walk.webp" width="860" alt="Walking down a stone hall with a star-painted ceiling. A green wave runs along the walls and leaves glowing source code behind it, then the stone comes back."></p>

# never-filmed

Walks through places where there was never a camera. There is no footage, no photo, no game engine and no AI image in any of them. Every stone, lamp and footstep is code you can read, and partway through, the place turns into that code.

| Walk | Lines | Length |
|---|---|---|
| [The hall](#the-hall) | 762 | 18 seconds, loops |
| [The hidden temple](#the-hidden-temple) | 867 | 18 seconds, loops |
| [The gym](#the-gym) | 1,068 | 18 seconds, loops |
| [The chapel](#the-chapel) | 922 | 18 seconds, loops |
| [The lost room](#the-lost-room) | 890 | 18 seconds, loops |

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

## The gym

The same hotel has a second Masonic temple, an Egyptian one. Today it is the hotel's gym. Some of the old door frames and part of the ceiling are still there, and there may be more behind the panels.

This is my version of it, in 1,068 lines. A loaded bar goes up and down in an empty gym. Look in the mirror to see who is lifting it.

The mirror, the hall behind it, the statue and the scale are all made up.

<p align="center"><img src="docs/assets/gym-strip.jpg" width="860" alt="Six frames of the upright film: a bar in an empty gym with a jackal-headed man in the mirror, the mirror opening, a hall lit by fires, a statue holding a scale with a feather and gym plates, the blow, the ceiling made of code."></p>

- You are not in the mirror.
- The scale has five of the gym's 45 lb plates on one side and a feather on the other. The feather wins.
- Nothing you hear was recorded. The breathing isn't yours.
- Pause it at 14 seconds.

## The chapel

Rosslyn Chapel in Scotland was founded in 1446. It is covered in carvings, and visitors can't take photos or video inside. So this is 922 lines instead.

It starts at the door, at night. Half of the sign falls off. (The sign is my joke, not theirs.) Inside, the stone carves itself, and a mallet that nobody is holding goes to work on the last pillar.

<p align="center"><img src="docs/assets/rosslyn-strip.jpg" width="860" alt="Six frames of the upright film: the chapel door with a sign, the nave at dawn, a floating mallet carving a sunlit pillar, the same mallet right in front of the camera, the ceiling made of code, its letters glowing gold."></p>

- The chapel tells an old story about that pillar: an apprentice carved it while the master was away, and the master killed him with a mallet out of jealousy. Asked if it's true, the chapel says probably not.
- The ceiling goes from stars to lilies, roses, leaves and four-petalled flowers, in the same order as the real one.
- 213 carved cubes hang in the real chapel, and 213 hang here. Some people believe they are written music. Nobody has proven it. Here it's the ceiling that plays: every flower turns into a letter, and the letters light up to Auld Lang Syne.
- Pause it at 11.5 seconds. Then duck.

## The lost room

The architect John Soane built a council chamber for London's Freemasons between 1828 and 1831. It was torn down in 1863. The oldest film that still exists is from 1888, so nobody ever filmed this room.

This is my version of it, in 890 lines. You stand in a dark gallery, in front of an empty sheet of paper. A pen draws the room, color runs into the drawing, and you walk in.

I worked from two old watercolors. Neither of them is in the film. I couldn't find the room's real size anywhere, so I measured it off the paintings.

<p align="center"><img src="docs/assets/soane-strip.jpg" width="860" alt="Six frames of the upright film: a pen drawing a room inside a gold frame, paint running into the drawing, the sunlit room with a throne that is still only ink, green cracks in the ceiling, the room in pieces that hang in the air, source code on the broken pieces."></p>

- The room isn't finished when you walk in. On every step the pen colors one more thing.
- Then the pen goes too far.
- The pieces are made of the code that made them. Pause it at 14 seconds and read some.
- The way out is another picture.

## Make them yourself

Tested on Ubuntu 24.04 with four cores and 16 GB of memory. It runs on the processor, so you don't need a graphics card.

```bash
sudo apt install g++ libembree-dev ffmpeg python3-venv fonts-cardo fonts-jetbrains-mono fonts-inter fonts-noto-core
python3 -m venv venv && . venv/bin/activate && pip install -r requirements.txt

./make.sh            # the hall
./temple/make.sh     # the hidden temple
./gym/make.sh        # the gym
./rosslyn/make.sh    # the chapel
./soane/make.sh      # the lost room
```

Each one makes a rough version in five to ten minutes. Add `final` for the real thing at 1080 x 1920. That takes two to three hours and 10 GB of disk per walk.

Stop it whenever you like. Finished frames are kept, and the next run picks up where it left off.

## What each file does

| File | Its job |
|---|---|
| `hall.py`, `temple.py`, `gym.py`, `rosslyn.py`, `room.py` | The place. Every column, chair and paving stone, written as numbers. |
| `shape.py`, `jackal.py`, `carve.py` | Tools for the harder things: bodies, arches, flowers, and a vine that climbs. |
| `skin.py` | The marble, the wood, the gold, the carpet and the carved letters. |
| `walk.cpp`, `lodge.cpp`, `gym.cpp`, `rosslyn.cpp`, `draw.cpp`, `light.hpp` | The light. It bounces around the room, then the program follows it back into the camera. |
| `step.py` | The person holding the phone: the steps, a little sway, where they look. |
| `sound.py` | Every sound: footsteps, echoes, a bell, an organ, a piano, fires, falling plates, and the blow that stops time. No recordings. |
| `film.py` | The phone. Exposure, glare and grain. |

The hall is in `src`. The others are in `temple/src`, `gym/src`, `rosslyn/src` and `soane/src`. They don't share files, because each film has its own code on its walls.

## Build another walk

The shape of a place is in the file that carries its name, like `hall.py`, its surfaces are painted in `skin.py`, and `surf()` in the C++ file decides what goes where. Change those three for a subway station, a lighthouse or your grandmother's kitchen. The light, the footsteps and the phone can stay as they are. If you make one, open an issue with a link. I want to see it.

If you want more of these, a star tells me to keep going.

Building your own walk? [Come show me in the Discord](https://discord.gg/MXBYHMpWk8).

## Credits

Built by T8 at TerraByte Solutions with Claude. Rays are traced with [Embree](https://github.com/RenderKit/embree) (Apache 2.0). Coastlines on the bronze globe are from [Natural Earth](https://www.naturalearthdata.com) (public domain). Letters are set in Cardo, JetBrains Mono, Inter and Noto Sans Egyptian Hieroglyphs (all SIL Open Font License), and in DejaVu Sans.

MIT license.
