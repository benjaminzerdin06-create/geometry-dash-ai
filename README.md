# geometry-dash-ai
An AI that plays Geometry Dash on Windows.

It works in three steps:

1. **Labels** (`levels.py`): reads a main level from your own copy of the game and marks what is solid, deadly, a portal, a pad or an orb.
2. **Planning** (`sim.py`): a copy of the game's physics (cube, ship, ball and UFO, normal and small) finds a safe route, then tests it with random timing errors. The numbers for the UFO and for small players come from [a public rebuild of the game's movement code](https://github.com/camden314/gdp) and have not been checked in the real game yet.
3. **Playing** (`play.py`): watches the game window, presses Space on time, and steers the ship by comparing its real height with the plan.

The game's files are only read, and the game itself is not modified.

## Run it

Set the game to a 1280x720 window, set the game folder in `levels.py`, and then:

```
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python sim.py 1        # plan level 1
.venv\Scripts\python play.py 1       # open level 1 in the game first
```

**F8 stops the bot.** Switching to another window stops it too.

## Progress

| Level | Best |
| --- | --- |
| Stereo Madness | **beaten** |
| Back on Track | **beaten** |
| Polargeist | **beaten** |
| Dry Out | **beaten**, first attempt |
| Base After Base | **beaten** |
| Can't Let Go | **beaten**, with one coin |
| Jumper | **beaten**, first attempt |
| Time Machine | **beaten**, first attempt, with two coins |
| Cycles | **beaten** |
| xStep | **beaten** |

### Player-made levels

`online.py` copies levels you have opened in the game out of its save file, so the first AI can plan them too.

| Level | Best |
| --- | --- |
| Level Easy, Stereo Madness v2, Polargeist v2 | **beaten**, first attempt |
| Dreamland | **beaten**, second attempt |
| Back on Track v2, Easy | **beaten** |
| High Hill | 65% |
| Square Adventure | 60% |
| Stereo Madness X | 46% |

## The second AI (in progress)

This one only uses the screen, so it does not need a level's file:

1. **Seeing** (`see.py`, `teach.py`, `teach_gpu.py`): a network marks blocks, spikes, portals, pads and orbs in a picture. It learns from pictures recorded while the first AI plays. The one in `teach_gpu.py` trains and runs on an NVIDIA graphics card. `teach.py` has a smaller one for the processor.
2. **Following the camera** (`camera.py`): works out how high the camera is from the scenery and the floor's line. Where a mirror portal turns the picture over, `turn.py` follows the player to the other side and flips every picture back.
3. **Remembering** (`memory.py`): joins many pictures into a map of the level.
4. **Deciding** (`look.py`): plans the next second of play again and again.
5. **Learning** (`learn.py`): every attempt corrects the map. Where it crashed there must be something deadly, and where it passed there can't be. Between attempts it plans one careful route through everything it knows.
6. **Playing** (`live.py`): does all of this in the real game, in five small programs side by side: playing, seeing, planning, looking for a way past the last crash, and improving the route for the next attempt.
7. **Practising** (`pretend.py`, `draw.py`): a pretend game made of the simulator and pictures drawn from a level's file. The whole AI can play it without the real game, to find bugs. `draw.py` also makes training pictures in which blocks and spikes get other looks from the game, because some looks are rare in the recorded levels.

```
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu130
.venv\Scripts\python teach_gpu.py --minutes 1.5 --out eyes_gpu.pt    # train its eyes on your recordings
.venv\Scripts\python live.py --eyes eyes_gpu.pt --seconds 300        # start a level in the game first
```

Two player-made levels were kept out of the training as a test:

| Never seen in training | Eyes on the processor | Eyes on the graphics card |
| --- | --- | --- |
| Easy: spikes found / really spikes | 80% / 45% | 86% / 68% |
| Dreamland: spikes found / really spikes | 78% / 53% | 89% / 71% |
| Easy in the simulator, attempts needed | not beaten, best 55% | 7 to 8 |
| Dreamland in the simulator, attempts needed | 8 to 10 | 3 to 5 |

It has beaten one level in the real game that it never trained on: "Easy". The first try, knowing nothing about the level, got to 40%. It took about 45 crashes, and some of its code was fixed along the way. After every round `crashes.py` shows where it keeps failing.

## The player that knows the map

For the game's own levels there is a third program, which learns a level by heart and then plays it by looking at the screen:

- `python drill.py 15 --save` learns level 15 in the simulation on all cores, with its coins (about a minute).
- `python pilot.py 15 --exam 10 --rate 120 --workers 3` lets it play in the simulation, with a late screen and late keys.
- `python teach_spot.py data/spot.pt FOLDER...` trains the small network that finds the player in the picture (`spot.py`). It
  practises on recordings of the game with the player's icon drawn into them (`spot_art.py`).
- `python real.py 15` plays it in the real game. F8 stops it.

In the simulation it won 179 of 180 tries on levels 1 to 18, and 20 of 20 on each of levels 19, 20 and 21. How rings and pads throw the robot and the spider is still a guess there. In the real game it has not finished a level yet.
