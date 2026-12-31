# geometry-dash-ai
An AI that plays Geometry Dash on Windows.

It works in three steps:

1. **Labels** (`levels.py`): reads a main level from your own copy of the game and marks what is solid, deadly, a portal, a pad or an orb.
2. **Planning** (`sim.py`): a copy of the game's physics finds a safe route, then tests it with random timing errors.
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
