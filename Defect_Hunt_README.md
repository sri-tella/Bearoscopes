# SEM Defect Hunt

Build one agent to find and measure defects with a virtual scanning electron microscope (SEM).

[Competition](https://virtual-sem-hackathon.bracara-photonics.com/guide?competition=sem-defect-hunt) | [API documentation](https://virtual-sem-hackathon.bracara-photonics.com/docs) | [Leaderboard](https://virtual-sem-hackathon.bracara-photonics.com/leaderboard?competition=sem-defect-hunt)

Ask the organisers for an invite and [register your team](https://virtual-sem-hackathon.bracara-photonics.com/?remote). Save your operator key. **Use the same key for both notebooks.**

Download the whole folder and open it in Jupyter with Python 3.10 or newer. Run one cell at a time.

## Practice

Open [01_Practice.ipynb](01_Practice.ipynb). Keep `MODE = "practice"`. Choose a task or leave `TASK` empty to resume a run or get a random task.

Read the brief, adjust the microscope and test your agent. Type `SEND` to check your answer. You get three answers per run. Practice gives zero points and keeps your scoring attempt safe.

For a new sample, disconnect in step 6, set `RESTART = True` in step 2 and confirm.

## Scoring

Open [02_Challenge.ipynb](02_Challenge.ipynb). Choose a task and read the brief. Type `START` to start or resume. Run your tested agent, check the units and type `SUBMIT` to send your answer.

**Each operator gets one answer per task. No restarts.** You have 600 simulated seconds and 150 actions. Save one action for your answer.

Your team keeps its best score on each of the nine tasks, up to 9,000 points.

<details>
<summary>Task IDs, answers and allowed errors</summary>

For scoring, remove `try-` from the practice ID. For example, `try-hunt-particle-find` becomes `hunt-particle-find`.

| Practice ID | What to find | Answer | Max error |
|---|---|---|---|
| `try-hunt-particle-find` | Loose particle | X, Y in m | 2 µm |
| `try-hunt-particle-size` | Particle diameter | Length in m | 4% |
| `try-hunt-pad-crack` | Crack in a gold pad | X, Y in m | 1.5 µm |
| `try-hunt-track-crack` | Broken wire on metal layer 4 | X, Y in m | 0.6 µm |
| `try-hunt-track-short` | Short circuit on metal layer 3 | X, Y in m | 0.6 µm |
| `try-hunt-patch-etched` | Missing film and pillars | X, Y in m | 3 µm |
| `try-hunt-patch-unetched` | Side of the unetched square | Length in m | 3% |
| `try-hunt-gap-particle` | Particle between electrodes | X, Y in m | 0.45 µm |
| `try-hunt-cone-angle` | Pillar angle from vertical | Angle in radians | 10% |

For positions, send the stage coordinates that centre the defect. Keep it sharp, visible and at least 15 pixels across.

</details>

[Virtual SEM](https://github.com/daguiam/virtual-instruments-SEM) by Diogo Aguiam and Joana Santos · [License](client/LICENSE) · [Notice](client/NOTICE)
