# Tracking a moving object through occlusion

*How a hidden turn affects identity recovery*

When a disk disappears behind a screen, can a tracker recognize it on the other side? This repository contains the Odd Matter poster and reproducible simulations of how motion, visibility and brief identity cues affect that decision. All scenes are synthetic.

## What the simulations show

In the poster experiment, four trackers saw the same 500 scenes. A disk moved behind a 12-pixel screen and turned while hidden. The edge rule kept using the last speed estimate as the visible patch shrank.

![Original poster results for all four trackers across five hidden turn angles](results/odd-matter/recovery.png)

The original score checked the label closest to the true center at the start and end. **When two disks touch, that score can credit a label on a shared patch.** The follow-up analysis flags those endpoints as ambiguous. Each row below covers 100 scenes with the edge rule. The same seeds recur across angles.

| Hidden turn | Original recoveries | Clear recoveries | Lost | Ambiguous |
|---:|---:|---:|---:|---:|
| 0° | 100 | 100 | 0 | 0 |
| 15° | 100 | 97 | 0 | 3 |
| 30° | 100 | 95 | 0 | 5 |
| 45° | 94 | 90 | 6 | 4 |
| 60° | 13 | 13 | 85 | 2 |

[Original paired scores](results/odd-matter/paired.csv) · [Contact scoring](src/otc/contact_audit.py) · [Contact results](experiments/otc_contact_audit.csv)

## Follow-up experiments

| Question | Result | Evidence |
|---|---|---|
| Can a tracker distinguish two identical disks passing through each other from the same disks reversing? | The two movies can be pixel-identical. A choice then reflects a motion assumption. | [Paired worlds](src/otc/identity_pairs.py) |
| Does a brief marking help after it disappears? | Updating by nearest position matched the more complex tracker on the marked curved paths. Both followed misleading markings. | [Cue memory](refine-logs/f4-memory/RESULTS.md) |
| When does velocity help? | During a close pass, prediction preserved the labels. An abrupt reversal flipped the advantage. | [Velocity controls](refine-logs/f4-velocity/RESULTS.md) |
| Is the turn angle enough to predict the outcome? | Two 90° turns in opposite directions produced different assignments at the same spacing. | [Turn boundaries](refine-logs/f4-turns/RESULTS.md) |

The follow-ups use deliberately constructed scenes. Repeated orientations, frames and tag choices are dependent checks. These experiments establish how the algorithms behave under the stated conditions. Whether the brain uses a similar mechanism remains open.

## Reproduce the results

Run commands from the repository root. The tested environment uses Python 3.14.4 on Linux. The simulations run on CPU without external data or model weights.

```sh
python3.14 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python -m src.otc.f4_turns run
```

The last command checks the saved predictions and regenerates [420 tracker outcomes](experiments/otc_f4_turns.csv). The forecasts are included. The separate prediction command intentionally refuses to overwrite them.

To rerun the poster and follow-ups, use the commands below. These replace the corresponding generated result files. The poster and paired contact checks can take several minutes.

```sh
python -m scripts.poster_check
python -m src.otc.sweep
python -m src.otc.exit_distractor
python -m src.otc.joint_matching
python -m src.otc.contact_audit
python -m src.otc.identity_pairs
python -m src.otc.f4_mechanism
python -m src.otc.f4_cues
python -m src.otc.f4_memory
python -m src.otc.f4_velocity
python -m src.otc.f4_turns run
```

For the [poster source](results/odd-matter/odd-matter.tex), use pdfLaTeX with Latin Modern, PGF and the packages listed in the source. Rebuilding the figures also requires Poppler or Ghostscript for PNG export.

```sh
python -m scripts.poster_plots
cd results/odd-matter
pdflatex -no-shell-escape -halt-on-error odd-matter.tex
pdflatex -no-shell-escape -halt-on-error odd-matter.tex
```

## Research process

The [experiment plans](refine-logs/) describe controls, predictions and limits. The later paired-identity experiments used ARIS for planning and separate model reviews. Codex implemented the tests and Gemini independently recomputed the synthetic outputs through T3. This is a computational check, separate from scholarly peer review. The scripts run without these agent tools.

Open-source models helped build the first tracking models and tests. The workflow diagram shows the current research loop. Its hourly literature review and second review by open-source models were added after the results in this repository were produced. Experiments with a screen, including the poster comparison, have not had a cross-family audit yet.

The project draws on Doris Tsao’s [*Understanding and engineering consciousness*](https://astera.org/understanding-and-engineering-consciousness/), Part 1, Figures 1–2. This simulation is an independent interpretation of the object-tracking proposal.

[MIT license](LICENSE)

The poster and diagram use Latin Modern. See the [font notice](FONT-NOTICE.txt) for attribution and licensing.

The ARIS, Python, Codex and Gemini marks in the diagram identify tools used in this work. They belong to their owners, are not covered by the MIT license, and do not imply endorsement.

## Visible-position decoder

The separate [decoder](src/visible_decoder.py) tests whether a prediction follows two successive visible positions. It uses the circular position codes from [Patel, Jarvis and Nagel, Experiment 2](https://doi.org/10.7910/DVN/5J1FB5). No recordings, fitted weights or empirical results are included.

Fit with `predict(X_train, Y_train, X_test)`. Each row of X is a feature vector. Y contains cosine and sine of the training angle. Scaling uses training rows only. For each test trajectory, supply two unit predictions in chronological order and use `targets` on its three motion codes (start, early, late, each 51–90). `diagnostics` returns the three observed scores and their shuffled reference values. Positive order advantage favors the true order over reversal. A constant prediction scores zero on this contrast. These checks do not establish tracking during occlusion.

Run `python -m pytest -q tests/test_visible_decoder.py` to check the geometry and score invariants.
