# Other hand

[![tests](https://github.com/Ilniczak/other-hand/actions/workflows/tests.yml/badge.svg)](https://github.com/Ilniczak/other-hand/actions/workflows/tests.yml)

Robot recordings come with cameras named "left wrist", "right wrist", "wrist" or "top". I found no tool that checks whether the names are true, so I made one. It needs only the recording and
no trained model: when only the left arm moves, only the camera on the left arm should see the world move.

**[Look up 1,613 datasets in the browser](https://huggingface.co/spaces/Ilniczak/wrist-camera-check)**, nothing to install.

![Two wrist camera pictures. The left arm moves, but only the picture of the camera called right changes](media/swapped.gif)

| Public recordings | Checked, with a clear answer | Wrong name |
|---|---|---|
| Two arms, a camera on each wrist | 542 datasets | **38 (7%)** have left and right swapped |
| One arm, a camera called "wrist" and one that should stand still | 480 datasets | **31 (6%)** have the wrist camera under another name |
| [Part of the data behind SmolVLA](https://huggingface.co/datasets/HuggingFaceVLA/community_dataset_v1), sorted by hand | 121 datasets | **69 (57%)** have a camera on a stand in the place of the wrist camera |

The files are valid and every field has the right shape, so nothing complains.

## Why it matters

A robot that is trained and used with the same wrong names never notices. The trouble starts when recordings are put together, or when a
model that already learned "left camera, left arm" is fine-tuned on them. Nomagic describes such a mix-up in
[their own training data](https://nomagic.ai/dont-wait-for-the-failure-multiplying-deployment-data-via-simulation/): two wrist cameras shared a file name, and left and
right video had been silently mixed.

This is easy to do by accident. Of the 23 people and labs with a swapped dataset, 10 also have one with the right names. Whoever joins the two gets the Nomagic problem.

## What I found

**Two arms.** On Hugging Face I found 1,808 LeRobot datasets with two arms and two wrist cameras named after a side. I checked 940 of them, at most eight from one person or lab, so that nobody
fills the result with one setup.

| Result | Datasets |
|---|---|
| The names are right | 504 |
| Left and right are swapped | 38 |
| One camera follows no arm, for example because it stands on the table | 57 |
| No answer: the arms never move one at a time | 206 |
| No answer: the difference is too small | 93 |
| Files missing or broken | 42 |

![Every dataset as a point. The right ones and the swapped ones form two separate groups](media/pairs.png)

"Swapped" says that cameras and joints do not match. It does not say which of the two has the wrong name.

**One arm.** Here I took one dataset from each person or lab that has a camera called "wrist", "gripper" or "hand" and another one called "top", "front" or similar: 556 datasets.
In 449 the names are right. In 31 the camera called wrist stands still, and the one called top or front rides on the arm. 74 give no answer, usually because the picture from the arm hardly changes
or because the "wrist" camera stands too. Two could not be read.

**SmolVLA.** The authors [describe the problem themselves](https://arxiv.org/abs/2506.01844): camera names in community data were inconsistent, this hurt training, and they sorted
the cameras by hand. The top view became `image`, the wrist view `image2`, and [the documentation](https://huggingface.co/docs/lerobot/smolvla) shows the same order for your own robot. In the
128 datasets that they published, 121 have both.

| What `image2` really shows | Datasets |
|---|---|
| The view from the wrist | 52 |
| A second camera on a stand, there is no camera on the arm | 67 |
| A camera on a stand, while the wrist camera is in `image` | 2 |

The tool found 49 of the first group and both of the last. It cannot tell a missing wrist camera from one that looks at an empty table, so the other 70 were sorted by looking at the pictures
([list](results/smolvla_by_eye.csv)). In at least five of the 67, the view from above is in `image2` and the one from the side in `image`. Putting a second view into the free place may have been
a deliberate choice. Still, a model trained on this data learns that `image2` is often not the wrist.

I did not measure what this does to the model. The published data is only a part of what SmolVLA was trained on.

## Is the tool right?

The answers were compared with the pictures. Claude Code labelled them without seeing what the tool had said, and no second person has checked the labels.

| | Tool says | Pictures agree | Pictures disagree | Pictures unclear or missing |
|---|---|---|---|---|
| Two arms | 38 swapped | 35 | 1 | 2 |
| | 42 right | 35 | 0 | 7 |
| One arm | 31 wrong name | 30 | 0 | 1 |
| | 40 right name | 40 | 0 | 0 |

In the one disagreement, the pictures suggest that one of the cameras follows no arm. The tool never said "swapped" where the pictures showed the right order, or the other way round.
The answer "one camera follows no arm" is weaker: the pictures agreed in 11 of 20 cases.

The first version for one arm raised two false alarms in 17. In both, a big object in the hand (a bowl, a head of lettuce) covered most of the wrist picture. I made the rule stricter: the camera called wrist must
really stand still. The 17 alarms that came after this change were a fresh test, with 16 confirmed and one unclear. The lists are in
[`checked_by_eye.csv`](results/checked_by_eye.csv) and [`one_arm_checked_by_eye.csv`](results/one_arm_checked_by_eye.csv).

## Use it on your dataset

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m otherhand.pairing czc20033/piper_dual_act                        # two arms
.venv/bin/python -m otherhand.one_arm nikodembartnik/so101_pencil_holder_2          # one arm
.venv/bin/python -m otherhand.show czc20033/piper_dual_act --out look.png            # look at it yourself
```

The first command prints this:

```
SWAPPED  (10 telling moments for each arm)
the camera called "left" changes 21.7 times more when the right arm moves than when the left one does
the camera called "right" changes 10.8 times more when the left arm moves than when the right one does
if the cameras have the wrong names and not the joints, fine-tune with --rename_map='{"observation.images.left_wrist": "observation.images.right_wrist", "observation.images.right_wrist": "observation.images.left_wrist"}'
```

It took 83 seconds here, the second one 23. Almost all of that is download. The last line is an option of `lerobot-train` that gives both cameras the right name while you fine-tune a model, without changing the dataset.

## How it works

1. Read the joint positions of a few episodes. With two arms, find moments of 0.4 seconds when one arm moves and the other one rests (it does at most 30% of the movement). With one arm, find
   moments when it moves fast.
2. Read only those moments of the videos, eight to twenty pairs of pictures.
3. Cut each picture into 48 squares and take the change in a calm one (the 30th percentile). When the camera moves, all squares change. When cloth or the other hand moves in
   front of a camera that stands still, the calm squares stay calm. My first version used the average change and was fooled by laundry.
4. Compare. One camera must change at least 1.5 times more than the other, or the answer is "cannot tell".

## What it cannot do

- It reads a few episodes. A dataset in which only some recordings are swapped can pass. For that, [rdq](https://github.com/s1g6r/rdq) compares the camera views between episodes. It
  cannot see a dataset that is swapped from the first episode to the last, which is the case this tool is for.
- A robot that drives around or a very dark picture can leave it without an answer, and so can two arms that always move together.
- It reads LeRobot datasets, formats 2 and 3, and it needs names that say something. For two arms, the joints must be called left and right too.

The full lists are in [`results/`](results). Each entry is a program's answer, so look at the pictures before you rely on it. They are meant as help for people who use these datasets. Sharing robot data at all is generous, and the fix is one renamed key.

## Repeat the survey

```bash
.venv/bin/python -m otherhand.find              # two arms: candidates
.venv/bin/python -m otherhand.survey            # -> results/pairing.csv
.venv/bin/python -m otherhand.one_arm --find    # one arm: candidates, one dataset of each person
.venv/bin/python -m otherhand.one_arm --survey  # -> results/one_arm.csv
.venv/bin/python -m otherhand.one_arm --smolvla # -> results/smolvla.csv
.venv/bin/python -m otherhand.chart             # the chart
.venv/bin/python -m pytest                      # 10 tests, no download
```

Only the needed moments are read, no video is stored. More than about 20 downloads at once made some of them fail.

The code is © 2026 Dominik Ilnicki, under the [MIT license](LICENSE), and was written with Claude Code. The film shows
[czc20033/piper_dual_act](https://huggingface.co/datasets/czc20033/piper_dual_act) (CC BY 4.0, scaled, cut and annotated).
