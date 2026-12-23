# LineSense

*Made by Shreeji Kumawat out of interest in Orora's work. Uses public and simulated data only.*

A web app with one job: spot a production problem on a bottle or can line, find its likely cause and recommend a fix.

[Live app](https://linesense-sk555.streamlit.app) · [Two-page report](report/LineSense_report.pdf)

The live app runs on free hosting and goes to sleep when nobody has visited for 12 hours. If it is asleep, press the button on the page to wake it and give it a minute or two.

**90-second demo**

https://github.com/user-attachments/assets/e96da5af-c853-4537-a949-04dfe527f44f

![The Line page during a packer jam. OEE has dropped from 92% to 73% and Packing is marked as the bottleneck.](docs/line.png)

| Page | What you see |
|---|---|
| **Inspect** | Pick or upload a bottle photo and get pass or reject, with the odd spots marked |
| **Line** | A simulated can line with live OEE, downtime, buffers, rejects and the current bottleneck |
| **Diagnose** | The three most likely causes, the signals behind each, and one action for each |
| **Results** | Test scores, limits and method |

![The Diagnose page. Packer jams is ranked first, with the signals behind it and what to do.](docs/diagnose.png)

![The Inspect page. A bottle with a large break is rejected and the break is marked.](docs/inspect.png)

## Results

**Bottle inspector.** Tested once on 83 photos it had never seen.

| | Result | Likely range (95%) |
|---|---|---|
| Defective bottles caught | 60 of 63 | 87% to 98% |
| Good bottles wrongly rejected | 0 of 20 | 0% to 16% |
| Time per photo on a laptop processor, no graphics card used | 0.08 s | |

Only 20 of the test bottles are good, so a single false reject would already be 5%. The three misses (`contamination/003`, `012` and `020`) scored 0.95 to 0.99 times the reject limit. One unusual bottle among the 40 good ones that set the limit had pushed it up. I did not move the limit after seeing the test.

**Root-cause finder.** Tested once on 100 new faulty shifts and 100 new healthy ones. Their random seeds were drawn after training.

| | Result | Likely range (95%) |
|---|---|---|
| Right cause first | 92 of 100 | 85% to 96% |
| Right cause in the top three | 98 of 100 | 93% to 99% |
| Random guessing | 12.5% | |
| Faulty shifts that had raised the alarm | 80 of 100 | 71% to 87% |
| Healthy shifts with a false alarm | 6 of 100 | 3% to 12% |

All eight wrong answers were mild faults or faults less than 30 minutes old. [Which faults get mixed up, and why](results/blind_round_1/mixups.md). Every guess and answer is in [results/blind_round_1](results/blind_round_1).

## Limits

- **The line is simulated.** I wrote both the faults and the test, so the score shows that the method works on my model of a line. It does not predict the score in a real plant.
- **One fault at a time**, from a list of eight. Two at once, or a ninth kind, would confuse it.
- **It needs a healthy start.** It compares the latest hour with the first two hours of the shift.
- **One bottle, one camera angle, one lighting setup.** A new product needs its own photos and its own limit.
- **It advises, it does not act.** An operator should check the evidence before stopping a machine.

## How it works

1. **Bottle inspector.** [PatchCore](https://github.com/open-edge-platform/anomalib) with a ResNet-18 network remembers what 169 good bottles look like, patch by patch. Another 40 good bottles set the limit: anything stranger than all of them is rejected. It never saw a defect in training.
2. **Can line.** A SimPy model of five machines (forming, washing, printing, inspection, packing) with buffers between them. It logs speed, state, buffer level, temperature, vibration, air pressure and rejects every minute. Eight faults of random strength and start time, plus sensor noise and harmless everyday disturbances. All speeds, stop rates and fault patterns are my own assumptions, not plant data.
3. **Root-cause finder.** 55 signals compare the latest hour with the start of the shift. A random forest trained on 2,000 simulated faulty shifts ranks the causes. A second forest, which also saw 1,000 healthy shifts, decides when to raise the alarm.

OEE is Availability × Performance × Quality, measured at Printing, the slowest machine by design.

## Run it

Needs Python 3.13. A graphics card is not needed.

```
pip install -r requirements.txt
streamlit run app.py
```

Run the checks with `pip install pytest`, then `python -m pytest tests`.

## Repeat the training

Get the "bottle" category from [MVTec](https://www.mvtec.com/research-teaching/datasets/mvtec-ad/downloads) and unpack it. The dataset is not in this repository.

```
pip install -r requirements.txt -r training/requirements.txt
python training/1_train_bottle.py --data path/to/bottle
python training/2_test_bottle.py --data path/to/bottle
python training/3_simulate_training_runs.py
python training/4_train_diagnosis.py
python training/5_blind_test.py --round 2 --logs blind_logs
```

The two test scripts refuse to repeat a test that already has results. Any change to the diagnosis model needs a new round of 100 fresh shifts.

## Changes after the tests

None of these changes a score.

- The Inspect page warns when a photo does not look like the view the model learned. It first went off on one real test bottle (`broken_large/003`), so I raised its limit, using fake defects and unrelated photos rather than the test set. It plays no part in pass or reject.
- I removed my laptop's folder paths from the bottle model and moved its memory of good patches into a second file, `models/bottle_memory.bin`. Scores and heatmaps are identical on all 44 photos I compared, but the checksum no longer matches the one noted in `results/bottle_results.json`.
- Diagnose now lists the signals that moved most first. The ranking of causes is unchanged.
- The example shift that opens first was picked because it is easy to follow. Press "New random shift" for others.

## Credits

- **Bottle photos:** MVTec AD. P. Bergmann, M. Fauser, D. Sattlegger, C. Steger, "MVTec AD: A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection", CVPR 2019. Licence [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The nine photos in `samples/` are unchanged copies. They and the bottle model, which was built from the dataset, are shared under the same licence, for non-commercial use only.
- **Tools:** anomalib, PyTorch, ONNX Runtime, SimPy, pandas, scikit-learn, Plotly and Streamlit.

This is an independent project. It is not connected with or endorsed by Orora.
