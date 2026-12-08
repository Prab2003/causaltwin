# CausalTwin

**A causal digital twin that finds why a machine is about to fail, and the smallest change that would prevent it.**

Built for SNH'26, AI track, problem statement SNH-AI-01.

**Live demo:** https://causaltwin-snh.streamlit.app

## In plain words

Unplanned equipment failures are costly. Most predictive-maintenance models can warn that a failure is likely, but they cannot say which change would prevent it, because they learn which readings move together rather than which ones cause each other. CausalTwin learns the cause-and-effect structure of a machine from its data, tests candidate fixes on a virtual copy of it, and recommends the smallest fix that brings the risk below a target. On a simulated factory where the true effects are known, its predictions of how much a fix changes the risk were off by about 4 percentage points for the two effective fixes, against about 23 for a conventional correlation-based model.

## Demo walkthrough

Start the dashboard (see [Quick start](#quick-start)), then:

1. **Risk alert.** In the sidebar, select **Jump to incident 1 (day 8)**. The alert shows that the trip risk for the next hour exceeds the 40% limit.
2. **Recommendation.** The **Recommendation** tab gives the smallest change that brings the risk below 40%, the causal path it acts on, and its uncertainty range.
3. **Root cause.** The **Root cause** tab explains why the risk is high: how many points of risk each root cause (pump fault, outside air, line load) adds, with the simulator's own breakdown alongside. The pump fault has the largest share. Motor temperature, a reading a conventional alarm would flag, is listed as a symptom, not a cause.
4. **What-if lab.** Set cabinet temperature to −20%: the correlation model predicts a large drop in risk, while the simulator's ground truth shows no change. Reset it to 0 and set coolant flow to +15%: CausalTwin and the ground truth both show a substantial reduction, while the correlation model predicts almost none.
5. **Causal graph.** Select "Compare with the simulator's true graph": every discovered link is correct (shown in green), and the cabinet has no causal path to a trip.
6. **Proof.** The **Proof** tab scores both models against the ground truth. Averaged over both incidents, CausalTwin's error for the two effective fixes is about 4 percentage points, against about 23 for the correlation model (see [Results](#results)).

A conventional failure model can say "the motor will probably trip in the next hour". It cannot say whether turning down the line, opening the coolant valve or cooling the electrical cabinet would actually help, because it only knows which readings move together. CausalTwin learns *what causes what* from the plant's own data, simulates interventions on that causal model, and recommends the cheapest change that brings the risk under a target, with an honest measure of how sure it is.

```
Instead of:  "Motor temperature indicates 73% failure probability."
CausalTwin:  "Increase coolant flow by 15.9%: trip risk over the next hour falls from 73% to 39%.
              Cooling the cabinet or damping vibration: negligible effect, no causal path to a trip."
```

## Results

Everything below is reproduced by `python run_demo.py` and `python robustness_check.py`. Because the plant is simulated, every claim is checked against a known ground truth.

**The twin predicts intervention effects; the correlation model does not.** Average change in next-hour trip risk at 12 high-risk moments across two incidents (percentage points):

| Intervention | Real effect | CausalTwin | Correlation model | CausalTwin error | Correlation model error |
|---|---|---|---|---|---|
| Reduce line load 10% | −24.7 | −25.0 | −17.0 | 3.9 | 23.0 |
| Increase coolant flow 15% | −23.7 | −24.6 | −7.6 | 4.1 | 23.5 |
| Cool the electrical cabinet 20% | 0.0 | 0.0 | −5.3 | 0.0 | 5.8 |
| Damp vibration 30% | 0.0 | 0.0 | −0.1 | 0.0 | 0.2 |

At the day-8 incident the correlation model claims that cooling the cabinet cuts trip risk by 9 points on average. In reality it does nothing: cabinet temperature only *follows* the outside air, which also heats the motor.

**Recommendations hold up in the real (simulated) plant.** Target: risk below 40% in the next hour.

| Incident | Risk now (twin / real) | Recommended plan | Real risk after the plan |
|---|---|---|---|
| Day 8 | 88% / 80% | Reduce line load 3.8% and increase coolant flow 28.6% | 28% |
| Day 14 | 73% / 66% | Increase coolant flow 15.9% | 37% |

**It explains why the risk is high, and the explanation is checked.** The twin shares out the current trip risk among the root causes it found upstream of a trip (outside air temperature, line load and pump faults), each measured against its normal level: the median of the last 4 days, with the pump normally off. The shares are Shapley values, so they add up to the total. At the day-14 incident (points of next-hour trip risk):

| Root cause | Now | Normal | CausalTwin | Real (simulator) |
|---|---|---|---|---|
| Pump fault | on | off | +35.9 | +32.5 |
| Outside air temperature | 33.2 °C | 27.9 °C | +16.7 | +14.6 |
| Line load | 64.9% | 61.3% | +11.3 | +10.1 |
| Total | | | +64.0 | +57.2 |

With every root cause back at normal, the risk would be 10% (simulator: 9%). Across the 12 high-risk moments of both incidents, the twin's shares were off by 2.5 points on average, and it named the same top root cause as the simulator at all 12. The usual alarm view, which flags the most abnormal reading, pointed at a root cause at only 5 of the 12 moments (coolant flow, an intermediate step, at 4; motor temperature or vibration, both symptoms, at 3), and at the true top root cause at 4.

**Causal discovery is accurate.** On the demo plant the discovered graph matches the true one exactly at both incidents (7 of 7 and 8 of 8 links, no false links). Across 6 different random plants and 24 learning windows: precision 96.7%, recall 98.9% (180 true links).

**The graph updates itself.** On day 10 the coolant pump starts wearing out, so heavy load begins to starve the coolant loop. The new link *line load → coolant flow* is detected about 12 hours later, and from then on the recommendation accounts for it.

## How the problem statement maps to the project

| Expected output | Where it lives |
|---|---|
| Ingest heterogeneous time-series and event data | `causaltwin/ingest.py` merges a 1-minute historian with gaps, a 5-minute weather feed and an irregular event log (pump faults, trips) onto one timeline, carrying values forward only |
| Discover causal relationships; separate correlation from causation | `causaltwin/discovery.py`: time-lagged conditional-independence tests (PCMCI-style for rare events) |
| Dynamic causal graph | `CausalTwinEngine` rebuilds the graph every 6 hours on a sliding 4-day window; `graph_history` tracks links appearing and fading |
| What-if simulator and downstream effects | `causaltwin/twin.py`: one model per variable wired by the graph; interventions use the do-operator and ripple through every descendant |
| Determine why it is failing | `causaltwin/rootcause.py`: finds the root causes upstream of a trip in the discovered graph and shares out the current risk among them (Shapley values over do-interventions on the twin), with each cause's causal path and the symptoms named; `evaluate.py` checks the shares against the simulator |
| Smallest intervention recommendation | `causaltwin/planner.py`: bisection over each lever and pairs of levers, ranked by cost; optional robust mode |
| Confidence and explanation layer | Block-bootstrap confidence for every link, an ensemble of bootstrap twins for risk intervals, and plain-language explanations naming the causal path and its weakest link |
| Demonstration | `app.py` (Streamlit dashboard), `run_demo.py` (command line), `results/` (charts and tables) |

## How it works

```mermaid
flowchart LR
    A[Historian, weather feed, event log] --> B[Align onto 1-minute grid]
    B --> C[Causal discovery on sliding window]
    C --> D[Causal graph + bootstrap confidence]
    D --> E[Digital twin: one model per variable]
    E --> F[What-if simulation with do-operator]
    F --> G[Smallest-intervention search]
    G --> H[Plan + risk interval + explanation]
```

1. **Ingest.** Feeds arriving at different rates are merged onto one per-minute table. Short sensor gaps are filled forward, pump faults become an on/off state, and trips become per-minute events.
2. **Discover.** For each variable Y and candidate cause X, the question is: *knowing the system one minute ago, does X still help predict Y once the other causes are accounted for?* Time order fixes the arrow's direction. Continuous sensors are tested against all other candidates at once (least squares with HC3 robust errors). Rare events (trips, pump faults) are tested with likelihood-ratio tests on a logistic model, after a PCMCI-style shortlist, because testing a handful of trips against everything has no power.
3. **Confidence.** Discovery is repeated on 20 block-bootstrap resamples (blocks keep the time structure). A link's confidence is the share of runs that find it. A twin is also fitted to each resample, so risk predictions come with an interval that covers uncertainty in both the graph and the link strengths.
4. **Twin.** Each variable gets a small model on its discovered causes: linear with resampled residuals for sensors, logistic for events. Rolling them forward 60 minutes, 300 times, gives the chance of at least one trip.
5. **Intervene.** A what-if holds a variable at a percentage of its natural value for the whole hour, and everything downstream reacts. The correlation model, in contrast, edits one input and re-predicts with every other reading frozen.
6. **Plan.** For each lever the planner bisects for the smallest change that meets the target, then tries pairs of levers and ranks plans by a relative cost (lost output for load, pump energy for coolant). Robust mode plans on the 80th percentile of the bootstrap twins instead of their average.

## Quick start

Requires Python 3.10 or newer.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python run_demo.py            # the full story in the terminal (under a minute), charts in results/
streamlit run app.py          # interactive dashboard at http://localhost:8501
python tests/test_pipeline.py # end-to-end checks against the ground truth
```

In the dashboard, use the Jump to incident buttons in the sidebar to see the staged incidents, try interventions in the What-if lab, and open the Proof tab for the scorecard.

## Using your own data

`align_feeds(historian, weather, events)` accepts any plant whose sensors come with timestamps and whose events are logged as `pump_fault_start`, `pump_fault_end` and `trip`. To use different variables, change `VARIABLES`, `BINARY` and `OUTCOME` in `causaltwin/plant.py` and the levers in `causaltwin/planner.py`. Discovery, the twin and the planner do not depend on the simulator; only the Proof tab and the ground-truth checks do.

## Project structure

```
app.py                  Streamlit dashboard
run_demo.py             command-line walkthrough, writes results/
robustness_check.py     discovery accuracy over several random plants
causaltwin/
  plant.py              simulated plant with a known causal graph (ground truth)
  ingest.py             heterogeneous feeds -> aligned per-minute table
  discovery.py          time-lagged causal discovery + bootstrap confidence
  twin.py               structural models, do-interventions, Monte Carlo risk
  planner.py            smallest-intervention search and explanations
  rootcause.py          root-cause attribution: why the risk is high right now
  baseline.py           correlation-only model used for comparison
  engine.py             sliding-window refits and risk timeline
  evaluate.py           scoring against the ground truth
tests/test_pipeline.py  end-to-end checks
docs/HOW_IT_WORKS.md    plain-language guide to the method
```

## Assumptions and limitations

- **Simulated data.** The plant is simulated so that the true causal graph and the true effect of every intervention are known, which is what makes the evaluation possible. The two overheating incidents are staged (a demand spike followed by a pump fault) and happen after the twin's last refit, so it has not trained on them.
- **Causes act with a delay of at least one sampling step,** all important variables are measured, and the plant is roughly stable within one 4-day window. A hidden common cause would produce false links; during a regime change the graph is briefly uncertain.
- **Relationships are modelled as linear (sensors) or logistic (events).** Strongly nonlinear plants would need a nonlinear independence test and nonlinear node models.
- **Rare events are the weakest point.** With only a handful of trips in a window, the link to the trip has lower bootstrap confidence, and the dashboard says so.
- **The twin is somewhat conservative:** in these runs it put the current risk 6–8 points above the true value.
- **Lever costs are assumed weights** and would come from the plant's operators in practice.
- **Root-cause shares depend on what counts as "normal"** (here, the 4-day median, with the pump normally off). Against a different baseline, such as a design value, the shares would differ.

## Technology and credits

Python, NumPy, pandas, scikit-learn (the gradient-boosting baseline), NetworkX (paths in the graph), Matplotlib (report charts), Streamlit (dashboard) and Altair (root-cause chart). Causal discovery and the twin are implemented from scratch in NumPy. The rare-event discovery stage follows the two-stage idea of PCMCI: J. Runge et al., *Detecting and quantifying causal associations in large nonlinear time series datasets*, Science Advances 5(11), 2019. Interventions follow Pearl's do-operator.

**AI assistance:** this project was developed with AI-assisted coding (Claude by Anthropic), as permitted by the SNH'26 rules on AI tools.
