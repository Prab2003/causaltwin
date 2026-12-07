# How CausalTwin works: a plain-language guide

This guide explains every part of the project without assuming a background in statistics. Read it top to bottom once, run the demo, then come back to the "Questions judges may ask" section.

## The idea in one minute

Ice cream sales and drowning both rise in summer. They are *correlated*, but banning ice cream would not prevent drowning, because hot weather *causes* both.

Factories have the same trap. In our simulated plant, the electrical cabinet gets hot on the same afternoons the motor trips. A normal AI notices this and suggests cooling the cabinet. That would do nothing: hot outside air heats both the cabinet and the motor, and only the motor's heat causes trips.

CausalTwin learns which arrows are real (*what causes what*), then uses those arrows to answer "what happens if I change this?" before anyone touches the real machine.

## The simulated plant (`causaltwin/plant.py`)

We simulate a motor with a cooling loop, minute by minute, for 14 days. Because we wrote the rules, we know the right answers and can check whether CausalTwin finds them.

| Variable | What it is | Role |
|---|---|---|
| outside air temperature | Daily cycle, hottest at 15:00 | Nobody controls it |
| line load | How hard the line runs (%) | **Lever** (operator can reduce it) |
| coolant flow | Litres per minute through the motor | **Lever** (operator can increase it) |
| pump fault | Coolant pump temporarily failing | Event nobody controls |
| motor temperature | Heats up with air, load; cools with coolant | The real cause of trips |
| vibration | Rises when the motor is hot | Symptom only (a trap) |
| cabinet temperature | Follows the outside air | Shadow only (a trap) |
| line voltage | Random noise | Irrelevant |
| trip | The failure we want to prevent | Outcome |

The true arrows: outside air → motor temperature, line load → motor temperature, coolant flow → motor temperature, pump fault → coolant flow, motor temperature → vibration, outside air → cabinet temperature, motor temperature → trip. From day 10 the pump wears out, which adds one more arrow: line load → coolant flow (heavy load now starves the coolant loop).

Two overheating incidents are staged on purpose, peaking at the end of day 8 and day 14: the line load goes up, then the coolant pump faults. They happen after the twin's last rebuild, so it has to react to something it has not trained on.

## Step by step through the code

### 1. Ingest the messy data (`ingest.py`)

Real plants never give you one clean table. Ours produces three feeds:

- a plant historian with every sensor once a minute, with a few gaps;
- a weather feed every 5 minutes;
- an event log with irregular timestamps ("pump fault started 14:07:23", "trip 14:31:05").

`align_feeds` puts everything on one per-minute timeline. Gaps and the slower weather feed are filled by carrying the last known value *forward*, never backward, so no row secretly uses information from the future.

### 2. Discover the causes (`discovery.py`)

For every variable Y, and every candidate cause X, we ask one question:

> Knowing everything about the plant one minute ago, does X *still* help predict Y now?

Why this works:

- **Time gives the direction.** A cause comes before its effect, so the arrow can only point from the past to the present.
- **"Still" removes fake links.** Cabinet temperature predicts motor temperature on its own, because both follow the outside air. Once we also know the outside air temperature, cabinet temperature adds nothing, so the link is dropped. This is called *conditioning*, and it is how we separate correlation from causation.

"Helps predict" is decided with a statistical test that gives a **p-value**: the chance of seeing a link this strong if there were really no link. We keep a link only if that chance is below 0.1% (0.001), or below 1% for links into the trip itself, because trips are rare and missing their cause would hide every useful fix.

There are two testing strategies, because the data differ:

- **Sensors** have thousands of useful minutes, so each candidate is tested against all the others at once (a regression with robust error bars).
- **Trips and pump faults** are rare (a dozen in four days). Testing a rare event against everything at once has almost no power, so we first shortlist candidates that survive tests against the strongest few rivals, then confirm the survivors. This two-stage idea comes from a published method called PCMCI (Runge et al., 2019).

**Confidence.** We repeat discovery 20 times on resampled data (whole 2-hour blocks are resampled, so the time structure stays intact). A link found in 19 of 20 runs gets 95% confidence. This is the *bootstrap*.

### 3. Build the twin (`twin.py`)

Once we have the arrows, each variable gets its own small model that predicts it from its causes one minute earlier: a straight-line model for sensors, a probability model (logistic) for trips and faults.

To forecast, we roll all the models forward minute by minute for an hour, adding realistic noise, and do that 300 times. The share of the 300 futures with at least one trip is the **trip risk**. This is called a *Monte Carlo simulation*.

**Intervening** means holding a variable at, say, 93% of what it would naturally be for the whole hour. Everything *downstream* of it reacts automatically, because the models are chained by the arrows. This is the *do-operator* from causal inference. The same random numbers are reused for "with change" and "without change", so the difference comes from the intervention alone.

The 20 bootstrap runs each produce their own twin. Asking all 20 the same question gives a range of answers, which becomes the 90% interval shown next to every prediction.

### 4. Recommend the smallest fix (`planner.py`)

The planner has four candidate actions: reduce line load, increase coolant flow, cool the electrical cabinet, and add vibration damping. For each one it searches for the smallest change that brings the risk below the target. It uses *bisection*: try halfway, then halfway again, about seven times. It also tries pairs of actions and ranks every plan by cost (1 point per % of load, since that is lost output; 0.5 per % of coolant, since that is pump energy).

Actions that cannot move the risk are reported as negligible, with the reason: no causal path to a trip.

**Robust mode** asks for a change that meets the target in at least 80% of the bootstrap twins, not just on average. It is slower but safer.

### 5. The comparison model (`baseline.py`)

This is how most predictive-maintenance AI is built: a gradient-boosting model trained to answer "will it trip in the next hour?" from current readings. To ask it a what-if, you edit one input and predict again, with every other reading frozen. That freezing is the flaw: when you raise coolant flow, the real motor cools down, but the model still sees the old motor temperature.

### 6. Keep it up to date (`engine.py`)

Every 6 hours the engine rebuilds the graph and the twin from the most recent 4 days. That is what makes the graph *dynamic*: when the pump starts wearing out on day 10, the new arrow from line load to coolant flow appears within about 12 hours.

### 7. Check against the truth (`evaluate.py`)

Because the plant is simulated, we can apply any intervention to the *real* plant and see what actually happens. The Proof tab and `run_demo.py` compare CausalTwin and the correlation model against that truth.

## Words you will hear

- **Causal graph:** a map of arrows, each meaning "directly causes".
- **Confounder:** a hidden common cause of two things (outside air for cabinet temperature and motor temperature).
- **Intervention / do-operator:** actively setting a variable, rather than just observing it.
- **Conditioning:** asking whether X still matters once other variables are known.
- **p-value:** how surprising a link would be if it did not exist; small means real.
- **Bootstrap:** repeating an analysis on resampled data to see how stable the answer is.
- **Monte Carlo:** running many random futures and counting outcomes.
- **Digital twin:** a model of a real system that you can experiment on safely.

## Dashboard tour (`streamlit run app.py`)

- **Sidebar:** pick the seed, switch pump wear on or off, move through time (day 8 and day 14 end in incidents), and set the acceptable risk.
- **Monitor:** both models' risk over the last 24 hours and the current readings.
- **Causal graph:** the discovered arrows with their bootstrap confidence. Tick "compare with the true graph" to colour them correct or false. Below, link strengths over time show the pump-wear link appearing.
- **What-if lab:** move the sliders and compare three answers: CausalTwin, the correlation model, and the simulator's ground truth. Watch the motor temperature forecast and the downstream effects.
- **Recommendation:** the cheapest plan, its 90% risk range, the share of twins meeting the target, why it works, and what reality says.
- **Proof:** average error of both models' what-if predictions at alert moments.
- **Data:** the three raw feeds and the aligned table.

## Questions judges may ask

**Why not just use feature importance from the ML model?**
Feature importance tells you what *predicts* the outcome, not what *changes* it. In our day-8 test the correlation model claimed that cooling the electrical cabinet would cut trip risk by about 9 points on average. In reality it changes nothing, because the cabinet only follows the outside air.

**How do you know the arrows point the right way?**
Every test compares a variable one minute ago with another variable now. The future cannot cause the past, so direction comes from time order.

**What if two sensors are almost copies of each other, like vibration and motor temperature?**
Then the data can barely tell them apart, especially with few trips. That is why rare events use the two-stage shortlist, and why every link shows its bootstrap confidence. The motor → trip link was found in 80–100% of runs.

**Why simulated data?**
With real data nobody knows the true causes, so you cannot prove the system is right. Simulation gives an answer key. The engine itself does not depend on the simulator: give `align_feeds` real feeds and everything except the ground-truth checks works the same.

**What are the main assumptions?**
Causes act with at least a one-minute delay, important variables are measured (no hidden common causes), relationships are roughly linear for sensors, and the plant is stable within one 4-day window. These are in the README's limitations section.

**How accurate is it?**
Across 6 different random plants and 24 windows, discovery had 96.7% precision and 98.9% recall. The twin's what-if errors averaged about 4 points, against about 23 for the correlation model. The recommended plans brought real risk to 28% and 37% against a 40% target.

**Does it scale?**
Discovery takes about 0.2 seconds for 9 variables and 5,760 minutes; the full bootstrap about 4 seconds. Cost grows with the number of variables, but each variable's tests are independent of the others, so they can run in parallel on more machines.

**What would you do next?**
Nonlinear independence tests, detecting hidden common causes, plugging in a real dataset, and learning lever costs from operators.

**Did you use AI?**
Yes, AI-assisted coding is allowed under the rules and is disclosed in the README. Be ready to explain any file using this guide.

## Demo video script (under 5 minutes)

1. **0:00–0:30, the problem.** "Most AI can predict a failure. It can't tell you what to change. Here's why that matters." Show the problem statement's example sentence.
2. **0:30–1:15, the trap.** Dashboard at day 8, What-if lab: set cabinet temperature to −20%. The correlation model says the risk drops; ground truth says nothing happens. Then set coolant flow +15%: the twin and the truth agree.
3. **1:15–2:00, the graph.** Causal graph tab, tick "compare with true graph": all arrows green. Explain conditioning with the cabinet example in one sentence.
4. **2:00–2:45, the recommendation.** Move to day 14. Recommendation tab: read the plan, its range, why it works, and the ground-truth check.
5. **2:45–3:30, the graph learns.** Show the link-strength chart: the line load → coolant flow arrow appears after the pump starts wearing out, and the day-14 recommendation reflects it.
6. **3:30–4:15, proof.** Proof tab bar chart and the README results table: about 4 points of error versus about 23.
7. **4:15–4:45, limits and next steps.** Simulated data, the assumptions, what you would build next.

## Submission checklist

- Push the folder to a **public** GitHub repository (in VS Code: Source Control, then "Publish to GitHub").
- Record the demo video, upload it (YouTube unlisted or Google Drive with link sharing on) and test the link in a private browser window.
- Make the presentation following the official PPT format, export to PDF, put it on Google Drive with "Anyone with the link can view".
- Fill in the submission form before the deadline and keep a screenshot of the confirmation.
