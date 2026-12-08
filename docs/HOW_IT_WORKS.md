# How CausalTwin works: a plain-language guide

This guide explains every part of the project without assuming a background in statistics. Read it top to bottom once, then run the demo.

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

### 8. Explain why the risk is high (`rootcause.py`)

An alarm says the risk is high; the next question is *why*. Follow the arrows backwards from "trip". The variables where those chains start are the **root causes**: outside air temperature, line load and pump fault. Motor temperature and vibration are *symptoms*: they show the problem but do not start it.

For each root cause, "normal" is its median over the 4-day learning window (the pump is normally off). The twin then asks "what would the risk be if these causes were back at normal?" for every combination of them, and splits the difference fairly between the causes (the *Shapley value*). The shares add up to the total, and a negative share means a cause is currently helping, such as cool night air.

The simulator answers the same questions, so the explanation can be checked: at 12 high-risk moments, the twin's shares were off by 2.5 points on average, and it named the same main cause every time.

## Words you will hear

- **Causal graph:** a map of arrows, each meaning "directly causes".
- **Confounder:** a hidden common cause of two things (outside air for cabinet temperature and motor temperature).
- **Intervention / do-operator:** actively setting a variable, rather than just observing it.
- **Conditioning:** asking whether X still matters once other variables are known.
- **p-value:** how surprising a link would be if it did not exist; small means real.
- **Bootstrap:** repeating an analysis on resampled data to see how stable the answer is.
- **Monte Carlo:** running many random futures and counting outcomes.
- **Digital twin:** a model of a real system that you can experiment on safely.
- **Root cause:** where a chain of causes leading to a trip starts; nothing else in the graph causes it.
- **Symptom:** a reading that shows the problem but does not start it (motor temperature, vibration).
- **Shapley value:** a fair way to split a total between contributors that interact: each one's average contribution over every order in which they could be added.

## Dashboard tour (`streamlit run app.py`)

- **Sidebar:** pick the seed, switch pump wear on or off, move through time (day 8 and day 14 end in incidents), and set the acceptable risk.
- **Monitor:** both models' risk over the last 24 hours and the current readings.
- **Recommendation:** the cheapest plan, its 90% risk range, the share of twins meeting the target, why it works, and what reality says.
- **Root cause:** why the risk is high right now: each root cause's share in points (orange raises the risk, teal lowers it), its causal path, the symptoms, the simulator's own breakdown, and the "most abnormal readings" a conventional alarm would show.
- **What-if lab:** move the sliders and compare three answers: CausalTwin, the correlation model, and the simulator's ground truth. Watch the motor temperature forecast and the downstream effects.
- **Causal graph:** the discovered arrows with their bootstrap confidence. Tick "compare with the true graph" to colour them correct or false. Below, link strengths over time show the pump-wear link appearing.
- **Proof:** average error of both models' what-if predictions at alert moments.
- **Data:** the three raw feeds and the aligned table.
