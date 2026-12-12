---
created: 2026-12-10
subject:
  - "[[Class. Học máy + Machine learning|ML]]"
project:
  - "[[Kaggle Contest - Smart Buildings Competition]]"
status: draft
tags:
  - report
  - smart_buildings
---

## 1. Introduction

Heating, ventilation and air-conditioning (HVAC) systems must keep occupied rooms comfortable while limiting energy use and carbon emissions. A controller calibrated for one building can face different heat losses, equipment capacities and occupancy patterns at the next site. Repeating the calibration for each building makes deployment costly [5, 8]. Can a controller learn enough about a new building during operation to decide where and when to deliver heat?

We study this question in the zero-shot setting of the Smart Buildings Challenge [2, 3]. Consider two offices with the same air temperature at dawn. One retains heat in its walls, while cold surfaces in the other absorb much of the heat supplied before opening. The controller sees neither surface temperature. It also receives delayed room readings and a single headcount for the entire building. Even after people arrive, it must infer which rooms still need conditioning.

==The heat-balance controller [10] learns how rooms respond to heating. Given a shared supply temperature, it computes== ==the airflow and reheat power each room needs.== ==A public variant [12] keeps this online estimator but== ==switches between two sets of previously tuned constants according to outdoor temperature.== ==The same outdoor temperature, however, can call for different heating schedules in the two offices.==

==As Figure 1 illustrates, predicting when a room will warm up requires estimating== ==how much heat the walls and floors will absorb.== ==This creates a dilemma. Explaining unexpected cooling as heat loss to the walls can improve a prediction while masking a departure. Those explanations lead to opposite decisions. A cold wall calls for more heating, whereas an empty room can wait. For rooms that need heat, the controller must also start the boiler early enough to warm the water before people arrive.==

![Zone modeling, departure detection and preheating decisions](assets/neurips2026_hvac_fig1_introduction.png)

**Figure 1. Three decisions under partial observation.** Panels (a) and (c) illustrate limitations of the zone model and start rule in [10]. Panel (b) shows a risk of sharing an adaptive predictor with the departure detector.

We extend [10] in three ways.

1. **Adaptive zone models and comfort margins (C1).** We combine two models using recent forecast errors, restrict parameter updates to informative inputs and calibrate cold and hot margins separately.
2. **Independent departure sensing (C2).** We use a separate observer to detect abrupt changes in heat load and check inferred departures against the measured headcount drop.
3. **Morning recovery scheduling (C3).** Each air-handling unit compares heating schedules ==using estimates of heat stored in the structure, boiler warm-up and likely arrival times.==

==Our controller== ==reduced mean loss by 5.50% relative to [10]== ==on twelve buildings generated with the challenge tools and evaluated under the same six weather traces used in development.== ==The largest incremental gain came from choosing when to start heating.==
