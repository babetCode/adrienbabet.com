---
title: Balance Under Sensory Conflict
subtitle: How standing balance re-weights vision and proprioception
description: Force-plate centre-of-pressure recordings from the Human Balance Evaluation Database, turned into sway, frequency and diffusion measures, to test whether closing the eyes costs more when standing on foam.
---

A signal-processing project on the [Human Balance Evaluation Database](https://physionet.org/content/hbedb/1.0.0/) {cite:p}`santos2016,pollard2026`. It turns {term}`force plate` recordings of the {term}`centre of pressure` into sway, frequency and diffusion measures. Then it tests whether closing the eyes costs more when standing on foam, which is the signature of {term}`sensory re-weighting`.

Choose a person below and every figure on this page follows. The figures show all 163 people and 1,930 trials of the dataset, measured in advance with this page's own code. To analyse your own selection of trials in the browser instead, use **Load HBEDB files…** (see [](#sec-dataset)).

```{anywidget} ../../static/widgets/balance/balance.mjs
:css: ../../static/widgets/balance/balance.css
{ "view": "controls" }
```

:::{figure}
:label: fig-statokinesigrams

```{anywidget} ../../static/widgets/balance/balance.mjs
:css: ../../static/widgets/balance/balance.css
{ "view": "statokinesigrams" }
```

{term}`Statokinesigrams <statokinesigram>` for one person, one trial per condition (the repetition with the median sway area), all on the same scale. The {term}`mediolateral` position runs across and the {term}`anteroposterior` position runs up, in cm with the mean removed. The dark outline is the 95% {term}`prediction ellipse`. Across the dataset, standing on foam enlarges the path far more than closing the eyes does, and closing the eyes costs more on foam ([](#sec-results)).
:::

:::{figure}
:label: fig-cop-time

```{anywidget} ../../static/widgets/balance/balance.mjs
:css: ../../static/widgets/balance/balance.css
{ "view": "timeseries" }
```

The two components of the {term}`centre of pressure` (COP) in the chosen trial, in cm with the mean removed, shown at 25 Hz. Slow drifts carry most of the area; fast corrections carry most of the path length and velocity.
:::

## What this person's trials show

```{anywidget} ../../static/widgets/balance/balance.mjs
:css: ../../static/widgets/balance/balance.css
{ "view": "person-table" }
```

:::{figure}
:label: fig-diffusion

```{anywidget} ../../static/widgets/balance/balance.mjs
:css: ../../static/widgets/balance/balance.css
{ "view": "diffusion" }
```

{term}`Stabilogram diffusion analysis`: {term}`mean square displacement` against time lag (log–log), averaged over the repetitions in each condition. The kink is the critical point, where short-term, persistent drift gives way to long-term, corrective control; dots mark it for each condition.
:::

:::{figure}
:label: fig-spectrum

```{anywidget} ../../static/widgets/balance/balance.mjs
:css: ../../static/widgets/balance/balance.css
{ "view": "spectrum" }
```

{term}`Power spectral density` of the anteroposterior COP by {term}`Welch's method`, averaged over the repetitions in each condition.
:::

## Across people

```{anywidget} ../../static/widgets/balance/balance.mjs
:css: ../../static/widgets/balance/balance.css
{ "view": "cohort-summary" }
```

:::{figure}
:label: fig-cohort-areas

```{anywidget} ../../static/widgets/balance/balance.mjs
:css: ../../static/widgets/balance/balance.css
{ "view": "cohort-areas" }
```

Sway area by condition and age group. Each dot is one person's mean 95% ellipse area (log scale); bars mark the group medians. Click a dot to open that person above.
:::

:::{figure}
:label: fig-romberg

```{anywidget} ../../static/widgets/balance/balance.mjs
:css: ../../static/widgets/balance/balance.css
{ "view": "romberg" }
```

Closing the eyes costs more on foam. The {term}`Romberg quotient` on the firm surface and on foam for each person (thin lines), with the median (thick). Lines that rise mean vision mattered more once {term}`proprioception` was degraded.
:::

(sec-sex)=
### Is sway more variable in women or in men?

```{anywidget} ../../static/widgets/balance/balance.mjs
:css: ../../static/widgets/balance/balance.css
{ "view": "sex-table" }
```

Between-person spread is the standard deviation of log ellipse area. Its {term}`p-value` compares absolute deviations from each group's median (a Brown–Forsythe-style test using the {term}`Mann–Whitney U test`). Trial CV is the median within-person {term}`coefficient of variation` across repetitions.

## Balance is a sensor-fusion problem, and this dataset perturbs the senses one at a time

Standing still depends on combining vision, {term}`proprioception` from muscles and joints, and cues from the {term}`vestibular system`: a {term}`sensor fusion` problem. Closing the eyes removes vision. Standing on foam degrades the ankle and foot information that proprioception relies on. If the nervous system shifts weight toward whichever sense is still reliable, then removing vision should cost more when proprioception is already degraded. In other words, the Romberg quotient should grow on foam. That interaction is a central idea in models of sensory re-weighting in posture {cite:p}`peterka2002`, and it is what this project measures.

Robert Scheidt's work asks the same question of the arm. When visual feedback of hand-path errors was removed, people stopped correcting the initial direction errors caused by perturbations, yet still adapted using proprioception alone {cite:p}`scheidt2005`. With both senses available, adaptation to unpredictable spring-like loads matched vision-only performance even though proprioceptive estimates were only about 47% noisier: vision dominated {cite:p}`judkins2014`. During wrist stabilization in the scanner, errors grew faster without vision or with incongruent vision. When visual fidelity was poor, brain activity tracked proprioceptive rather than visual errors {cite:p}`suminski2022`.

His lab also builds substitutes for a lost sense:
- Vibrotactile feedback of limb state or of position error helped people stabilise and reach without vision, with error encoding working better {cite:p}`krueger2017`.
- A two-dimensional vibrotactile display improved reaching precision {cite:p}`risi2019`.
- About ten hours of training brought feedback-guided reaching to match or beat reaching guided by proprioception alone {cite:p}`shah2023`.
- Tendon vibration improved arm stability in unstable workspaces after stroke {cite:p}`conrad2015`.

A review with Sainburg treats stopping and stabilising as a control problem of its own {cite:p}`jayasinghe2022`. Quiet stance on foam with the eyes closed is the postural version of that unstable, under-sensed workspace.

(sec-dataset)=
## The dataset is 1,930 force-plate trials from 163 people

:::{aside}
**Dataset at a glance**

Source
: PhysioNet, Human Balance Evaluation Database v1.0.0

Size
: 163 people, 1,930 trials, 356 MB

Licence
: Open Data Commons Attribution v1.0

Signals
: Forces, moments, COPx (AP), COPy (ML)

Rate
: 100 Hz, 60 s per trial

Conditions
: Eyes open/closed × firm/foam, 3 each

Format
: WFDB format 32, plus the BDSinfo table
:::

The Human Balance Evaluation Database {cite:p}`santos2016,pollard2026` holds 60-second recordings of quiet standing from 163 people aged 18 to 85: 87 younger than 60 and 76 aged 60 or older.

Each person stood in the same posture:
- barefoot, with arms at the sides
- feet at 20°, with heels 10 cm apart
- looking at a target 3 m away

They did this in four conditions, three times each in random order: eyes open or closed, on the rigid platform or on a 6-cm foam pad. A {term}`force plate` sampled forces, moments and centre of pressure at 100 Hz, low-passed at 10 Hz with a zero-lag filter. COPx is anteroposterior and COPy mediolateral, both in centimetres. A companion table gives age, sex, falls in the past year and clinical balance scores.

The figures on this page load results computed in advance from the whole dataset: every trial's measures, and each person's traces and curves. `make balance-data` in [this site's repository](https://github.com/babetCode/adrienbabet.com) runs the same code as this page over all 1,930 trials to produce them.

To analyse trials yourself, in your browser:
1. Download [BDSinfo.txt](https://physionet.org/content/hbedb/1.0.0/BDSinfo.txt).
2. Download the `.hea` and `.dat` pair of each trial you want. One person is twelve trials, for example [BDS00001](https://physionet.org/content/hbedb/1.0.0/BDS00001.hea) to BDS00012.
3. Choose all the files at once with **Load HBEDB files…**.

The trial table supplies each trial's condition and person. **Back to the full dataset** restores the precomputed results.

## The pipeline computes six families of measures

1. **Read WFDB format 32.** Each channel has a very large gain and a baseline that can exceed the 32-bit range, so the conversion $(d - \text{baseline})/\text{gain}$ is done in double precision. COPx and COPy are selected by name and their means removed.
2. **Sway magnitude.** This step computes the RMS distance on each axis, the mean velocity (path length divided by duration) and the 95% {term}`prediction ellipse` {cite:p}`prieto1996`:

   $$
   \text{area} = \pi \, \chi^2_{0.95,\,2} \sqrt{\lambda_1 \lambda_2}, \qquad \chi^2_{0.95,\,2} = 5.991
   $$ (eq-ellipse)

   where $\lambda_1, \lambda_2$ are the {term}`eigenvalues <eigenvalue>` of the COP {term}`covariance matrix`.
3. **Frequency content.** A {term}`Welch <welch's method>` spectrum with 20.48-s Hann segments gives the median and 95% power frequencies between 0.05 and 5 Hz. These are the frequencies below which half and 95% of the sway power lies.
4. **Stabilogram diffusion.** For lags $\Delta t = k / f_s$ from 0.01 to 10 s,

   $$
   \langle \Delta r^2 \rangle(\Delta t) = \frac{1}{N - k} \sum_{i=1}^{N-k} \left[ (x_{i+k} - x_i)^2 + (y_{i+k} - y_i)^2 \right]
   $$ (eq-msd)

   Straight lines are fitted over 0.02–0.5 s and over 2–10 s:
   - The linear slopes give diffusion coefficients $D = \text{slope}/2$.
   - The log–log slopes give {term}`scaling exponents <scaling exponent>` $H = \text{slope}/2$. Above 0.5 the sway is persistent; below 0.5 it is anti-persistent.
   - The lines' intersection is the critical time {cite:p}`collins1993`.
5. **Sensory contrasts.** For each person, the repetitions are averaged. The {term}`Romberg quotient` (eyes closed ÷ open) is computed on each surface, along with the foam ratio (foam ÷ firm).
6. **Cohort statistics.** Within-person contrasts use {term}`Wilcoxon signed-rank tests <wilcoxon signed-rank test>`, including the interaction (Romberg quotient on foam versus firm). Younger and older groups are compared with the {term}`Mann–Whitney U test`. Spread and trial-to-trial variability are compared between women and men.

## How work from the three labs shaped the design

### Robert Scheidt: weigh the senses, then substitute for the weak one

The four-condition contrast is the posture analogue of Scheidt's visual and proprioceptive manipulations in reaching {cite:p}`scheidt2005,judkins2014,suminski2022`. His vibrotactile work {cite:p}`krueger2017,risi2019,shah2023` suggests the obvious next experiment for this pipeline: whether supplemental feedback shrinks the eyes-closed, foam condition toward the eyes-open one.

### Ryan McGinnis: sway from wearables, checked against a force plate

McGinnis's group validated {term}`postural sway` measured by a chest-worn accelerometer against a force platform in people with MS. They found that 5 of 15 features correlated significantly, and that individualised distributions detected more clinical differences than single recordings {cite:p}`meyer2023`.

Measured at home, sway related moderately to self-reported balance. Fall-risk classification fell from an AUC of 0.79 in the lab to 0.51 at home, before a subject-specific clustering step raised it to 0.74 {cite:p}`meyer2024`.

Earlier, an array of inertial sensors on people crossing a balance beam, with and without a 20.5-kg load, revealed a speed-for-stability trade-off {cite:p}`cain2016`.

The force-plate measures here are the reference that such wearable measures are validated against. His how-much-data framework {cite:p}`meyer2022` is why this page reports trial-to-trial variability.

### Benjamin Smarr: is variability really sex-linked?

A long-standing assumption holds that female physiology is more variable. Smarr's work tests that assumption:
- A wavelet analysis of mice found that sex differences in variability depend on timescale {cite:p}`smarr2017`.
- Across 13,777 students' learning-system logins, men were more variable within and across individuals {cite:p}`smarr2021`.
- In six months of nightly ring temperature, women did not differ significantly from men on daily or monthly timescales {cite:p}`bruce2023`.

The diffusion analysis is itself a multi-timescale view of variability. The [sex comparison](#sec-sex) asks his question of sway: between-person spread and trial-to-trial variability, by sex, in each condition.

(sec-results)=
## What the full dataset shows

These are the results with nothing discarded at the start of each trial; the figures above update if you change that.
- **Standing on foam dominates.** The median 95% ellipse area is 2.1 cm² with eyes open on firm ground and 14.4 cm² on foam: a median foam ratio of 7.2. Closing the eyes on the firm surface adds only about 8%, to 2.3 cm². That effect is small but consistent ({term}`Wilcoxon <wilcoxon signed-rank test>` $p = 0.027$, $r = 0.20$).
- **Closing the eyes costs more on foam.** The median Romberg quotient rises from 1.06 on the firm surface to 1.23 on foam ($p < 0.001$, $r = 0.36$). It rises for 66% of the 158 people with all four conditions. This is the interaction that sensory re-weighting predicts.
- **Age shows up only on foam.** On firm ground the older group sways about as much as the younger: median area 1.05× with eyes open ($p = 0.19$) and 1.03× with eyes closed ($p = 0.80$). On foam the older group sways 1.6–1.8× as much ($p < 0.001$).
- **Women and men vary alike.** Between-person spread of log area and trial-to-trial variability are similar for women and men in every condition ($p$ from 0.35 to 0.84).

## Reading the numbers, and where they can mislead

- Sway area and velocity depend on trial length, filtering and foot position. Compare them within one protocol, not across studies.
- Foam degrades proprioception but also changes the mechanics of the base of support, so the foam ratio is not a pure sensory measure.
- The diffusion fit regions are conventions; the critical time moves if they move.
- Three repetitions per condition make trial-to-trial variability noisy for any single person.
- The sample has 116 women and 47 men, so the comparison by sex has less power for men. Five people lack a condition and are left out of the cohort statistics.
- The precomputed results are rounded to four significant figures, and the plotted traces to 20 µm at 25 Hz; the measures themselves come from the full 100 Hz recordings.
