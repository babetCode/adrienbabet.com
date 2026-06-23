---
date: '2025-09-20T00:25:32-06:00'
draft: true
title: 'Sensorimotor Synchronizer'
---

This page is meant to demonstrate sensorimotor synchronization (SMS)—the ability to align actions with external events. The tool introduces a 150 ms delay between your click and the box changing color. Over repeated clicks, the brain unconsciously adapts sensory calibration timing to compensate for the delay.

<!--more-->

Once the delay is removed, if you've been sufficiently primed, the box will subtly appear to change color just before before the click. Then, your brain will recalibrate to this new timing and the effect will fade. This showcases how our brains continuously predict and adjust timing to keep perception and action in sync.

<div id="sms">
<button id="startBtn" type="button">Start Experiment</button>
<button id="restartBtn" type="button" disabled>Restart</button>
<div>Click Count: <span id="counter">0</span></div>
<div id="flash">Click "Start Experiment" to begin</div>
</div>

<script>
let delay = 150; // ms for adaptation phase
let adaptation = true;
let pressCount = 0;
let running = false;

const flashBox = document.getElementById('flash');
const startBtn = document.getElementById('startBtn');
const restartBtn = document.getElementById('restartBtn');
const counterEl = document.getElementById('counter');

function setMessage(msg) {
  flashBox.textContent = msg;
}

function flash() {
  flashBox.style.background = 'yellow';
  setTimeout(() => {
    flashBox.style.background = 'grey';
    setMessage(adaptation ? 'Adaptation phase: keep clicking this box for 50 clicks' : 'Test phase: keep clicking');
  }, 100);
}

startBtn.addEventListener('click', () => {
  running = true;
  pressCount = 0;
  adaptation = true;
  delay = 150;
  counterEl.textContent = pressCount;

  startBtn.blur();
  startBtn.disabled = true;
  restartBtn.disabled = false;

  setMessage('Adaptation phase: click this box');
});

restartBtn.addEventListener('click', () => {
  running = false;
  pressCount = 0;
  adaptation = true;
  delay = 150;
  counterEl.textContent = pressCount;

  startBtn.disabled = false;
  restartBtn.disabled = true;

  setMessage('Click "Start Experiment" to begin');
});

flashBox.addEventListener('pointerdown', () => {
  if (!running) return;

  pressCount++;
  // Delay both the flash and the counter update
  setTimeout(() => {
    flash();
    counterEl.textContent = pressCount;
  }, delay);
//   counterEl.textContent = pressCount;
//   setTimeout(flash, delay);

  if (adaptation && pressCount > 50) {
    delay = 0; // switch to test phase
    adaptation = false;
    setMessage('Test phase: keep clicking');
  }
});
</script>

<style>
#flash {
  width: 100%;
  height: 20em;
  margin: 20px auto;
  background: grey;
  display: flex;
  align-items: center;
  justify-content: center;
  text-align: center;
  font-family: sans-serif;
  font-size: 16px;
  padding: 10px;
  cursor: pointer;
  user-select: none;
}
button {
  display: block;
  margin: 10px auto;
  padding: 10px 20px;
  font-size: 16px;
}
#sms {
  text-align: center;
  font-family: sans-serif;
  margin-bottom: 10px;
}
#startBtn, #restartBtn {
  display: inline-block;
  background-color: #007BFF;
  color: #fff;
  padding: 10px 15px;
  border: none;
  border-radius: 4px;
  font-size: 16px;
  cursor: pointer;
  transition: background-color 0.3s ease;
}
#startBtn:hover, #restartBtn:hover {
  background-color: #0056b3;
}
</style>

I made this after recommending to someone that they try a sonsorimotor synchronization experiement. I then realized I could not find any simple click-and-go demos to demostrate this. The best I could find was <a href="https://computational-audition.gitlab.io/repp/index.html" target="_blank">REPP documentation</a> on how to set up their tool in a python venv. REPP is a great tool, but I made this because I wanted a working example I could immediately link to. If you know of any other tools out there, let me know. I would love to see them and what features they've integrated.

If you'd like to dive deeper into SMS, here are some sources I used, they're pretty cool:
- <a href="https://doi.org/10.3758/s13428-021-01722-2" target="_blank">REPP: A robust cross-platform solution for online sensorimotor synchronization experiments</a>
- <a href="https://doi.org/10.3389/fnhum.2012.00235" target="_blank">The critical events for motor-sensory temporal recalibration</a>
- <a href="https://doi.org/10.1007/s00221-022-06407-6" target="_blank">Mistakes strengthen the temporal binding effect in the context of goal-directed actions</a>
