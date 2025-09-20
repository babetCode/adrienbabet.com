---
date: '2025-09-20T00:25:32-06:00'
draft: false
title: 'Sensorimotor Synchronizer'
---

<div id="sms">
<button id="startBtn" type="button">Start Experiment</button>
<button id="restartBtn" type="button" disabled>Restart</button>
<div>Press Count: <span id="counter">0</span></div>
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
    setMessage(adaptation ? 'Adaptation phase: keep clicking this box for 30 clicks' : 'Test phase: keep clicking');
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

  setMessage('Adaptation phase: keep clicking');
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

flashBox.addEventListener('click', () => {
  if (!running) return;

  pressCount++;
  counterEl.textContent = pressCount;
  setTimeout(flash, delay);

  if (adaptation && pressCount > 30) {
    delay = 0; // switch to test phase
    adaptation = false;
    setMessage('Test phase: keep clicking');
  }
});
</script>

<style>
#flash {
  width: 200px;
  height: 200px;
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

Recently, after recommending to someone that they try a sonsorimotor synchronization experiement, I realized I could not find any simple click-and-go demos to demostrate this. The best I could find was <a href="https://computational-audition.gitlab.io/repp/index.html" target="_blank">REPP documentation</a> on how to set up their tool in a python venv. REPP is a great tool, but I made this because I wanted a working example I could immediately link to.

Over time, I will perhaps build in more features from REPP into this site. If you wanna check out the full REPP paper, see <a href="https://doi.org/10.3758/s13428-021-01722-2" target="_blank">https://pubmed.ncbi.nlm.nih.gov/35149980/</a>, it's pretty cool stuff.
