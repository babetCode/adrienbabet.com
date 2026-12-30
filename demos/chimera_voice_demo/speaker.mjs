/* speaker.mjs: asks the worker to speak, plays what it says, and tells where the mouth is at any
 * moment. The sound and the mouth's positions come from the same run of the engine, so they
 * match. Playing starts while the rest is still being made, as soon as it can't catch up.
 */
const SAMPLE_RATE = 48000; // as in worker.mjs
const MARGIN = 1.3;        // how much slower than so far the rest may be made

export class Chimera {
  constructor() {
    this.worker = new Worker(new URL('worker.mjs', import.meta.url), { type: 'module' });
    this.requests = new Map();
    this.last = 0;
    this.worker.onmessage = ({ data: { id, part, result, error } }) => {
      const request = this.requests.get(id);
      if (part) { request.onPart(part); return; }
      this.requests.delete(id);
      if (error) request.reject(new Error(error)); else request.resolve(result);
    };
    this.worker.onerror = (event) => {
      for (const { reject } of this.requests.values()) reject(new Error(event.message || 'worker.mjs couldn’t be loaded'));
    };
  }

  /** Send the worker a request. Returns the promise of its result. */
  ask(task, request, onPart) {
    const id = ++this.last;
    const reply = new Promise((resolve, reject) => { this.requests.set(id, { resolve, reject, onPart }); });
    this.worker.postMessage({ id, task, ...request });
    return Object.assign(reply, { id });
  }

  /** Have phrases of the engine's segments said. */
  say(phrases, options) { return new Utterance(this, phrases, options); }

  close() { this.worker.terminate(); }
}

/** Something said. It fills up while the worker makes it; `finished` is the promise of all of it. */
class Utterance {
  parts = [];     // the sound
  mouths = [];    // the mouth's positions, evenly spaced
  voicing = [];   // and how much the vocal folds vibrate in each: 0 to 1
  spans = [];     // when each segment is said: { from, to, turn }, in seconds
  duration = NaN; // seconds
  ready = 0;      // seconds made so far
  speed = 0;      // seconds made in a second
  onPart = () => {};

  constructor(chimera, phrases, options) {
    this.chimera = chimera;
    this.reply = chimera.ask('say', { phrases, options }, ({ sound, mouths, voicing, ...rest }) => {
      this.parts.push(sound);
      this.mouths.push(...mouths);
      this.voicing.push(...voicing);
      Object.assign(this, rest);
      this.onPart();
    });
    this.finished = this.reply.then(() => this);
  }

  get done() { return this.ready === this.duration; }

  cancel() { if (!this.done) this.chimera.ask('cancel', { target: this.reply.id }); }

  /** Whether playing can start now without running out before the end. */
  get canStart() {
    return this.done || (this.parts.length > 0 && (this.duration - this.ready) / this.speed * MARGIN < this.duration);
  }

  /** The mouth at a time in seconds: its position, and whether the vocal folds vibrate. */
  at(time) {
    const i = Math.max(0, Math.min(this.mouths.length - 1, Math.floor(time / this.ready * this.mouths.length)));
    return { position: this.mouths[i], voiced: this.voicing[i] > 0.5 };
  }

  /** Which of the segments is being said at a time, or -1 between them. */
  segmentAt(time) { return this.spans.findIndex(({ from, to }) => time >= from && time < to); }
}

/** The sound of an utterance that's finished, from one time to another. It's made as loud as
 * `loudness` at its loudest (1 is the most there is), because on their own some sounds are 30
 * times weaker than others. It plays like an utterance. */
export class Excerpt {
  done = true;
  canStart = true;
  finished = Promise.resolve();
  cancel() {}

  constructor({ parts, duration }, from, to, loudness) {
    const whole = new Float32Array(duration * SAMPLE_RATE);
    parts.forEach((part, i) => whole.set(part, i * parts[0].length));
    const sound = whole.slice(from * SAMPLE_RATE, to * SAMPLE_RATE);
    const window = 0.1 * SAMPLE_RATE, fade = 0.03 * SAMPLE_RATE;
    let loudest = 0;
    for (let start = 0; start + window <= sound.length; start += window) {
      const energy = sound.subarray(start, start + window).reduce((sum, x) => sum + x * x, 0);
      loudest = Math.max(loudest, Math.sqrt(energy / window));
    }
    const gain = Math.min(10, loudness / loudest); // the weakest still sound a little weaker
    this.parts = [sound.map((x, i) => x * gain * Math.min(1, i / fade, (sound.length - 1 - i) / fade))];
  }
}

export class Speaker {
  /** Call in response to a click: browsers don't let a page make sound before that. */
  wake() {
    if (!this.context) {
      // Otherwise the switch that silences an iPhone's ringer also silences the page.
      if (navigator.audioSession) navigator.audioSession.type = 'playback';
      this.context = new AudioContext({ sampleRate: SAMPLE_RATE });
    }
    this.context.resume();
  }

  /** Play an utterance, in place of what's playing. Resolves when it ends or is stopped. */
  play(utterance, gain = 1) {
    this.stop();
    const volume = new GainNode(this.context, { gain });
    volume.connect(this.context.destination);
    return new Promise((resolve, reject) => {
      this.playing = { utterance, volume, played: 0, resolve };
      utterance.onPart = () => this.schedule();
      utterance.finished.catch(reject);
      this.schedule();
    });
  }

  schedule() {
    const { context, playing } = this;
    const { utterance } = playing;
    if (playing.start === undefined) {
      if (!utterance.canStart) return;
      playing.start = this.soon();
      playing.offset = 0;
    }
    while (playing.played < utterance.parts.length) {
      const sound = utterance.parts[playing.played++];
      // Too late after all: say the rest later, rather than skip some of it.
      if (playing.start + playing.offset < context.currentTime) playing.start = this.soon() - playing.offset;
      const buffer = new AudioBuffer({ length: sound.length, sampleRate: SAMPLE_RATE });
      buffer.copyToChannel(sound, 0);
      const source = new AudioBufferSourceNode(context, { buffer });
      source.connect(playing.volume);
      source.start(playing.start + playing.offset);
      playing.offset += sound.length / SAMPLE_RATE;
      playing.last = source;
    }
    if (utterance.done) playing.last.onended = () => { if (this.playing === playing) this.end(); };
  }

  /* A moment from now, on a sample, so that the parts join without a click */
  soon() { return Math.ceil((this.context.currentTime + 0.03) * SAMPLE_RATE) / SAMPLE_RATE; }

  /** How much of the utterance has been heard, in seconds. Undefined before it starts. */
  get time() {
    if (this.playing?.start === undefined) return undefined;
    const delay = this.context.outputLatency || this.context.baseLatency || 0; // to the ear
    return this.context.currentTime - delay - this.playing.start;
  }

  stop() {
    if (!this.playing) return;
    const { utterance, volume } = this.playing;
    utterance.cancel();
    volume.gain.setTargetAtTime(0, this.context.currentTime, 0.01); // no click
    setTimeout(() => volume.disconnect(), 100);
    this.end();
  }

  end() {
    const { utterance, resolve } = this.playing;
    utterance.onPart = () => {};
    this.playing = undefined;
    resolve();
  }

  close() {
    this.stop();
    this.context?.close();
  }
}
