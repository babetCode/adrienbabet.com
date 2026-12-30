// A real phone, streaming through Sensor Logger's Sandbox:
// https://github.com/tszheichoi/awesome-sensor-logger/blob/main/SANDBOX.md
//
// The page registers with the public PeerJS server, which gives it an ID, and shows that ID
// as a QR code. The phone scans it, and the server introduces the two; from then on the
// samples travel straight from the phone to this page over WebRTC.
import { clamp, norm } from './math.mjs';

const PEERJS = {
  src: 'https://cdn.jsdelivr.net/npm/peerjs@1.5.5/dist/peerjs.min.js',
  integrity: 'sha384-x0YgkOr/3UOZP2CRDxGW9e0Q+2Qjyr3uJrm4xU32Y7ZCNAo7Cc7bjhrZMi/dwczu',
};

// Sandbox's sensors, the stream each feeds, and the fields to read.
const XYZ = ['x', 'y', 'z'];
const SENSORS = {
  accelerometer: { stream: 'lin', fields: XYZ }, // m/s², gravity removed
  gravity: { stream: 'gra', fields: XYZ }, // m/s², pointing up
  gyroscope: { stream: 'gyr', fields: XYZ }, // rad/s
  magnetometer: { stream: 'mag', fields: XYZ }, // µT, calibrated by the phone
  orientation: { stream: 'att', fields: ['qw', 'qx', 'qy', 'qz'] }, // the phone's own estimate
};

/**
 * Turns Sandbox messages, one per sample and not always in order, into batches of samples in
 * time order, with gravity added back to the accelerometer.
 *
 * A sample is released once every sensor has reported something at least as new, so usually
 * nothing older is still on its way. If samples have lately overtaken each other, it waits a
 * little longer, by as much as they did. What still comes too late is dropped and counted.
 * Nothing is held back for more than HOLD.
 */
export class SampleStream {
  static HOLD = 0.12; // s
  static SILENT = 0.5; // s without a sample before a sensor isn't waited for at all
  static FORGET = 10; // s in which the memory of overtaken samples fades
  static LIMIT = 5; // s of samples kept while nobody polls (a hidden tab)

  constructor() { this.reset(); }
  reset() {
    this.queues = { lin: [], gra: [], gyr: [], mag: [], att: [] };
    this.latest = {}; // time of each stream's newest sample
    this.origin = null; // the phone's clock at the first sample, so times stay small
    this.released = -Infinity;
    this.slack = 0; // s to wait for overtaken samples
    this.late = 0; // samples that came too late to use
  }
  /** Take one message from the phone. Returns whether it was a sample. */
  push(message) {
    const sensor = SENSORS[message?.sensor], clock = message?.timestamp / 1000;
    if (!sensor || !Number.isFinite(clock)) return false;
    const values = sensor.fields.map((f) => message.values?.[f]);
    if (!values.every(Number.isFinite)) return false;
    // A phone that has no calibrated field yet can report zeros.
    if (sensor.stream === 'mag' && norm(values) < 1) return true;
    this.origin ??= clock;
    // The phone's clock was set back: everything from now on would look late.
    if (clock - this.origin < this.released - 2) {
      this.reset();
      this.origin = clock;
    }
    const t = clock - this.origin, queue = this.queues[sensor.stream];
    this.slack = Math.max(this.slack, 1.5 * ((this.latest[sensor.stream] ?? t) - t));
    if (t < this.released) { this.late++; return true; }
    let i = queue.length;
    while (i > 0 && queue[i - 1][0] > t) i--;
    queue.splice(i, 0, [t, ...values]);
    this.latest[sensor.stream] = Math.max(this.latest[sensor.stream] ?? t, t);
    if (t - queue[0][0] > SampleStream.LIMIT) queue.shift();
    return true;
  }
  /** Which of the page's sensors the phone has sent so far. */
  get sensors() {
    const { lin, gra, gyr, mag, att } = this.latest;
    return { acc: lin !== undefined && gra !== undefined, gyr: gyr !== undefined, mag: mag !== undefined, att: att !== undefined };
  }
  /** The samples ready to use, { acc, gyr, mag, att } of rows [t, …values], or null if there are none. */
  drain() {
    const times = ['lin', 'gra', 'gyr', 'mag'].map((s) => this.latest[s]).filter((t) => t !== undefined);
    if (!times.length) return null;
    const newest = Math.max(...times);
    const everyone = Math.min(...times.filter((t) => t > newest - SampleStream.SILENT));
    const horizon = Math.max(newest - SampleStream.HOLD, everyone - this.slack);
    if (horizon <= this.released) return null;
    if (this.released > -Infinity) this.slack *= Math.exp((this.released - horizon) / SampleStream.FORGET);
    this.released = horizon;
    const take = (queue) => { const n = queue.findIndex(([t]) => t > horizon); return queue.splice(0, n < 0 ? queue.length : n); };
    const batch = { gyr: take(this.queues.gyr), mag: take(this.queues.mag), att: take(this.queues.att) };
    batch.acc = take(this.queues.lin).flatMap(([t, ...a]) => {
      const g = this.gravityAt(t);
      return g ? [[t, a[0] + g[0], a[1] + g[1], a[2] + g[2]]] : [];
    });
    // Keep the last gravity sample before the horizon, to interpolate from.
    const { gra } = this.queues;
    while (gra.length > 1 && gra[1][0] <= horizon) gra.shift();
    return batch.acc.length || batch.gyr.length || batch.mag.length ? batch : null;
  }
  /** Gravity at time t, interpolated between the samples around it; null if none is near. */
  gravityAt(t) {
    const { gra } = this.queues;
    const i = gra.findIndex(([time]) => time >= t), after = gra[i], before = i < 0 ? gra.at(-1) : gra[i - 1];
    const near = [before, after].filter((g) => g && Math.abs(g[0] - t) < 0.25);
    if (!near.length) return null;
    if (near.length < 2) return near[0].slice(1);
    const w = clamp((t - before[0]) / (after[0] - before[0]), 0, 1);
    return [1, 2, 3].map((k) => before[k] + (after[k] - before[k]) * w);
  }
}

/** PeerJS's Peer class. Loaded when someone first connects a phone, not with the page. */
let peerClass = null;
function loadPeer() {
  peerClass ??= new Promise((resolve, reject) => {
    const script = Object.assign(document.createElement('script'), { ...PEERJS, crossOrigin: 'anonymous' });
    script.onload = () => resolve(window.peerjs.Peer);
    script.onerror = () => { peerClass = null; reject(new Error('PeerJS did not load')); };
    document.head.append(script);
  });
  return peerClass;
}

const KEEP_OPEN = 'Keep Sensor Logger’s Sandbox screen open and the phone unlocked.';

/**
 * `link.state` is where the connection stands:
 *   connecting  registering with the PeerJS server
 *   scan        `link.uri` is ready to be scanned
 *   linking     a phone has scanned it, and is connecting
 *   waiting     connected, and asked to stream
 *   paused      connected, and asked not to
 *   error       it can't go on; connect again
 * `onChange` is called whenever `link` changes.
 */
export class SandboxPhone {
  static LINK_SECONDS = 15; // to open a connection, before suggesting why it hasn't
  static PING_SECONDS = 2;
  static LOST_SECONDS = 20; // without a word from the phone before giving up on it

  kind = 'phone';
  magCalibrated = true;
  link = { state: 'connecting', message: 'Getting a pairing code…' };
  roundTrip = null; // ms
  restarted = false; // a phone has (re)connected since the engine last looked

  constructor(onChange = () => {}) {
    this.onChange = onChange;
    this.stream = new SampleStream();
    this.connection = null;
    this.uri = null;
    this.retries = 0;
    this.closed = false;
    this.pinger = setInterval(() => this.checkAlive(), SandboxPhone.PING_SECONDS * 1000);
    loadPeer().then((Peer) => { if (!this.closed) this.register(Peer); },
      () => this.setLink('error', 'The connection library couldn’t be loaded. Check your internet connection, then connect again.'));
  }
  get sensors() { return this.stream.sensors; }
  /** Whether the phone has had time to send something from every sensor it has. */
  get settled() { return this.stream.released > 2; }
  get late() { return this.stream.late; }
  poll() { return this.stream.drain(); }
  close() {
    this.closed = true;
    clearInterval(this.pinger);
    clearTimeout(this.retry);
    clearTimeout(this.linkTimer);
    this.peer?.destroy();
  }
  setLink(state, message) {
    if (this.closed) return;
    this.link = { state, message, uri: this.uri };
    this.onChange();
  }
  send(message) { if (this.connection?.open) this.connection.send(message); }
  startSensors() { this.send({ type: 'start', sensors: Object.keys(SENSORS) }); }
  setPaused(paused) {
    if (!this.connection) return;
    if (paused) this.send({ type: 'stop' });
    else this.startSensors();
    this.setLink(paused ? 'paused' : 'waiting', paused ? 'Paused. The phone is still connected.' : 'Waiting for the phone…');
  }
  vibrate() { this.send({ type: 'vibrate', strength: 'medium' }); }

  /** Get an ID from the PeerJS server, and answer the phones that ask for it. */
  register(Peer) {
    const peer = this.peer = new Peer();
    let problem = 'The pairing service (0.peerjs.com) didn’t answer. Check your internet connection, then connect again.';
    peer.on('open', (id) => {
      this.retries = 0;
      this.uri = `sensorlogger://sandbox/${id}`;
      if (!this.connection) this.awaitScan();
    });
    peer.on('connection', (connection) => this.accept(connection));
    peer.on('error', (error) => {
      if (this.closed || peer !== this.peer) return;
      console.warn('PeerJS:', error.type, error.message);
      if (error.type === 'browser-incompatible') problem = 'This browser doesn’t support WebRTC, which the phone connects through.';
      if (error.type === 'unavailable-id') this.uri = null; // someone else has the ID now
    });
    // The server is only needed to introduce a phone, so one that is already connected
    // carries on without it. Register again, under the same ID if possible, for the next one.
    peer.on('disconnected', () => {
      if (this.closed || peer !== this.peer) return;
      if (!this.connection) this.setLink('connecting', 'Lost the pairing service. Trying again…');
      this.retry = setTimeout(() => {
        if (this.uri || this.connection) peer.reconnect();
        else {
          this.peer = null;
          peer.destroy();
          this.register(Peer);
        }
      }, Math.min(30, 2 ** this.retries++) * 1000);
    });
    // PeerJS gave up: it does if it can't get an ID in the first place. Follows 'disconnected'.
    peer.on('close', () => {
      if (this.closed || peer !== this.peer) return;
      clearTimeout(this.retry);
      this.setLink('error', problem);
    });
  }
  awaitScan(message = 'Waiting for your phone…') { this.setLink('scan', message); }

  accept(connection) {
    // The latest phone wins: a phone that drops out comes back as a new connection.
    clearTimeout(this.linkTimer);
    if (!this.connection) this.setLink('linking', 'Phone found. Opening a direct connection…');
    this.linkTimer = setTimeout(() => {
      if (!this.connection) this.awaitScan('The phone and this page couldn’t reach each other directly. Put both on the same Wi-Fi, turn off any VPN, and scan again.');
    }, SandboxPhone.LINK_SECONDS * 1000);
    connection.on('open', () => {
      clearTimeout(this.linkTimer);
      const previous = this.connection;
      this.connection = connection;
      previous?.close();
      this.stream.reset();
      this.restarted = true;
      this.heard = performance.now();
      this.pingedAt = null;
      this.roundTrip = null;
      this.startSensors();
      this.setLink('waiting', `Connected. ${KEEP_OPEN}`);
    });
    connection.on('data', (message) => {
      if (connection !== this.connection) return;
      this.heard = performance.now();
      if (message?.type === 'pong' && this.pingedAt) {
        this.roundTrip = this.heard - this.pingedAt;
        this.pingedAt = null;
      } else if (this.link.state !== 'paused') this.stream.push(message);
    });
    const lost = () => {
      if (connection !== this.connection) return;
      this.connection = null;
      if (this.peer.open) this.awaitScan('The phone disconnected. If it doesn’t come back by itself, scan the code again.');
      else this.setLink('connecting', 'The phone disconnected. Getting a pairing code…'); // a retry is on its way
    };
    connection.on('close', lost);
    connection.on('error', lost);
  }
  /** Measure the round trip, and notice a phone that has gone without saying so. */
  checkAlive() {
    if (!this.connection) return;
    if (performance.now() - this.heard > SandboxPhone.LOST_SECONDS * 1000) this.connection.close();
    else if (!this.pingedAt) {
      this.pingedAt = performance.now();
      this.send({ type: 'ping' });
    }
  }
}
