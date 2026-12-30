/* engine.mjs: calls into Chimera, the voice synthesizer (chimera/README.md).
 *
 * Chimera is compiled to WebAssembly, which takes only numbers and pointers. Its slower calls
 * (reading text, planning speech, the head's shape) pass JSON through its memory. An utterance is
 * a list of gestures ("lips closed from 0.06 to 0.13 s"), which it takes as fixed-size records;
 * their layout is documented in Chimera's crates/chimera-wasm/src/lib.rs.
 */

/* What a gesture can move: the parts of the mouth, then the vocal folds and the breath. */
const CONTROLS = ['jaw', 'tbX', 'tbY', 'ttX', 'ttY', 'ttCurl', 'root', 'lipAp', 'lipProt', 'lipWidth',
  'labiodental', 'velum', 'larynx', 'epilarynx', 'ventricular', 'lateral', 'dorsum',
  'abduction', 'closure', 'breath', 'f0', 'vibrato', 'contact', 'creak', 'aspiration', 'fauces'];
/* The mouth's position is one number for each of these. */
export const ARTICULATORS = CONTROLS.slice(0, 17);

const LAYOUT = 3;           // the version of the records that this file writes
const RECORD = 304;         // bytes in one
const NO_LABEL = 255;
const MAX_GESTURES = 4000;  // what the engine's record area holds: several minutes of speech
const HEADER = 16;          // numbers at the head of the engine's report, before the mouth's position

const encoder = new TextEncoder(), decoder = new TextDecoder();

export class Engine {
  /* module: the compiled WebAssembly. */
  static async load(module) {
    const engine = new Engine();
    engine.wasm = (await WebAssembly.instantiate(module, {})).exports;
    const { chimera_layout_version: version, chimera_gesture_record_size: size } = engine.wasm;
    if (version() !== LAYOUT || size() !== RECORD) throw new Error('chimera.wasm doesn’t match engine.mjs');
    return engine;
  }

  /* One of the engine's JSON calls (crates/chimera-wasm/src/api.rs). */
  call(name, args) {
    const { memory, ...x } = this.wasm;
    const request = encoder.encode(JSON.stringify({ fn: name, ...args }));
    const at = x.chimera_alloc(request.length);
    new Uint8Array(memory.buffer, at, request.length).set(request);
    const failed = x.chimera_call(at, request.length);
    x.chimera_free(at, request.length);
    const reply = JSON.parse(decoder.decode(
      new Uint8Array(memory.buffer, x.chimera_result_ptr(), x.chimera_result_len())));
    if (failed) throw new Error(`Chimera, ${name}: ${reply.error}`);
    return reply;
  }
}

/* A voice saying one planned utterance: next() gives the sound piece by piece, and the mouth's
 * position with it. Free it when done. */
export class Voice {
  constructor({ wasm }, gestures, sampleRate) {
    this.wasm = wasm;
    this.handle = wasm.engine_new(sampleRate);
    writeGestures(wasm.memory.buffer, wasm.engine_records(this.handle), gestures);
    wasm.engine_schedule(this.handle, gestures.length, 0, 1);
  }

  next(samples) {
    const { wasm, handle } = this;
    const at = wasm.engine_render(handle, samples);
    const sound = new Float32Array(wasm.memory.buffer, at, samples).slice();
    const report = new Float64Array(wasm.memory.buffer, wasm.engine_telemetry(handle), 2048);
    return {
      sound,
      mouth: Float32Array.from(report.subarray(HEADER, HEADER + ARTICULATORS.length)),
      voicing: report[4],
    };
  }

  free() {
    this.wasm.engine_free(this.handle);
  }
}

function writeGestures(memory, at, gestures) {
  if (gestures.length > MAX_GESTURES) throw new Error('Too much to say at once');
  gestures.forEach((gesture, i) => {
    const record = new DataView(memory, at + i * RECORD, RECORD);
    const { t0, t1, rampIn, rampOut, strength, speed = NaN, releaseHold = NaN, tag = NaN, targets } = gesture;
    // NaN stands for "not given".
    [t0, t1, rampIn, rampOut, strength, speed, releaseHold, tag, ...CONTROLS.map((name) => targets[name] ?? NaN)]
      .forEach((value, j) => record.setFloat64(8 * j, value, true));
    record.setUint8(8 * (8 + CONTROLS.length), NO_LABEL);
  });
}
