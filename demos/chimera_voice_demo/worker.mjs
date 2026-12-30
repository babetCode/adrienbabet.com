/* worker.mjs: what takes Chimera a while, away from the page's own thread, so that typing and
 * drawing never wait for it. speaker.mjs sends the requests: { id, task, ... }. A reply has the
 * request's id and its `result` or `error`; speech comes first, in `part`s.
 */
import { Engine, Voice } from './engine.mjs';
import { transcribe, wordSaid } from './phonetics.mjs';

const SAMPLE_RATE = 48000;  // Chimera's consonants are tuned for this rate
const STEP = 512;           // samples to each position of the mouth: about 11 ms
const STEPS = 10;           // positions to a part
const TAIL = 0.15;          // seconds for the voice to die away

let engine, dictionary, common;

const tasks = {
  /* The engine, compiled by the page, and the dictionary. Needed before anything else. */
  async load({ module }) {
    dictionary = await unzip(await get('chimera/dictionary.txt.gz'));
    common = dictionary.slice(0, dictionary.indexOf('\n\n')); // rarer words follow the empty line
    engine = await Engine.load(module);
    engine.call('g2pLoad', { text: dictionary });
  },

  /* A text as phrases of words of sounds (phonetics.mjs). The engine only knows plain letters. */
  read({ text }) {
    const plain = text.normalize('NFD').replace(/\p{M}/gu, '');
    return transcribe(engine.call('g2pPhrases', { text: plain, lang: 'en' }),
      (word) => engine.call('g2pWord', { word, reduce: true, lang: 'en' }));
  },

  /* A word for each pronunciation, a list of symbols, if there is one */
  find: ({ pronunciations, spelling }) => pronunciations.map((symbols) => wordSaid(symbols, spelling, common)),

  /* Phrases of the engine's segments, as sound and the mouth's positions. One at a time. */
  say(request) {
    const turn = saying.then(() => say(request));
    saying = turn.catch(() => {});
    return turn;
  },

  /* Not wanted anymore */
  cancel({ target }) { canceled.add(target); },
};
let saying = Promise.resolve();
const canceled = new Set();

self.onmessage = async ({ data: { id, task, ...request } }) => {
  try {
    self.postMessage({ id, result: await tasks[task]({ id, ...request }) });
  } catch (error) {
    self.postMessage({ id, error: error.message });
  }
};

async function say({ id, phrases, options }) {
  const plan = engine.call('planPhrases', {
    phrases, options: { body: { female: 0, child: 0 }, t0: 0, f0: 110, englishSpeech: true, ...options },
  });
  const steps = Math.ceil((plan.end + TAIL) * SAMPLE_RATE / STEP);
  const duration = steps * STEP / SAMPLE_RATE;
  const spans = spansOf(phrases.flatMap(({ segments }) => segments), plan.segments);
  const voice = new Voice(engine, plan.gestures, SAMPLE_RATE);
  const started = performance.now();
  try {
    for (let step = 0; step < steps; step += STEPS) {
      if (canceled.delete(id)) return;
      const count = Math.min(STEPS, steps - step);
      const sound = new Float32Array(count * STEP), mouths = [], voicing = [];
      for (let i = 0; i < count; i++) {
        const next = voice.next(STEP);
        sound.set(next.sound, i * STEP);
        mouths.push(next.mouth);
        voicing.push(next.voicing);
      }
      const ready = (step + count) * STEP / SAMPLE_RATE;
      const speed = ready / ((performance.now() - started) / 1000); // 2: twice as fast as it's spoken
      self.postMessage({ id, part: { sound, mouths, voicing, ready, speed, duration, spans } }, [sound.buffer]);
      await new Promise((resolve) => { setTimeout(resolve); }); // let other requests in
    }
  } finally {
    voice.free();
  }
}

/* When each segment is said: { from, to }, in seconds. The engine plans a diphthong as two
 * sounds, and then `turn` is when the second one starts. */
function spansOf(segments, planned) {
  const counts = engine.call('plannedCounts', { ipa: segments.map(({ ipa }) => ipa) });
  let i = 0;
  return counts.map((count) => {
    const [first, last] = [planned[i], planned[i + count - 1]];
    i += count;
    return { from: first.t0, to: last.t1, turn: count > 1 ? last.t0 : undefined };
  });
}

async function get(path) {
  const response = await fetch(new URL(path, import.meta.url));
  if (!response.ok) throw new Error(`${path}: ${response.status}`);
  return new Uint8Array(await response.arrayBuffer());
}

/* Some servers have the browser unzip .gz files before the page gets them. */
async function unzip(bytes) {
  const zipped = bytes[0] === 0x1f && bytes[1] === 0x8b;
  const stream = new Blob([bytes]).stream();
  return new Response(zipped ? stream.pipeThrough(new DecompressionStream('gzip')) : stream).text();
}
