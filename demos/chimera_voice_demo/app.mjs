/* app.mjs: the phonetics lesson. The reader types English and sees it in IPA, hears it while the
 * mouth moves, and picks a sound to see what kind it is and what changing one feature does.
 */
import { Engine } from './engine.mjs';
import { Mouth } from './mouth.mjs';
import {
  change, describe, example, features, ipaOf, isDark, isDiphthong, isVowel, manner, place, script, soundAlone, stressMarks,
} from './phonetics.mjs';
import { Chimera, Excerpt, Speaker } from './speaker.mjs';

const TEXT = 'We sip hot tea.';
const MARKUP = `
<div class="app">
  <form class="topbar">
    <h1>English phonetics</h1>
    <input id="text" type="text" maxlength="200" aria-label="English text" placeholder="Type some English" autocomplete="off" spellcheck="false">
    <button type="submit" class="btn primary" id="play" disabled>Play</button>
    <label class="switch"><input type="checkbox" id="slow">Slow</label>
  </form>
  <div class="transcription">
    <div class="words" id="words" role="group" aria-label="Transcription"></div>
    <p class="note" id="message" role="status">Loading the voice…</p>
  </div>
  <div class="mouth">
    <svg id="mouth" role="img" aria-label="The mouth from the side"></svg>
    <p id="symbol" aria-hidden="true"></p>
  </div>
  <section class="sound" id="sound" aria-label="The chosen sound"></section>
</div>`;

/* Speaking rates */
const NORMAL = 1, WORD = 0.8, SLOW = 0.5;
/* How much louder than the engine's own level, and how loud to make a sound on its own (1 is the
 * most there is). At the same level, noise like [s] sounds louder than the voice. */
const VOLUME = 1.6, LOUDNESS = 0.16, LOUDNESS_OF_NOISE = 0.08;

const root = document.createElement('div'); // holds the lesson; start() puts it in the page
const $ = (selector) => root.querySelector(selector);
const $$ = (selector) => Array.from(root.querySelectorAll(selector));
const focused = () => root.getRootNode().activeElement; // document.activeElement stops at the shadow root

function el(tag, attributes, ...children) {
  const element = document.createElement(tag);
  for (const [name, value] of Object.entries(attributes ?? {})) {
    if (name.startsWith('on')) element.addEventListener(name.slice(2), value);
    else if (value !== undefined && value !== false) element.setAttribute(name, value === true ? '' : value);
  }
  return fill(element, ...children);
}
/* Replace what's in an element. Children that are undefined or false are left out. */
function fill(element, ...children) {
  element.replaceChildren(...children.filter((child) => child !== undefined && child !== false));
  return element;
}

let stop = null; // stops the lesson, while it runs
let leaving = 0; // the timer that will

/**
 * Show the lesson in an element. Returns what to call when the element goes away.
 * The theme makes the widget again when the reader switches between light and dark mode, or the
 * window gets much wider or narrower. So the lesson runs on for a second, and if it is wanted in
 * a new element by then, moves there.
 */
export function start(element) {
  clearTimeout(leaving);
  if (!stop) root.innerHTML = MARKUP;
  element.append(root);
  stop ??= run();
  return () => {
    if (root.parentNode === element) leaving = setTimeout(() => { stop(); stop = null; }, 1000);
  };
}

function run() {
  const chimera = new Chimera(), speaker = new Speaker();
  let mouth;        // the drawing
  let phrases = []; // what the text says (phonetics.mjs)
  let word, chosen; // the sound that the reader has chosen, and its word
  let moving;       // the utterance that the mouth moves with, if any

  const words = () => phrases.flatMap((phrase) => phrase.words);
  const tell = (message) => { $('#message').textContent = message; };
  const failed = (error) => {
    console.error('phonetics demo:', error);
    tell('Something went wrong. Reload the page to try again.');
  };
  const guarded = (action) => (...given) => action(...given).catch(failed);

  /* ---- The text and its transcription ---- */

  let reading = 0;
  const read = guarded(async (first = 0) => {
    const turn = ++reading;
    const fresh = await chimera.ask('read', { text: $('#text').value });
    if (turn !== reading) return; // the text has changed again
    // Words that are still there keep the changes that the reader made to them.
    const old = words();
    const same = (a, b) => a.text === b.text && ipaOf(a.sounds.map(({ original }) => original)) === ipaOf(b.sounds);
    for (const phrase of fresh) {
      phrase.words = phrase.words.map((next) => {
        const i = old.findIndex((each) => same(each, next));
        return i < 0 ? next : old.splice(i, 1)[0];
      });
    }
    phrases = fresh;
    fill($('#words'), ...phrases.flatMap((phrase) => [
      ...phrase.words.map((each) => { each.element = el('span', { class: 'word' }); showWord(each); return each.element; }),
      phrase !== phrases.at(-1) && el('span', { class: 'pause', title: 'A short pause' }, '|'),
    ]));
    if (words().includes(word)) showChosen(); else choose(words()[first]);
    $('#play').disabled = !word;
    tell(word ? 'Choose a sound to hear it on its own and see how it’s made.' : 'Type some English to see how it’s said.');
  });

  function showWord(each) {
    const marks = stressMarks(each.sounds);
    each.spelling = el('span', { class: 'spelling' });
    showSpelling(each);
    fill(each.element, each.spelling, el('span', { class: 'sounds' }, ...each.sounds.flatMap((sound, i) => {
      const { symbol } = sound;
      sound.button = el('button', {
        type: 'button', class: `phone${isChanged(sound) ? ' changed' : ''}`, 'aria-label': `${symbol}, ${describe(symbol)}`,
        onclick: () => { choose(each, sound); hearAlone(); },
      }, symbol);
      return [marks[i] !== '' && el('span', { class: 'stress' }, marks[i]), sound.button];
    })));
  }

  /* The word as it's spelled. If the reader has changed it: what it was, and what it has become.
   * `now` is that word, undefined if there's none, or null while that isn't known. */
  const isChanged = ({ symbol, original }) => symbol !== original.symbol;
  function showSpelling({ text, sounds, now, spelling }) {
    if (!sounds.some(isChanged)) fill(spelling, text);
    else fill(spelling, el('s', null, text), now !== null && ` ${now ?? '(no such word)'}`);
  }

  /* Tab goes only to the chosen sound, and the arrow keys go on to the others. */
  function showChosen() {
    for (const button of $$('.phone')) {
      const pressed = button === chosen?.button;
      button.setAttribute('aria-pressed', pressed);
      button.tabIndex = pressed ? 0 : -1;
    }
  }
  $('#words').addEventListener('keydown', ({ key }) => {
    const buttons = $$('.phone');
    const next = buttons[buttons.indexOf(focused()) + ({ ArrowLeft: -1, ArrowRight: 1 }[key] ?? NaN)];
    next?.focus();
    next?.click();
  });

  /* ---- The chosen sound ---- */

  function choose(itsWord, sound = itsWord?.sounds[0]) {
    [word, chosen] = [itsWord, sound];
    showChosen();
    showSound();
    if (!moving) hold();
  }

  /* What the sound is, and what each change of a feature makes of the word */
  const showSound = guarded(async () => {
    if (!chosen) { fill($('#sound')); return; }
    const sound = chosen, itsWord = word, { symbol } = sound;
    const rows = features(symbol);
    const others = [...new Set(rows.flatMap(({ options }) => options.map((option) => option.symbol)))].filter(Boolean);
    drawSound(rows, new Map());
    const found = await chimera.ask('find', {
      spelling: itsWord.text,
      pronunciations: others.map((other) => itsWord.sounds.map((each) => (each === sound ? other : each.symbol))),
    });
    if (chosen !== sound || sound.symbol !== symbol) return;
    const makes = new Map(others.map((other, i) => [other, found[i]]));
    itsWord.now = makes.get(symbol);
    showSpelling(itsWord);
    drawSound(rows, makes);
  });

  function drawSound(rows, makes) {
    const { symbol, original } = chosen;
    const focus = focused()?.dataset?.key; // of the button that will be replaced
    const button = (key, label, onclick) => el('button', { type: 'button', class: 'btn', 'data-key': key, onclick }, label);
    const { why } = soundAlone(symbol);
    const whole = word.sounds.some(isChanged) ? word.now ? `“${word.now}”` : `[${ipaOf(word.sounds)}]` : `“${word.text}”`;
    fill($('#sound'),
      el('h2', null, el('span', { class: 'ipa' }, `[${symbol}]`), isVowel(symbol) ? ' Vowel: ' : ' Consonant: ', describe(symbol).replace(' vowel', '')),
      el('p', null, `As in “${example(symbol)}”.`, isDarkNow() && ' At the end of a syllable, as here, the back of the tongue rises too: a “dark” l.'),
      el('div', { class: 'btn-row' }, button('alone', 'Hear it alone', hearAlone), button('word', `Hear it in ${whole}`, hearWord)),
      why && el('p', { class: 'note' }, why),
      isDiphthong(symbol) && el('p', { class: 'note' }, 'The dashed lines show where the tongue and lips end up.'),
      el('h3', null, 'Change one feature to hear another word'),
      el('div', { class: 'features' }, ...[...new Set(rows.map(({ part }) => part))].map((part) => el('div', null,
        part && el('h4', null, `Where it ${part}`),
        ...rows.filter((row) => row.part === part).map((row) => el('fieldset', null,
          el('legend', null, row.name),
          el('div', { class: 'options' }, ...row.options.map((option) => optionButton(row, option, makes))),
          el('p', { class: 'note' }, row.options.find(({ value }) => value === row.value).meaning)))))),
      isChanged(chosen) && button('back', `Change back to [${original.symbol}]`, () => explore(original.symbol)),
      el('p', { class: 'note credit' }, 'The voice and the mouth come from ',
        el('a', { href: 'https://github.com/jamesondh/chimera-vocal-synth', target: '_blank', rel: 'noopener' }, 'Chimera'), ', a simulation of the vocal tract.'));
    $$('#sound [data-key]').find(({ dataset }) => dataset.key === focus)?.focus();
  }

  function optionButton({ part, name, value: current }, { value, label, symbol, meaning }, makes) {
    const result = value !== current && makes.get(symbol);
    return el('button', {
      type: 'button', class: 'option', 'data-key': `${part} ${name} ${value}`, title: meaning,
      disabled: !symbol, 'aria-pressed': String(value === current),
      onclick: () => { if (value !== current) explore(symbol); },
    }, label, el('small', null, symbol ? el('span', { class: 'ipa' }, `[${symbol}]`) : 'not in English', result && ` ${result}`));
  }

  function explore(symbol) {
    change(chosen, symbol);
    word.now = null;
    showWord(word);
    choose(word, chosen);
    hearWord();
  }

  /* ---- Hearing it ---- */

  const hearText = () => play(phrases, NORMAL, 'Stop');
  const hearWord = () => play([{ words: [word], intonation: 'statement', pause: 0 }], WORD);

  /* Say something, and move the mouth with it. */
  const play = guarded(async (what, rate, label = 'Play') => {
    speaker.wake();
    const { phrases: asked, said } = script(what);
    const utterance = moving = chimera.say(asked, { rate: $('#slow').checked ? SLOW : rate });
    const played = speaker.play(utterance, VOLUME);
    $('#play').textContent = label;
    const draw = () => {
      if (moving !== utterance) return;
      if (speaker.time !== undefined) {
        const { position, voiced } = utterance.at(speaker.time);
        const sound = said[utterance.segmentAt(speaker.time)];
        mouth.show(position, { folds: voiced ? 'vibrating' : sound?.symbol === 'ʔ' ? 'closed' : 'apart' });
        showSaying(sound);
      }
      requestAnimationFrame(draw);
    };
    draw();
    await played;
    if (moving === utterance) rest();
  });

  function showSaying(sound) {
    for (const button of $$('.saying')) if (button !== sound?.button) button.classList.remove('saying');
    sound?.button.classList.add('saying');
    $('#symbol').textContent = sound?.symbol ?? '';
  }

  /* The chosen sound on its own, with the mouth held still */
  const hearAlone = guarded(async () => {
    speaker.wake();
    speaker.stop();
    rest();
    const sound = chosen, { symbol } = sound;
    const { excerpt } = await alone();
    if (!moving && chosen === sound && sound.symbol === symbol) await speaker.play(excerpt);
  });

  function rest() {
    moving = undefined;
    $('#play').textContent = 'Play';
    showSaying();
    hold();
  }

  /* Hold the mouth in the chosen sound's position. */
  const hold = guarded(async () => {
    const symbol = chosen?.symbol;
    $('#symbol').textContent = symbol ?? '';
    if (!symbol) return;
    const { still, end } = await alone();
    if (moving || chosen?.symbol !== symbol) return;
    const voiced = isVowel(symbol) || describe(symbol).startsWith('voiced');
    mouth.show(still, { end, place: isVowel(symbol) ? 'vowel' : place(symbol), folds: symbol === 'ʔ' ? 'closed' : voiced ? 'vibrating' : 'apart' });
    $('#mouth').setAttribute('aria-label', `The mouth from the side, making [${symbol}], ${describe(symbol)}`);
  });

  /* The chosen sound on its own: how it sounds, and the mouth's position. Kept, once made. */
  const made = new Map();
  const isDarkNow = () => isDark(word.sounds, word.sounds.indexOf(chosen));
  function alone() {
    const { symbol } = chosen, dark = isDarkNow(), key = `${symbol} ${dark}`;
    if (!made.has(key)) made.set(key, makeAlone(symbol, dark));
    return made.get(key);
  }
  async function makeAlone(symbol, dark) {
    const { segments, at } = soundAlone(symbol, dark);
    const utterance = await chimera.say([{ segments, intonation: 'flat', pause: 0 }]).finished;
    const { from, to, turn } = utterance.spans[at];
    const position = (part, start, end) => utterance.at(start + part * (end - start)).position;
    return {
      // A weak fricative begins and ends with a breath that's louder than the sound itself.
      excerpt: manner(symbol) === 'fricative' ? new Excerpt(utterance, from + 0.07, to, LOUDNESS_OF_NOISE)
        : new Excerpt(utterance, 0, utterance.duration, LOUDNESS),
      // A diphthong has two positions. A plosive's is while the mouth is closed, just before it opens.
      still: turn ? position(0.4, from, turn) : position({ plosive: 0.8, affricate: 0.3 }[manner(symbol)] ?? 0.5, from, to),
      end: turn && position(0.8, turn, to),
    };
  }

  /* ---- Starting and stopping ---- */

  let loaded = false, typing = 0;
  $('#text').value = TEXT;
  $('#text').addEventListener('input', () => {
    clearTimeout(typing);
    if (loaded) typing = setTimeout(() => { speaker.stop(); read(); }, 150);
  });
  $('form').addEventListener('submit', (event) => {
    event.preventDefault();
    if ($('#play').textContent === 'Stop') speaker.stop(); else hearText();
  });

  guarded(async () => {
    const response = await fetch(new URL('chimera/chimera.wasm', import.meta.url));
    if (!response.ok) throw new Error(`chimera.wasm: ${response.status}`);
    const module = await WebAssembly.compile(await response.arrayBuffer());
    mouth = new Mouth($('#mouth'), await Engine.load(module));
    await chimera.ask('load', { module });
    loaded = true;
    await read($('#text').value === TEXT ? 1 : 0); // start at "sip"
  })();

  return () => { clearTimeout(typing); speaker.close(); chimera.close(); };
}
