/* phonetics.mjs: the sounds of General American English, and what sets each one apart.
 *
 * Every symbol has the features that define it on the IPA chart, so no two sounds share a
 * description and one change of feature leads to exactly one sound or to none.
 */

/* symbol: voicing, place, manner, a word that has it */
const CONSONANTS = {
  p: ['voiceless', 'bilabial', 'plosive', 'pie'],
  b: ['voiced', 'bilabial', 'plosive', 'buy'],
  t: ['voiceless', 'alveolar', 'plosive', 'tie'],
  d: ['voiced', 'alveolar', 'plosive', 'die'],
  k: ['voiceless', 'velar', 'plosive', 'key'],
  ɡ: ['voiced', 'velar', 'plosive', 'go'],
  ʔ: ['voiceless', 'glottal', 'plosive', 'uh-oh'],
  m: ['voiced', 'bilabial', 'nasal', 'my'],
  n: ['voiced', 'alveolar', 'nasal', 'no'],
  ŋ: ['voiced', 'velar', 'nasal', 'sing'],
  f: ['voiceless', 'labiodental', 'fricative', 'fan'],
  v: ['voiced', 'labiodental', 'fricative', 'van'],
  θ: ['voiceless', 'dental', 'fricative', 'thin'],
  ð: ['voiced', 'dental', 'fricative', 'this'],
  s: ['voiceless', 'alveolar', 'fricative', 'see'],
  z: ['voiced', 'alveolar', 'fricative', 'zoo'],
  ʃ: ['voiceless', 'post-alveolar', 'fricative', 'she'],
  ʒ: ['voiced', 'post-alveolar', 'fricative', 'measure'],
  h: ['voiceless', 'glottal', 'fricative', 'hat'],
  tʃ: ['voiceless', 'post-alveolar', 'affricate', 'chin'],
  dʒ: ['voiced', 'post-alveolar', 'affricate', 'jam'],
  ɹ: ['voiced', 'alveolar', 'approximant', 'red'],
  j: ['voiced', 'palatal', 'approximant', 'yes'],
  w: ['voiced', 'labial-velar', 'approximant', 'wet'],
  l: ['voiced', 'alveolar', 'lateral approximant', 'let'],
  ɾ: ['voiced', 'alveolar', 'tap/flap', 'water'],
};

/* symbol: height, backness and roundness at the start and, for a diphthong, at the end; tense
 * or lax; a word that has it. Tense vowels are those that can end a word ("law", "spa"). */
const VOWELS = {
  i: ['high front unrounded', '', 'tense', 'see'],
  ɪ: ['high front unrounded', '', 'lax', 'sit'],
  ɛ: ['mid front unrounded', '', 'lax', 'bed'],
  æ: ['low front unrounded', '', 'lax', 'cat'],
  ə: ['mid central unrounded', '', 'lax', 'about'],
  ʌ: ['mid back unrounded', '', 'lax', 'cup'],
  ɑ: ['low back unrounded', '', 'tense', 'hot'],
  ɔ: ['mid back rounded', '', 'tense', 'law'],
  ʊ: ['high back rounded', '', 'lax', 'book'],
  u: ['high back rounded', '', 'tense', 'too'],
  ɝ: ['mid central unrounded', '', 'tense', 'bird'],
  ɚ: ['mid central unrounded', '', 'lax', 'butter'],
  eɪ: ['mid front unrounded', 'high front unrounded', 'tense', 'day'],
  aɪ: ['low front unrounded', 'high front unrounded', 'tense', 'my'],
  ɔɪ: ['mid back rounded', 'high front unrounded', 'tense', 'boy'],
  aʊ: ['low front unrounded', 'high back rounded', 'tense', 'now'],
  oʊ: ['mid back rounded', 'high back rounded', 'tense', 'go'],
};
const R_COLORED = ['ɝ', 'ɚ'];

/* The features, in the order they're shown, and what each value means in the mouth */
const CONSONANT_FEATURES = {
  Voicing: {
    voiceless: 'The vocal folds don’t vibrate.',
    voiced: 'The vocal folds vibrate. You can feel it with a hand on your throat.',
  },
  Place: {
    bilabial: 'Made with both lips.',
    labiodental: 'Made with the lower lip against the upper teeth.',
    dental: 'Made with the tip of the tongue at the upper teeth.',
    alveolar: 'Made with the front of the tongue at the ridge behind the upper teeth.',
    'post-alveolar': 'Made with the front of the tongue just behind the ridge.',
    palatal: 'Made with the middle of the tongue at the hard palate.',
    velar: 'Made with the back of the tongue at the soft palate, or velum.',
    glottal: 'Made with the vocal folds themselves.',
    'labial-velar': 'Made in two places: the lips are rounded and the back of the tongue is raised to the velum.',
  },
  Manner: {
    plosive: 'The air is stopped completely, then let go.',
    nasal: 'The mouth is closed and the velum is down, so the air leaves through the nose.',
    fricative: 'The gap is so narrow that the air hisses through it.',
    affricate: 'A plosive that opens into a fricative.',
    approximant: 'The gap is narrow, but too wide for the air to hiss.',
    'lateral approximant': 'The tongue touches the ridge, and the air flows around its sides.',
    'tap/flap': 'The tongue touches the ridge for an instant.',
  },
};
const VOWEL_FEATURES = {
  Height: {
    high: 'The tongue is close to the roof of the mouth.',
    mid: 'The tongue is halfway between high and low.',
    low: 'The tongue is low and the mouth is open.',
  },
  Backness: {
    front: 'The tongue is highest at the front.',
    central: 'The tongue is highest in the middle.',
    back: 'The tongue is highest at the back.',
  },
  Roundness: {
    rounded: 'The lips are rounded.',
    unrounded: 'The lips are spread or relaxed.',
  },
};
/* The IPA chart calls high vowels close, and low ones open. */
const NAMES = { high: 'high (close)', low: 'low (open)' };
const TENSENESS = {
  tense: 'Longer, with the tongue and lips further from rest.',
  lax: 'Shorter, with the tongue and lips closer to rest.',
};
const TENSENESS_OF_R = { tense: 'Used in stressed syllables.', lax: 'Used in unstressed syllables.' };
const R_COLORING = {
  'r-colored': 'The tongue bunches or curls up, as for [ɹ].',
  'not r-colored': 'The tongue stays flat.',
};

export const SYMBOLS = [...Object.keys(CONSONANTS), ...Object.keys(VOWELS)];
export const isVowel = (symbol) => symbol in VOWELS;
export const isDiphthong = (symbol) => isVowel(symbol) && VOWELS[symbol][1] !== '';
/** A word that has the sound. */
export const example = (symbol) => (CONSONANTS[symbol] ?? VOWELS[symbol])[3];
export const place = (symbol) => CONSONANTS[symbol]?.[1];
export const manner = (symbol) => CONSONANTS[symbol]?.[2];

/* Tense and lax, and r-coloring, only count where nothing else tells two vowels apart. */
const sameShape = (symbol) => Object.keys(VOWELS).filter((other) =>
  VOWELS[other][0] === VOWELS[symbol][0] && VOWELS[other][1] === VOWELS[symbol][1]);
const hasR = (symbol) => R_COLORED.includes(symbol);
const tellsTenseness = (symbol) => sameShape(symbol).filter((other) => hasR(other) === hasR(symbol)).length > 1;
const tellsR = (symbol) => sameShape(symbol).some((other) => hasR(other) !== hasR(symbol));

/** The sound's description, as in "voiceless alveolar fricative". */
export function describe(symbol) {
  if (!isVowel(symbol)) return CONSONANTS[symbol].slice(0, 3).join(' ');
  const [start, end, tenseness] = VOWELS[symbol];
  if (end) return `diphthong from ${start} to ${end}`;
  return [tellsTenseness(symbol) && tenseness, hasR(symbol) && 'r-colored', start, 'vowel'].filter(Boolean).join(' ');
}

/** The sound's features. Each has its `value` and all its `options`, with a `label` and what they
 * mean. An option's `symbol` is the sound that a change of this feature alone leads to, or
 * undefined if English has no such sound. A diphthong has features for where it "starts" and
 * where it "ends" (`part`). */
export function features(symbol) {
  const row = (name, meanings, value, lookUp, part = '') => ({
    name, part, value,
    options: Object.entries(meanings).map(([option, meaning]) => ({
      value: option, label: NAMES[option] ?? option, meaning, symbol: option === value ? symbol : lookUp(option),
    })),
  });
  if (!isVowel(symbol)) {
    return Object.entries(CONSONANT_FEATURES).map(([name, meanings], i) => {
      const own = CONSONANTS[symbol].slice(0, 3);
      return row(name, meanings, own[i], (option) => Object.keys(CONSONANTS).find((other) =>
        CONSONANTS[other].slice(0, 3).every((value, j) => value === (j === i ? option : own[j]))));
    });
  }
  const [start, end, tenseness] = VOWELS[symbol];
  const rows = [];
  for (const [part, shape] of end ? [['starts', start], ['ends', end]] : [['', start]]) {
    Object.entries(VOWEL_FEATURES).forEach(([name, meanings], i) => {
      const own = shape.split(' ');
      rows.push(row(name, meanings, own[i], (option) => {
        const changed = own.with(i, option).join(' ');
        return vowel(part === 'ends' ? start : changed, part === 'ends' ? changed : end, tenseness, hasR(symbol));
      }, part));
    });
  }
  if (tellsTenseness(symbol)) {
    rows.push(row('Tense or lax', hasR(symbol) ? TENSENESS_OF_R : TENSENESS, tenseness,
      (option) => vowel(start, end, option, hasR(symbol))));
  }
  if (tellsR(symbol)) {
    rows.push(row('R-coloring', R_COLORING, hasR(symbol) ? 'r-colored' : 'not r-colored',
      (option) => vowel(start, end, tenseness, option === 'r-colored')));
  }
  return rows;
}

/* The vowel of this shape. Of a tense and a lax one, the one that's as tense as the vowel that
 * the change started from. A diphthong that ends where it starts isn't one. */
function vowel(start, end, tenseness, rColored) {
  const found = Object.keys(VOWELS).filter((symbol) => VOWELS[symbol][0] === start
    && VOWELS[symbol][1] === (end === start ? '' : end) && hasR(symbol) === rColored);
  return found.find((symbol) => VOWELS[symbol][2] === tenseness) ?? found[0];
}

/* ---- Transcription ----
 * A text is a list of phrases, a phrase has words, and a word has sounds:
 * { symbol, stress, original, segment }. `segment` is the engine's own record of the sound. */

/** The engine's reading of a text as phrases of words, in the symbols above. `pronounce(word)`
 * gives the engine's segments for a word on its own. */
export function transcribe(phrases, pronounce) {
  return phrases.map(({ segments, words, intonation, pause }) => {
    const spelled = [...words];
    const split = [];
    let segment, rest = [];
    for (segment of segments) {
      rest.push(segment);
      if (segment.wordEnd) { split.push(rest); rest = []; }
    }
    return {
      intonation, pause,
      words: split.map((segmentsOfWord) => {
        const text = spelled.shift();
        if (text === 'uh-oh') segmentsOfWord.splice(1, 0, { ipa: 'ʔ' }); // the dictionary leaves it out
        return { text: text.replace(/^i\b/, 'I'), sounds: normalize(segmentsOfWord, () => pronounce(text)) };
      }),
    };
  });
}

/* The engine writes a few things that General American doesn't have. */
function normalize(segments, pronounce) {
  const sounds = [];
  segments.forEach((segment, i) => {
    let { ipa, stress = 0 } = segment;
    const before = sounds.at(-1), after = segments[i + 1];
    if (ipa === 'g') ipa = 'ɡ';
    if (ipa === 'ɫ') ipa = 'l'; // engineSymbol() puts it back
    if (ipa === 'ɝ' && !stress) ipa = 'ɚ'; // "her", unstressed
    if (ipa === 'ɹ' && before?.symbol === 'ə' && !(after && isVowel(after.ipa))) {
      before.symbol = before.original.symbol = 'ɚ'; // "for", unstressed
      return;
    }
    // "button", "didn't": no tap before [ən] that follows a stressed syllable
    const stressed = before?.stress || (before?.symbol === 'ɹ' && sounds.at(-2)?.stress);
    if (ipa === 'ɾ' && stressed && after?.ipa === 'ə' && segments[i + 2]?.ipa === 'n') ipa = pronounce()[i].ipa;
    sounds.push({ symbol: ipa, stress, original: { symbol: ipa, stress }, segment });
  });
  return sounds;
}

/** Make a sound another one. The reduced vowels are always unstressed, and [ɝ] is always stressed. */
export function change(sound, symbol) {
  const { stress } = sound.original;
  sound.symbol = symbol;
  sound.stress = symbol === sound.original.symbol ? stress : 'əɚ'.includes(symbol) ? 0 : symbol === 'ɝ' ? stress || 2 : stress;
}

/* Which consonants can start a syllable: IPA puts the stress mark before them. */
const ONSET = /^([^ŋɾ]|[pbkɡfs]l|[pbtdkɡfθʃ]ɹ|[tdkɡsθ]w|[pbtdkɡfvmnhsθl]j|s[ptkmnf]|sp[lɹj]|st[ɹj]|sk[lɹwj])$/;

/** The stress mark, if any, that goes before each sound of a word. */
export function stressMarks(sounds) {
  const marks = sounds.map(() => '');
  const firstVowel = sounds.findIndex(({ symbol }) => isVowel(symbol));
  sounds.forEach(({ symbol, stress }, i) => {
    if (!stress || !isVowel(symbol)) return;
    let start = i, onset = '';
    while (start > 0 && !isVowel(sounds[start - 1].symbol)) {
      onset = sounds[start - 1].symbol.replace('tʃ', 'ʧ').replace('dʒ', 'ʤ') + onset;
      if (!ONSET.test(onset) && start > firstVowel) break;
      start--;
    }
    marks[start] = stress === 1 ? 'ˈ' : 'ˌ';
  });
  return marks;
}

export const ipaOf = (sounds) => stressMarks(sounds).map((mark, i) => mark + sounds[i].symbol).join('');

/* CMUdict's symbols (chimera/README.md). A digit is the vowel's stress: 0 for none. It has no
 * symbol for a tap, which is how T and D are said before an unstressed vowel. */
const ARPABET = {
  p: 'P', b: 'B', t: 'T', d: 'D', k: 'K', ɡ: 'G', m: 'M', n: 'N', ŋ: 'NG', f: 'F', v: 'V', θ: 'TH', ð: 'DH',
  s: 'S', z: 'Z', ʃ: 'SH', ʒ: 'ZH', h: 'HH', tʃ: 'CH', dʒ: 'JH', ɹ: 'R', j: 'Y', w: 'W', l: 'L', ɾ: '[TD](?= [A-Z]+0)',
  i: 'IY\\d', ɪ: 'IH\\d', ɛ: 'EH\\d', æ: 'AE\\d', ə: 'AH0', ʌ: 'AH[12]', ɑ: 'AA\\d', ɔ: 'AO\\d', ʊ: 'UH\\d',
  u: 'UW\\d', ɝ: 'ER[12]', ɚ: 'ER0', eɪ: 'EY\\d', aɪ: 'AY\\d', ɔɪ: 'OY\\d', aʊ: 'AW\\d', oʊ: 'OW\\d',
};

/** A word that sounds like this, if there is one: the one spelled most like `spelling`, or else
 * the most common. `dictionary` has lines of a word, a tab and its pronunciation, from common to
 * rare. */
export function wordSaid(symbols, spelling, dictionary) {
  if (!symbols.every((symbol) => ARPABET[symbol])) return undefined;
  const line = new RegExp(`^(.+)\\t${symbols.map((symbol) => ARPABET[symbol]).join(' ')}$`, 'gm');
  const words = Array.from(dictionary.matchAll(line), ([, word]) => word);
  const difference = new Map(words.map((word) => [word, editDistance(word, spelling)]));
  return words.sort((a, b) => difference.get(a) - difference.get(b))[0]?.replace(/^i$/, 'I');
}

/* How many letters to add, drop or replace to turn one word into the other */
function editDistance(a, b) {
  let row = Array.from({ length: b.length + 1 }, (_, i) => i);
  for (let i = 1; i <= a.length; i++) {
    const next = [i];
    for (let j = 1; j <= b.length; j++) {
      next[j] = Math.min(row[j] + 1, next[j - 1] + 1, row[j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
    }
    row = next;
  }
  return row[b.length];
}

/* ---- What to ask of the engine ---- */

/* At the end of a syllable English [l] is "dark": the back of the tongue rises too. */
export const isDark = (sounds, i) => sounds[i].symbol === 'l' && !(sounds[i + 1] && isVowel(sounds[i + 1].symbol));
const engineSymbol = (symbol, dark) => (symbol === 'ɡ' ? 'g' : dark ? 'ɫ' : symbol);

/* The engine closes the mouth for a [ð] after a pause, as in a quick "the". After a vowel, even
 * one too short to hear, it doesn't. */
const LEAD_IN = { ipa: 'ə', dur: 0.001 };

/** Phrases as the engine takes them, and in `said` the sound that each of their segments is. */
export function script(phrases) {
  const said = [];
  return {
    said,
    phrases: phrases.map(({ words, intonation, pause }) => {
      const segments = [];
      if (words[0].sounds[0].symbol === 'ð') { segments.push(LEAD_IN); said.push(undefined); }
      for (const { sounds } of words) {
        sounds.forEach((sound, i) => {
          const ipa = engineSymbol(sound.symbol, isDark(sounds, i));
          segments.push({ ...sound.segment, ipa, stress: sound.stress, wordEnd: i === sounds.length - 1 });
          said.push(sound);
        });
      }
      return { segments, intonation, pause };
    }),
  };
}

/** The engine's segments for a sound on its own, which is at index `at`. Some sounds can only be
 * heard next to a vowel, and then `why` says so. */
export function soundAlone(symbol, dark = false) {
  const schwa = { ipa: 'ə', dur: 0.14 }, sound = { ipa: engineSymbol(symbol, dark) };
  if (isVowel(symbol)) return { segments: [{ ...sound, dur: isDiphthong(symbol) ? 0.5 : 0.4, stress: 1 }], at: 0 };
  switch (manner(symbol)) {
    case 'tap/flap':
      return { segments: [schwa, sound, schwa], at: 1, why: 'A tap is a quick touch between two sounds, so it’s said between two short [ə].' };
    case 'plosive':
    case 'affricate':
      if (symbol === 'ʔ') return { segments: [schwa, sound, schwa], at: 1, why: 'It’s only a silence that cuts off the voice, so it’s said between two short [ə].' };
      return { segments: [{ ...sound, dur: 0.12 }, schwa], at: 0, why: 'It’s barely heard until the mouth opens, so it’s said with a short [ə].' };
    case 'approximant':
      if (symbol !== 'ɹ') return { segments: [{ ...sound, dur: 0.16 }, schwa], at: 0, why: 'It’s a glide into the next vowel, so it’s said with a short [ə].' };
  }
  const before = symbol === 'ð' ? [LEAD_IN] : [];
  return { segments: [...before, { ...sound, dur: 0.6 }], at: before.length };
}
