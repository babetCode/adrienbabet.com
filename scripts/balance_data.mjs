#!/usr/bin/env node
// Measure the Human Balance Evaluation Database (HBEDB) once and write the compact
// results that sites/math/balance.md's widgets load from /data/balance/.
//
//   make balance-data          (or: node scripts/balance_data.mjs)
//
// The first run downloads the dataset (374 MB zip) from PhysioNet into .cache/hbedb/,
// which is gitignored; later runs reuse it. The measures come from the widget's own
// code (static/widgets/balance/balance.mjs), so the page and these files agree.
// Commit the output in static/data/balance/.

import { execFileSync } from 'node:child_process';
import { createWriteStream, existsSync, mkdirSync, readdirSync, readFileSync, renameSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { Readable } from 'node:stream';
import { pipeline } from 'node:stream/promises';
import { fileURLToPath } from 'node:url';
import { Core as C, Data, P3 } from '../static/widgets/balance/balance.mjs';

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..');
const CACHE = join(ROOT, '.cache', 'hbedb');
const ZIP = join(CACHE, 'hbedb-1.0.0.zip');
const ZIP_URL = 'https://physionet.org/content/hbedb/get-zip/1.0.0/';
const SRC = join(CACHE, 'human-balance-evaluation-database-1.0.0');
const OUT = join(ROOT, 'static', 'data', 'balance');

async function download() {
  if (existsSync(ZIP)) return;
  mkdirSync(CACHE, { recursive: true });
  console.log(`Downloading ${ZIP_URL} (374 MB) into .cache/hbedb/ …`);
  const response = await fetch(ZIP_URL);
  if (!response.ok) throw new Error(`Download failed: ${response.status} ${response.statusText}`);
  await pipeline(Readable.fromWeb(response.body), createWriteStream(`${ZIP}.part`));
  renameSync(`${ZIP}.part`, ZIP);
}

function extract() {
  if (existsSync(join(SRC, 'BDSinfo.txt'))) return;
  console.log('Extracting …');
  execFileSync('unzip', ['-q', '-o', ZIP, '-d', CACHE], { stdio: 'inherit' });
}

function readTrials() {
  const info = P3.parseInfo(readFileSync(join(SRC, 'BDSinfo.txt'), 'utf8'));
  const heads = readdirSync(SRC).filter((f) => /^BDS\d+\.hea$/.test(f)).sort();
  const trials = [];
  for (const name of heads) {
    const hdr = C.parseWFDBHeader(readFileSync(join(SRC, name), 'utf8'), name);
    const files = new Map();
    for (const file of new Set(hdr.signals.map((s) => s.file))) {
      const buf = readFileSync(join(SRC, file));
      files.set(file, buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.length));
    }
    trials.push(P3.trialFromWFDB(hdr, C.wfdbChannels(hdr, files), info));
  }
  const unknown = trials.filter((t) => t.cond === 'Unknown');
  if (unknown.length) throw new Error(`${unknown.length} trials have no condition in BDSinfo.txt (e.g. ${unknown[0].id}).`);
  return P3.numberReps(trials);
}

const kb = (bytes) => `${(bytes / 1024).toFixed(0)} KB`;
const p = (x) => `p ${C.fmtP(x.p)}, r = ${C.fmt(x.effect, 2)}`;

async function main() {
  await download();
  extract();
  const trials = readTrials();
  console.log(`Read ${trials.length} trials.`);

  // Replace the generated files; keep README.md.
  rmSync(join(OUT, 'people'), { recursive: true, force: true });
  for (const f of existsSync(OUT) ? readdirSync(OUT) : []) if (/^cohort-\d+\.json$/.test(f)) rmSync(join(OUT, f));
  mkdirSync(join(OUT, 'people'), { recursive: true });

  const curves = new Map(); // subject id -> { trim: conditionCurves }
  let summary = null;
  for (const trim of Data.TRIMS) {
    const started = Date.now();
    const res = P3.summarize(await P3.measure(trials, trim));
    for (const s of res.subjects) {
      if (!curves.has(s.id)) curves.set(s.id, {});
      curves.get(s.id)[trim] = P3.conditionCurves(s);
    }
    for (const t of res.trials) { delete t.m.psd; delete t.m.sda; } // free memory; only the numbers are kept
    writeFileSync(join(OUT, `cohort-${trim}.json`), JSON.stringify(Data.cohortFile(res, trim)));
    console.log(`Trim ${trim} s: measured in ${((Date.now() - started) / 1000).toFixed(0)} s.`);
    if (trim === 0) summary = res;
  }

  const bySubject = new Map();
  for (const t of trials) { if (!bySubject.has(t.subject)) bySubject.set(t.subject, []); bySubject.get(t.subject).push(t); }
  for (const [id, own] of bySubject) {
    writeFileSync(join(OUT, 'people', `${id}.json`), JSON.stringify(Data.personFile(id, own, curves.get(id))));
  }

  // What the page's prose should agree with (no trim).
  const K = summary.cohort, subs = summary.subjects;
  const size = (f) => statSync(join(OUT, f)).size;
  const people = readdirSync(join(OUT, 'people')).map((f) => size(join('people', f)));
  console.log(`\nWrote static/data/balance/: cohort files ${Data.TRIMS.map((t) => kb(size(`cohort-${t}.json`))).join(', ')}; ` +
    `${people.length} people files, ${kb(people.reduce((a, b) => a + b, 0))} in all (largest ${kb(Math.max(...people))}).`);
  console.log(`\n${subs.length} people (${subs.filter((s) => s.ageGroup === 'Young').length} young, ${subs.filter((s) => s.ageGroup === 'Old').length} old; ` +
    `${subs.filter((s) => s.sex === 'F').length} F, ${subs.filter((s) => s.sex === 'M').length} M), ${summary.trials.length} trials, ${K.nFull} with all four conditions.`);
  console.log('Median 95% ellipse area by condition (cm²):', K.byCond.map((b) => `${b.key} ${C.fmt(b.medArea, 2)}`).join(', '));
  console.log('Median mean velocity by condition (cm/s):', K.byCond.map((b) => `${b.key} ${C.fmt(b.medVel, 2)}`).join(', '));
  console.log(`Eyes closed vs open, firm: ${p(K.ecVsEoFirm)}; foam: ${p(K.ecVsEoFoam)}. Foam vs firm, eyes open: ${p(K.foamVsFirm)}.`);
  console.log(`Romberg quotient firm → foam: ${C.fmt(K.medRqFirm, 2)} → ${C.fmt(K.medRqFoam, 2)} (${p(K.interaction)}); rises for ${(K.fracRqRises * 100).toFixed(0)}% of people.`);
  console.log(`Foam ratio, eyes open ${C.fmt(K.medFrEO, 2)}, eyes closed ${C.fmt(K.medFrEC, 2)}. EC foam ÷ EO firm median area: ${C.fmt(K.byCond[3].medArea / K.byCond[0].medArea, 2)}.`);
  console.log('Old vs young (Mann–Whitney):', K.age.map((a) => `${a.key} ${C.fmt(a.medO / a.medY, 2)}× (${p(a)})`).join('; '));
  console.log('Sex, SD of log area F/M:', K.sex.map((r) => `${r.key} ${C.fmt(r.sdF, 2)}/${C.fmt(r.sdM, 2)} p ${C.fmtP(r.p)}, CV ${C.fmt(r.cvF, 0)}/${C.fmt(r.cvM, 0)}%`).join('; '));
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
