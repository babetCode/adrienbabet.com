// Topic index and term links for MyST.
//   ## Rank {topics}`Rank, Matrix; rank of`    files a heading under topics in the index
//   ```{show-index}                            MyST's index directive: shows the index
//
// {topics} goes at the end of a heading, a result's title or a paragraph, and doesn't show.
// Topics are separated by commas; `topic; subtopic` nests. Every definition box (a labeled
// `div` that embeds a glossary term) is in the index without a tag, and a foundation's version
// of a term, such as `Natural number in Lean`, is also under `Natural number; in Lean`.
//
// Every heading of a page with a `page-` label gets the label `section-<page>-<heading>`, and
// a tagged paragraph above the first heading `intro-<page>`, unless a label is written above it.
//
// The plugin also sends {term} links to the term's box, if the book has one, and moves the
// box's label onto the definition inside it, so that a link's preview leaves out the box.
//
// MyST runs a plugin's `document` transforms on every page, then resolves links and builds
// the index, then runs the `project` transforms. It runs in the book's folder.

import { existsSync, readFileSync, readdirSync, statSync } from 'node:fs';
import { dirname, join, relative } from 'node:path';

const text = (value) => ({ type: 'text', value });
const textOf = (n) => n.value ?? (n.children ?? []).map(textOf).join('');
const kebab = (s) => s.normalize('NFD').replace(/\p{Diacritic}/gu, '').toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '');
const field = (source, name) => source.match(/^---\n([\s\S]*?)\n---/)?.[1]
  .match(new RegExp(`^${name}:\\s*(.*?)\\s*$`, 'm'))?.[1].replace(/^(["'])(.*)\1$/, '$2');

// What `parse` makes of a file, a list, kept until the file changes. Home has no glossary, for
// one, so a file that isn't there makes an empty list.
const parsed = new Map();
function read(path, parse) {
  if (!existsSync(path)) return [];
  const key = `${parse.name} ${path}`;
  const { mtimeMs } = statSync(path);
  if (parsed.get(key)?.mtimeMs !== mtimeMs) parsed.set(key, { mtimeMs, value: parse(readFileSync(path, 'utf8')) });
  return parsed.get(key).value;
}

// ---- what the book's source says, whatever order MyST reads the pages in

/** Each glossary term's anchor, and its name as the glossary spells it. */
function parseTerms(source) {
  return [...source.matchAll(/^([^:\n%`].*?)\s*\{tags\}`[^`]*`\s*$/gm)].map(([, name]) => [`term-${name.toLowerCase()}`, name]);
}
const parseIncludes = (source) => [...source.matchAll(/^`{3,}\{include\}\s+(\S+)\s*$/gm)].map(([, path]) => path);
function termNames() {
  const page = join(process.cwd(), 'glossary.md');
  const files = [page, ...read(page, parseIncludes).map((path) => join(dirname(page), path))];
  return new Map(files.flatMap((file) => read(file, parseTerms)));
}

/** Each definition box: the anchor of the term it embeds, and its label. */
function parseBoxes(source) {
  return [...source.matchAll(/^\(([^)\s]+)\)=\n(?:(?::{3,}\{|:class:|%).*\n)+`{3,}\{embed\}\s+#(term-.*?)\s*$/gm)]
    .map(([, label, term]) => [term.toLowerCase(), label]);
}
function boxLabels() {
  const pages = readdirSync(process.cwd(), { recursive: true }).filter((f) => f.endsWith('.md') && !f.startsWith('_build'));
  return new Map(pages.flatMap((page) => read(join(process.cwd(), page), parseBoxes)));
}

/** The book's pages in the order of its TOC. */
const parseToc = (source) => [...source.matchAll(/^\s*-?\s*file:\s*(\S+)\s*$/gm)].map(([, file]) => file);

// ---- {topics}

const topicsRole = {
  name: 'topics',
  body: { type: String, required: true, doc: 'Comma-separated topics; `topic; subtopic` nests.' },
  run: (data) => [{ type: 'indexTopics', topics: data.body.split(',').map((t) => t.split(';').map((s) => s.trim())) }],
};

/** Take a node's {topics} off it. */
function takeTopics(node) {
  const marks = node.children?.filter((c) => c.type === 'indexTopics') ?? [];
  if (!marks.length) return [];
  node.children = node.children.filter((c) => c.type !== 'indexTopics');
  const last = node.children.at(-1);
  if (last?.type === 'text') last.value = last.value.trimEnd();
  return marks.flatMap((m) => m.topics);
}

// page → { title, places }, each place { topics, kind, name, identifier, label, html_id }, where
// `name` is what the index calls it: a node of the page, such as its heading.
const pages = new Map();

const collect = {
  name: 'collect-index-places',
  stage: 'document',
  plugin: (_opts, utils) => (tree, file) => {
    const source = readFileSync(file.path, 'utf8');
    const page = relative(process.cwd(), file.path);
    const pageName = field(source, 'label')?.match(/^page-(.*)/)?.[1];
    const names = termNames();
    const boxes = boxLabels();
    const places = [];

    /** Label a node that has no written label; its label is also its anchor. */
    const name = (node, ...words) => {
      if (!pageName || (node.identifier && !node.implicit)) return;
      const label = words.join('-');
      Object.assign(node, { identifier: label, label, html_id: label });
      delete node.implicit;
    };
    const add = (node, topics, kind, called) => {
      if (!node.identifier || node.implicit) file.message(`{topics} here needs a label above it, so the index can link to it: ${textOf(called)}`, node);
      const { identifier, html_id } = node;
      const spelled = topics.map(([topic, sub]) => [names.get(`term-${topic.toLowerCase()}`) ?? topic, sub]);
      places.push({ topics: spelled, kind, name: called, identifier, label: node.label, html_id });
      // MyST's index gives the project transform the URL of each place's page.
      node.indexEntries = [{ entry: spelled[0][0], emphasis: false }];
    };

    let headingSeen = false;
    for (const node of utils.selectAll('heading,proof,paragraph,div', tree)) {
      if (node.type === 'heading') {
        headingSeen = true;
        const topics = takeTopics(node);
        name(node, 'section', pageName, kebab(textOf(node)));
        if (topics.length) add(node, topics, 'heading', node);
      } else if (node.type === 'proof') {
        const title = node.children.find((c) => c.type === 'admonitionTitle');
        const topics = title ? takeTopics(title) : [];
        if (topics.length) add(node, topics, `proof:${node.kind}`, title);
      } else if (node.type === 'paragraph') {
        const topics = takeTopics(node);
        if (!topics.length) continue;
        if (!headingSeen) name(node, 'intro', pageName);
        add(node, topics, 'paragraph', text(headingSeen ? 'discussion' : 'introduction'));
      } else if (node.identifier) {
        const embed = utils.selectAll('embed', node)[0];
        const term = names.get((embed?.source?.label ?? '').toLowerCase());
        if (term && boxes.get(`term-${term.toLowerCase()}`) === node.label) {
          const [, plain, foundation] = term.match(/^(.*) (in (?:ZFC|Lean))$/) ?? [];
          const under = names.get(`term-${plain?.toLowerCase()}`);
          add(node, [[term], ...(under ? [[under, foundation]] : [])], 'definition', text('definition'));
        }
      }
    }
    pages.set(page, { ...pages.get(page), title: field(source, 'title') ?? page, places });

    // {term} links: MyST resolves the new target like any other label.
    for (const link of utils.selectAll('crossReference', tree)) {
      const label = boxes.get(link.identifier);
      if (label) Object.assign(link, { identifier: label.toLowerCase(), label });
    }
  },
};

// ---- the box's label, and the index

/** A copy of a place's name to go in a link: its text and math, without links of its own. */
const nameNodes = (node) => (node.children ?? [node]).flatMap((n) => {
  if (['link', 'crossReference', 'cite', 'footnoteReference'].includes(n.type)) return n.children ? nameNodes(n) : [];
  const { key, position, ...copy } = n;
  return [{ ...copy, ...(n.children ? { children: nameNodes(n) } : {}) }];
});

/** Topics by name: each its places, in book order, and its subtopics. */
function topicsOf(order) {
  const topics = new Map();
  const at = (map, name) => map.get(name) ?? map.set(name, { places: [], subs: new Map() }).get(name);
  for (const page of order) {
    for (const place of pages.get(page).places) {
      for (const [name, sub] of place.topics) {
        const topic = at(topics, name);
        (sub ? at(topic.subs, sub) : topic).places.push({ page, ...place });
      }
    }
  }
  return topics;
}

/** A topic's places as inline nodes: `Page (place, place); Page (place)`, the definition's page
 *  first and the definition first on it. */
function placeNodes(places) {
  const byPage = new Map();
  for (const place of places) byPage.set(place.page, [...(byPage.get(place.page) ?? []), place]);
  const defines = (place) => (place.kind === 'definition' ? 0 : 1);
  const groups = [...byPage].map(([page, list]) => [page, list.toSorted((a, b) => defines(a) - defines(b))])
    .sort(([, a], [, b]) => defines(a[0]) - defines(b[0]));
  return groups.flatMap(([page, list], i) => [
    text(`${i ? '; ' : ''}${pages.get(page).title} (`),
    ...list.flatMap(({ kind, name, identifier, label, html_id }, j) => [
      ...(j ? [text(', ')] : []),
      { type: 'crossReference', kind, identifier, label, html_id, ...pages.get(page).address, resolved: true, children: nameNodes(name) },
    ]),
    text(')'),
  ]);
}

const byName = ([a], [b]) => a.localeCompare(b, 'en', { sensitivity: 'base' });
function topicItem([name, { places, subs }]) {
  return {
    type: 'listItem',
    spread: false,
    children: [
      { type: 'strong', children: [text(name)] },
      ...(places.length ? [text(': '), ...placeNodes(places)] : []),
      ...(subs.size ? [{ type: 'list', ordered: false, spread: false, children: [...subs].sort(byName).map(([sub, { places: of }]) => (
        { type: 'listItem', spread: false, children: [text(`${sub}: `), ...placeNodes(of)] })) }] : []),
    ],
  };
}

const layOut = {
  name: 'lay-out-index',
  stage: 'project',
  plugin: (_opts, utils) => (tree) => {
    for (const div of utils.selectAll('div', tree)) {
      const definition = div.identifier && utils.selectAll('embed > definitionList', div)[0];
      if (!definition) continue;
      const { identifier, label, html_id } = div;
      Object.assign(definition, { identifier, label, html_id });
      for (const key of ['identifier', 'label', 'html_id']) delete div[key];
    }

    for (const block of utils.selectAll('block', tree).filter((b) => b.data?.part === 'index')) {
      // MyST's index links to one place or more on every page: learn the pages' addresses. When
      // `make dev` rebuilds a page MyST leaves the index as it was, and this lays it out anew.
      const found = new Map(utils.selectAll('crossReference', block).map((x) => [x.identifier, x]));
      for (const page of pages.values()) {
        const link = page.places.map((p) => found.get(p.identifier)).find((x) => x?.url);
        if (link) page.address = { url: link.url, dataUrl: link.dataUrl, remote: true };
      }
      const toc = read(join(process.cwd(), 'myst.yml'), parseToc);
      const topics = topicsOf(toc.filter((page) => pages.get(page)?.address));
      const letters = new Map();
      for (const topic of [...topics].sort(byName)) {
        const first = topic[0].normalize('NFD')[0].toUpperCase();
        const letter = /[A-Z]/.test(first) ? first : 'Other';
        letters.set(letter, [...(letters.get(letter) ?? []), topicItem(topic)]);
      }
      block.children = [...block.children.filter((c) => c.type !== 'definitionList'), {
        type: 'definitionList',
        children: [...letters].flatMap(([letter, items]) => [
          { type: 'definitionTerm', identifier: `index-heading-${letter.toLowerCase()}`, label: `index-heading-${letter.toLowerCase()}`, html_id: `index-heading-${letter.toLowerCase()}`, children: [text(letter)] },
          { type: 'definitionDescription', children: [{ type: 'list', ordered: false, spread: false, children: items }] },
        ]),
      }];
    }
  },
};

export default {
  name: 'Book index',
  roles: [topicsRole],
  transforms: [collect, layOut],
};
