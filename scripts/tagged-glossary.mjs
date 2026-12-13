// Tagged glossary entries for MyST.
//   Term {tags}`math, probability`      inside a normal {glossary}
//   :::{tagged-glossary} probability    lists every term with that tag

const entriesByFile = new Map();
const textOf = (n) => n.value ?? (n.children ?? []).map(textOf).join('');
const parseTags = (s = '') => s.split(',').map((t) => t.trim().toLowerCase()).filter(Boolean);

const tagsRole = {
  name: 'tags',
  body: { type: String, required: true },
  run: (data) => [{ type: 'glossaryTags', tags: parseTags(data.body) }],
};

const listDirective = {
  name: 'tagged-glossary',
  arg: { type: String, required: true, doc: 'Comma-separated tags; matches any of them.' },
  run: (data) => [{ type: 'div', class: 'tagged-glossary', data: { tags: parseTags(data.arg) }, children: [] }],
};

const collect = {
  name: 'collect-tagged-terms',
  stage: 'document',
  plugin: (_opts, utils) => (tree, file) => {
    const entries = [];
    for (const list of utils.selectAll('glossary > definitionList', tree)) {
      let entry;
      for (const node of list.children) {
        if (node.type === 'definitionTerm') {
          const marks = node.children.filter((c) => c.type === 'glossaryTags');
          node.children = node.children.filter((c) => c.type !== 'glossaryTags');
          const last = node.children.at(-1);
          if (last?.type === 'text') last.value = last.value.trimEnd();
          entry = { term: node, tags: marks.flatMap((m) => m.tags), definitions: [] };
          if (entry.tags.length) entries.push(entry);
        } else {
          entry?.definitions.push(node);
        }
      }
    }
    entriesByFile.set(file.path, entries);
  },
};

// Copies must not reuse the originals' anchors, or {term} links become ambiguous.
function copy(node) {
  const { identifier, label, html_id, indexEntries, key, children, ...rest } = node;
  const isRef = node.type === 'crossReference' || node.type === 'cite';
  return {
    ...structuredClone(rest),
    ...(isRef ? { identifier, label } : {}),
    ...(children ? { children: children.map(copy) } : {}),
  };
}

const fill = {
  name: 'fill-tagged-glossary',
  stage: 'project',
  plugin: (_opts, utils) => (tree, file) => {
    const all = [...entriesByFile.values()].flat();
    for (const target of utils.selectAll('div[class=tagged-glossary]', tree)) {
      const wanted = target.data.tags;
      const hits = all
        .filter((e) => e.tags.some((t) => wanted.includes(t)))
        .sort((a, b) => textOf(a.term).localeCompare(textOf(b.term)));
      if (!hits.length) file.message(`No glossary terms tagged: ${wanted.join(', ')}`);
      // Turn the placeholder into ordinary nodes, so exports understand it too.
      delete target.class;
      delete target.data;
      if (!hits.length) {
        // An empty definition list would break a LaTeX build.
        target.type = 'paragraph';
        target.children = [{ type: 'text', value: `No terms tagged ${wanted.join(', ')}.` }];
        continue;
      }
      target.type = 'definitionList';
      target.children = hits.flatMap((e) => [e.term, ...e.definitions].map(copy));
    }
  },
};

export default {
  name: 'Tagged glossary',
  roles: [tagsRole],
  directives: [listDirective],
  transforms: [collect, fill],
};