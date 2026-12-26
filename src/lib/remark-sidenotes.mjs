import { visit } from 'unist-util-visit';

/**
 * Turns GFM footnotes (`text[^1]` ... `[^1]: note`) into Tufte-style margin
 * sidenotes instead of end-of-document endnotes (SPEC §5: "Margin sidenotes
 * that flow inline below the paragraph on narrow viewports... Expose as an
 * MDX component <Sidenote> and a markdown-friendly footnote fallback.").
 *
 * Standard `[^1]` markdown IS the fallback here — this plugin just changes
 * where the definition's content ends up (inline at the reference point, as
 * a `sidenote` mdast node) instead of collected at the bottom of the page.
 * Pair with the `sidenote` remark-rehype handler to turn that node into
 * actual markup, and with the CSS in global.css for the margin/inline
 * placement.
 *
 * Popover mode (`{ popover: (path) => boolean }`, decided per source file):
 * the notes leave the margin entirely. Each reference becomes a `popnote`
 * node (a numbered button that opens the note in a popover) and every note
 * is also collected into an `endnotes` node appended to the document, so
 * the full text is always readable at the bottom of the page. Repeated
 * references to one footnote share a number there, with one back-link per
 * reference.
 */
export function remarkSidenotes({ popover } = {}) {
  return (tree, file) => {
    const popoverMode = Boolean(popover?.(file.path ?? file.history?.[0] ?? ''));
    const definitions = new Map();

    // Collect definitions and drop them from the tree — their content moves
    // to live inline at the reference site instead.
    const toRemove = [];
    visit(tree, 'footnoteDefinition', (node, index, parent) => {
      definitions.set(node.identifier, node.children);
      toRemove.push({ parent, index });
    });
    for (const { parent, index } of toRemove.reverse()) {
      parent.children.splice(index, 1);
    }

    if (popoverMode) {
      popnotes(tree, definitions);
      return;
    }

    let counter = 0;
    visit(tree, 'footnoteReference', (node, index, parent) => {
      let children = definitions.get(node.identifier);
      if (!children) return; // dangling reference — leave remark-rehype's default handling
      // A footnote definition is almost always a single paragraph. Unwrap it
      // so the sidenote's content flows inline instead of nesting a <p>
      // inside the <span> the rehype handler emits.
      if (children.length === 1 && children[0].type === 'paragraph') {
        children = children[0].children;
      }
      counter += 1;
      parent.children[index] = {
        type: 'sidenote',
        data: { number: counter },
        children,
      };
    });
  };
}

// A footnote whose whole content is a single link is a citation; anything
// else is an aside.
function isCitation(children) {
  const meaningful = children.filter((c) => !(c.type === 'text' && !c.value.trim()));
  return meaningful.length === 1 && meaningful[0].type === 'link';
}

function popnotes(tree, definitions) {
  // Asides and citations are numbered separately and look different in the
  // text (superscript 1 vs bracketed [1]), each with its own list at the end
  // ("Notes" and "References"), so the two sequences never collide.
  // kind -> identifier -> { number, children, refs }, in order of first use.
  const lists = { note: new Map(), cite: new Map() };
  visit(tree, 'footnoteReference', (node, index, parent) => {
    let children = definitions.get(node.identifier);
    if (!children) return;
    if (children.length === 1 && children[0].type === 'paragraph') {
      children = children[0].children;
    }
    const kind = isCitation(children) ? 'cite' : 'note';
    const list = lists[kind];
    let entry = list.get(node.identifier);
    if (!entry) {
      entry = { number: list.size + 1, children, refs: 0 };
      list.set(node.identifier, entry);
    }
    entry.refs += 1;
    parent.children[index] = {
      type: 'popnote',
      data: { kind, number: entry.number, ref: entry.refs },
      children,
    };
  });
  for (const kind of ['note', 'cite']) {
    if (lists[kind].size === 0) continue;
    tree.children.push({
      type: 'endnotes',
      data: { kind, notes: [...lists[kind].values()] },
      children: [],
    });
  }
}
