/**
 * remark-rehype `handlers` for the custom mdast node types produced by
 * remark-sidenotes.mjs and remark-figures.mjs. See those files for what
 * produces these nodes and why.
 */
export const hastHandlers = {
  figure(state, node) {
    return {
      type: 'element',
      tagName: 'figure',
      properties: { className: ['figure', `figure-${node.data.width}`] },
      children: state.all(node),
    };
  },
  figureCaption(state, node) {
    return {
      type: 'element',
      tagName: 'figcaption',
      properties: {},
      children: state.all(node),
    };
  },
  sidenote(state, node) {
    const number = String(node.data.number);
    return {
      type: 'element',
      tagName: 'span',
      properties: { className: ['sidenote-wrapper'] },
      children: [
        {
          type: 'element',
          tagName: 'sup',
          properties: { className: ['sidenote-marker'] },
          children: [{ type: 'text', value: number }],
        },
        {
          type: 'element',
          tagName: 'span',
          properties: { className: ['sidenote-content'] },
          children: [
            {
              type: 'element',
              tagName: 'span',
              properties: { className: ['sidenote-number'] },
              children: [{ type: 'text', value: number }],
            },
            { type: 'text', value: ' ' },
            ...state.all(node),
          ],
        },
      ],
    };
  },
  // Popover-mode notes (blog posts). The button opens the note in place via
  // the Popover API (no JS needed for click, tap, keyboard or Esc), anchored
  // to its button with CSS anchor positioning where supported. The note is
  // also listed in full at the end of the post, which the button's id is the
  // back-link target for. Asides (kind 'note') show as superscript numbers
  // and are listed under "Notes"; citations (kind 'cite') show as bracketed
  // numbers and are listed under "References".
  popnote(state, node) {
    const { kind, number, ref } = node.data;
    const k = KINDS[kind];
    const suffix = ref > 1 ? `-${ref}` : '';
    const panelId = `${k.prefix}pop-${number}${suffix}`;
    const anchor = `--${panelId}`;
    const label = k.marker(number);
    return {
      type: 'element',
      tagName: 'span',
      properties: { className: ['popnote', `popnote-${kind}`] },
      children: [
        {
          type: 'element',
          tagName: 'button',
          properties: {
            type: 'button',
            className: ['popnote-ref'],
            id: `${k.prefix}ref-${number}${suffix}`,
            popovertarget: panelId,
            popovertargetaction: 'show',
            dataTarget: `${k.prefix}${number}`,
            ariaLabel: `${k.label} ${number}`,
            style: `anchor-name: ${anchor}`,
          },
          children: [{ type: 'text', value: label }],
        },
        {
          type: 'element',
          tagName: 'span',
          properties: {
            className: ['popnote-panel'],
            id: panelId,
            popover: 'auto',
            role: 'note',
            style: `position-anchor: ${anchor}`,
          },
          children: [
            {
              type: 'element',
              tagName: 'span',
              properties: { className: ['popnote-number'] },
              children: [{ type: 'text', value: label }],
            },
            { type: 'text', value: ' ' },
            ...state.all(node),
          ],
        },
      ],
    };
  },
  endnotes(state, node) {
    const { kind, notes } = node.data;
    const k = KINDS[kind];
    const items = notes.map(({ number, children, refs }) => {
      const backLinks = Array.from({ length: refs }, (_, i) => {
        const suffix = i > 0 ? `-${i + 1}` : '';
        return {
          type: 'element',
          tagName: 'a',
          properties: {
            href: `#${k.prefix}ref-${number}${suffix}`,
            className: ['endnote-back'],
            ariaLabel: refs > 1 ? `Back to citation ${i + 1} in text` : 'Back to text',
          },
          children: [{ type: 'text', value: refs > 1 ? `↩${i + 1}` : '↩' }],
        };
      });
      return {
        type: 'element',
        tagName: 'li',
        properties: { id: `${k.prefix}${number}` },
        children: [
          ...state.all({ type: 'paragraph', children }),
          { type: 'text', value: ' ' },
          ...backLinks,
        ],
      };
    });
    const headingId = `${k.prefix}heading`;
    return {
      type: 'element',
      tagName: 'section',
      properties: { className: ['endnotes', `endnotes-${kind}`], ariaLabelledBy: headingId },
      children: [
        {
          type: 'element',
          tagName: 'h2',
          properties: { id: headingId },
          children: [{ type: 'text', value: k.heading }],
        },
        { type: 'element', tagName: 'ol', properties: {}, children: items },
      ],
    };
  },
};

// How each popover-note kind is labelled and addressed. `prefix` namespaces
// the ids: note-3 / note-ref-3 / note-pop-3 vs cite-3 / cite-ref-3 / cite-pop-3.
const KINDS = {
  note: { prefix: 'note-', heading: 'Notes', label: 'Note', marker: (n) => String(n) },
  cite: { prefix: 'cite-', heading: 'References', label: 'Reference', marker: (n) => `[${n}]` },
};
