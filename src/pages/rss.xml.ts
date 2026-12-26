import rss from '@astrojs/rss';
import { getCollection } from 'astro:content';
import type { APIContext } from 'astro';

export async function GET(context: APIContext) {
  const articles = (await getCollection('articles', ({ data }) => !data.draft)).map((entry) => ({
    entry,
    link: `/articles/${entry.id}/`,
  }));
  const posts = (await getCollection('blogs', ({ data }) => !data.draft)).map((entry) => ({
    entry,
    link: `/blog/${entry.id}/`,
  }));
  const items = [...articles, ...posts].sort(
    (a, b) => b.entry.data.date.valueOf() - a.entry.data.date.valueOf(),
  );

  return rss({
    title: 'Ryan Pégoud',
    description: 'Writing on inference efficiency, compression, and GPU kernels.',
    site: context.site!,
    items: items.map(({ entry, link }) => ({
      title: entry.data.title,
      description: entry.data.claim,
      pubDate: entry.data.date,
      link,
    })),
  });
}
