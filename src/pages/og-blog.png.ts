import type { APIRoute } from 'astro';
import { renderOgImage } from '../lib/og-image';

export const GET: APIRoute = async () => {
  const png = await renderOgImage({
    eyebrow: 'Blog',
    title: 'Essays on AI research and its consequences',
    claim: 'Opinions on science, automation and what we choose to build.',
    meta: 'rpegoud.github.io/blog',
  });

  return new Response(png, {
    headers: { 'Content-Type': 'image/png', 'Cache-Control': 'public, max-age=31536000, immutable' },
  });
};
