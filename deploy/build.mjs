import { mkdir, readFile, writeFile } from 'node:fs/promises';

// Only the public API origin belongs in the static page. Custom domains work too.
const configured = process.env.BACKEND_URL?.trim();
const origin = URL.canParse(configured) ? new URL(configured) : null;
if (!origin || origin.protocol !== 'https:' || origin.username || origin.password ||
    origin.pathname !== '/' || origin.search || origin.hash) {
  throw new Error('Set BACKEND_URL to the public HTTPS API origin without credentials, a path, query or fragment.');
}
const source = await readFile('index.html', 'utf8');
const html = source.replace("const API = '';", () => 'const API = ' + JSON.stringify(origin.origin) + ';');
if (html === source) throw new Error('Missing API configuration in index.html');
await mkdir('dist', {recursive: true});
await writeFile('dist/index.html', html);
