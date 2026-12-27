import { mkdir, readFile, writeFile } from 'node:fs/promises';

// Only the public Render origin is embedded in the static page.
const origin = new URL(process.env.BACKEND_URL);
if (origin.protocol !== 'https:' || !origin.hostname.endsWith('.onrender.com')) {
  throw new Error('BACKEND_URL must be an HTTPS Render origin');
}
const source = await readFile('index.html', 'utf8');
const html = source.replace("const API = '';", 'const API = ' + JSON.stringify(origin.origin) + ';');
if (html === source) throw new Error('Missing API configuration in index.html');
await mkdir('dist', {recursive: true});
await writeFile('dist/index.html', html);
