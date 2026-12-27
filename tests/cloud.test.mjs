import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { Script } from 'node:vm';
import { randomBytes } from 'node:crypto';
import gateway from '../api/inference.js';

test('do not accept anonymous model requests or arbitrary model names', async () => {
  process.env.INFERENCE_KEY = randomBytes(32).toString('hex');
  delete process.env.AWS_ROLE_ARN;
  const url = 'https://example.invalid/api/inference';
  const headers = {authorization: 'Bearer ' + process.env.INFERENCE_KEY};
  assert.equal((await gateway.fetch(new Request(url))).status, 401);
  assert.equal((await gateway.fetch(new Request(url, {headers}))).status, 503);
  process.env.AWS_ROLE_ARN = 'test-role';
  for (const input of [{model:'unapproved',prompt:'hi'}, {model:'llama3.2',prompt:''}, null]) {
    const req = new Request(url, {method:'POST', headers, body:JSON.stringify(input)});
    assert.equal((await gateway.fetch(req)).status, 400);
  }
});

test('production build contains only a public API URL and valid JavaScript', async () => {
  process.env.BACKEND_URL = 'https://example.onrender.com';
  await import('../deploy/build.mjs');
  const page = readFileSync('dist/index.html', 'utf8');
  assert.ok(page.includes('const API = "https://example.onrender.com"'));
  assert.ok(!page.includes(process.env.INFERENCE_KEY));
  assert.ok(!page.includes('localhost:8080'));
  new Script(page.split('<script>')[1].split('</script>')[0]);
});
