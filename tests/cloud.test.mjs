import { test } from 'node:test';
import assert from 'node:assert/strict';
import { copyFileSync, mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { Script } from 'node:vm';
import { randomBytes } from 'node:crypto';
import gateway from '../api/inference.js';
import { SageMakerRuntimeClient } from '@aws-sdk/client-sagemaker-runtime';

test('do not accept anonymous model requests or arbitrary model names', async () => {
  process.env.INFERENCE_KEY = randomBytes(32).toString('hex');
  delete process.env.AWS_ROLE_ARN;
  const url = 'https://example.invalid/api/inference';
  const headers = {authorization: 'Bearer ' + process.env.INFERENCE_KEY};
  assert.equal((await gateway.fetch(new Request(url))).status, 401);
  assert.equal((await gateway.fetch(new Request(url, {headers}))).status, 503);
  process.env.AWS_ROLE_ARN = 'test-role';
  for (const input of [{model:'unapproved',prompt:'hi'}, {model:'llama3.2',prompt:''}, null,
    {model:'llama3.2:1b',prompt:'hi',grounded:'other'},
    {model:'nomic-embed-text',prompt:'hi',grounded:'extract'},
    {model:'llama3.2:1b',prompt:'a'.repeat(32001),grounded:'measure'}]) {
    const req = new Request(url, {method:'POST', headers, body:JSON.stringify(input)});
    assert.equal((await gateway.fetch(req)).status, 400);
  }
});

test('gateway forwards only the approved extraction operation and model input', async t => {
  process.env.INFERENCE_KEY = randomBytes(32).toString('hex');
  process.env.AWS_ROLE_ARN = 'test-role';
  const inputs = [];
  t.mock.method(SageMakerRuntimeClient.prototype, 'send', async command => {
    inputs.push(JSON.parse(command.input.Body.toString()));
    return {Body:Buffer.from('{"prompt_eval_count":123}')};
  });
  for (const grounded of [undefined,'measure','extract']) {
    const body = {model:'llama3.2:1b',prompt:'user text',grounded};
    const response = await gateway.fetch(new Request('https://example.invalid/api/inference', {
      method:'POST', headers:{authorization:'Bearer '+process.env.INFERENCE_KEY},
      body:JSON.stringify({...body,options:{num_gpu:1},raw:true})
    }));
    assert.equal(response.status,200);
    assert.deepEqual(await response.json(),{prompt_eval_count:123});
    assert.deepEqual(inputs.pop(),JSON.parse(JSON.stringify(body)));
  }
});

test('the configured SageMaker endpoint is independent of the app name', async t => {
  process.env.INFERENCE_KEY = randomBytes(32).toString('hex');
  process.env.AWS_ROLE_ARN = 'test-role';
  const previous = process.env.SAGEMAKER_ENDPOINT;
  process.env.SAGEMAKER_ENDPOINT = 'test-inference';
  t.after(() => {
    if (previous === undefined) delete process.env.SAGEMAKER_ENDPOINT;
    else process.env.SAGEMAKER_ENDPOINT = previous;
  });
  const {default: configured} = await import('../api/inference.js?configured');
  t.mock.method(SageMakerRuntimeClient.prototype, 'send', async command => {
    assert.equal(command.input.EndpointName, 'test-inference');
    return {Body:Buffer.from('{}')};
  });
  const response = await configured.fetch(new Request('https://example.invalid/api/inference', {
    method:'POST', headers:{authorization:'Bearer '+process.env.INFERENCE_KEY},
    body:JSON.stringify({model:'llama3.2:1b',prompt:'hi',EndpointName:'ignored'})
  }));
  assert.equal(response.status, 200);
});

test('production build contains only a public API URL and valid JavaScript', t => {
  const cwd = mkdtempSync(join(tmpdir(), 'vectordb-build-'));
  t.after(() => rmSync(cwd, {recursive:true, force:true}));
  copyFileSync('index.html', join(cwd, 'index.html'));
  execFileSync(process.execPath, [resolve('deploy/build.mjs')], {
    cwd, env:{...process.env, BACKEND_URL:'https://example.onrender.com'}
  });
  const page = readFileSync(join(cwd, 'dist/index.html'), 'utf8');
  assert.ok(page.includes('const API = "https://example.onrender.com"'));
  assert.ok(!page.includes(process.env.INFERENCE_KEY));
  assert.ok(!page.includes('localhost:8080'));
  assert.doesNotMatch(page, /vamana|ivfrabitq|cWorker|cCandidates|candidateCount|searchList|VECTORDB_WORKER_/i);
  new Script(page.split('<script>')[1].split('</script>')[0]);
  const build = url => execFileSync(process.execPath, [resolve('deploy/build.mjs')], {
    cwd, env:{...process.env,BACKEND_URL:url}, stdio:'pipe'
  });
  build('https://api.example.org:8443/');
  assert.match(readFileSync(join(cwd,'dist/index.html'),'utf8'), /const API = "https:\/\/api\.example\.org:8443";/);
  for (const invalid of ['', 'http://api.example.org', 'https://x:y@api.example.org',
    'https://api.example.org/path', 'https://api.example.org/?key=test', 'https://api.example.org/#hash'])
    assert.throws(() => build(invalid), /BACKEND_URL/);
});
