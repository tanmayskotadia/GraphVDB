import { timingSafeEqual } from 'node:crypto';
import { setTimeout as delay } from 'node:timers/promises';
import { SageMakerRuntimeClient, InvokeEndpointCommand } from '@aws-sdk/client-sagemaker-runtime';
import { SageMakerClient, DescribeEndpointCommand } from '@aws-sdk/client-sagemaker';
import { awsCredentialsProvider } from '@vercel/oidc-aws-credentials-provider';

// The existing hosted endpoint has an independent AWS resource name.
const EndpointName = process.env.SAGEMAKER_ENDPOINT || 'graphvdb-inference';
let client, control, readyUntil = 0;
function options() {
  return {
    region: process.env.SAGEMAKER_REGION || 'us-east-1',
    credentials: awsCredentialsProvider({ roleArn: process.env.AWS_ROLE_ARN }),
    maxAttempts: 1
  };
}

async function checkEndpoint() {
  if (Date.now() < readyUntil) return true;
  control ??= new SageMakerClient(options());
  const {EndpointStatus} = await control.send(new DescribeEndpointCommand({EndpointName}));
  if (EndpointStatus !== 'InService') return false;
  readyUntil = Date.now() + 30000;
  return true;
}

function authorized(request) {
  const key = process.env.INFERENCE_KEY;
  if (!key || key.length < 32) return false;
  const a = Buffer.from(request.headers.get('authorization') || '');
  const b = Buffer.from('Bearer ' + key);
  return a.length === b.length && timingSafeEqual(a, b);
}

async function invoke(input) {
  client ??= new SageMakerRuntimeClient(options());
  // On-demand endpoints can return ModelNotReady during a cold start.
  for (let attempt = 0; ; ++attempt) {
    try {
      const result = await client.send(new InvokeEndpointCommand({
        EndpointName, ContentType: 'application/json',
        Accept: 'application/json', Body: Buffer.from(JSON.stringify(input))
      }));
      return JSON.parse(new TextDecoder().decode(result.Body));
    } catch (e) {
      if (attempt >= 12 || !['ModelNotReadyException', 'ModelNotReady', 'ServiceUnavailable', 'ThrottlingException'].includes(e.name)) throw e;
      await delay(Math.min(8000, 1000 * 2 ** attempt));
    }
  }
}

export default {
  async fetch(request) {
    if (!authorized(request)) return new Response(null, {status: 401});
    if (!process.env.AWS_ROLE_ARN) return new Response(null, {status: 503});
    if (request.method === 'GET') {
      const ready = await checkEndpoint().catch(e => {
        console.error('SageMaker readiness failed', e.name, e.$metadata?.httpStatusCode);
        return false;
      });
      return Response.json({provider:'SageMaker', ready},
        {status: ready ? 200 : 503, headers:{'Cache-Control':'no-store'}});
    }
    if (request.method !== 'POST') return new Response(null, {status: 405});
    const input = await request.json().catch(() => null);
    if (!['nomic-embed-text','llama3.2:1b','llama3.2'].includes(input?.model) ||
        typeof input.prompt !== 'string' || !input.prompt.trim() || input.prompt.length > 32000) {
      return new Response(null, {status: 400});
    }
    if (input.grounded !== undefined && (input.model !== 'llama3.2:1b' ||
        !['measure', 'extract'].includes(input.grounded))) {
      return new Response(null, {status: 400});
    }
    try {
      const data = await invoke({model:input.model, prompt:input.prompt, grounded:input.grounded});
      return Response.json(data, {headers:{'Cache-Control':'no-store'}});
    } catch (e) {
      console.error('SageMaker invocation failed', e.name, e.$metadata?.httpStatusCode);
      return Response.json({error:'Model unavailable'}, {status:503});
    }
  }
};
