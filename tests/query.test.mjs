import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {createContext, runInContext} from 'node:vm';

// Exercise the actual inline handlers with controllable HTTP response order.
// Manually load the demo, without starting the animation loop or model checks.
const script = readFileSync('frontend/index.html', 'utf8').split('<script>')[1].split('resize(); drawFrame();')[0];
const version = {instanceId:'test-1', revision:20};
const demo={
  encoder:JSON.parse(readFileSync('config/demo.json','utf8')).encoder,dimension:16,
  defaultAlgorithm:'hnsw',defaultMetric:'cosine',algorithms:['kdtree','hnsw','bruteforce'],
  kdtree:{label:'KD-Tree'}, hnsw:{label:'HNSW'}, bruteforce:{label:'Brute Force'},
  metrics:['euclidean','cosine','manhattan'],defaultK:3,maxK:12,coordinateLimit:1e10,
  documents:{provider:'Test',embedModel:'encoder',genModel:'writer',defaultK:2,maxK:4}
};
const hnswDefaults={M:8,efConstruction:40,efSearch:25,minM:2,maxM:32,maxBreadth:500,autoBuildLimit:100};
const graph={...version,...hnswDefaults,metric:'cosine',seed:0,buildId:'abc',buildUs:23,
  nodesPerLayer:[5],edgesPerLayer:[10]};
const items = [1,2,3,4,5].map(id => ({
  id, metadata:'row '+id, category:'cs', embedding:[id, id % 2, ...Array(14).fill(0)]
}));
const json = (data,status=200) => new Response(JSON.stringify(data),{status});

async function page() {
  const elements = new Map();
  const canvas = {clearRect(){},fillRect(){},fillText(){}};
  function element(id) {
    if (!elements.has(id)) elements.set(id, {
      value:'', textContent:'', innerHTML:'', style:{}, dataset:{}, checked:false,
      parentElement:{clientWidth:300}, getContext:()=>canvas,
      options:[], get selectedOptions(){return this.options.filter(option=>option.selected)},
      addEventListener(name,fn){this[name]=fn},
      replaceChildren(...children){
        this.options=children;
        this.value=this.selectedOptions[0]?.value ?? '';
        this.selectedIndex=this.options.findIndex(option=>option.selected);
      },
      append(){},
      classList:{add(){},remove(){},toggle(){}}
    });
    return elements.get(id);
  }
  const requests = [];
  let draws = 0;
  const math = Object.create(Math);
  math.random = () => { draws++; return Math.random(); };
  const ctx = createContext({
    Math:math, URLSearchParams, Option:class {
      constructor(text,value){this.text=text;this.value=String(value)}
    }, console, alert:assert.fail,
    window:{addEventListener(){}},
    document:{getElementById:element,querySelectorAll:()=>[],createElement:()=>({
      style:{},dataset:{},append(){},setAttribute(){},
      get innerHTML(){return String(this.textContent).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;')}
    })},
    fetch:async url => {
      const {pathname,searchParams:params} = new URL(url,'http://localhost');
      if (pathname==='/items') return json(url.includes('?') ? {...version,items,hnswDefaults,demo} : items);
      if (pathname==='/hnsw-info') return json(graph);
      requests.push(params);
      const k = Number(params.get('k'));
      const metric = params.get('metric');
      const vector = params.has('v') ? params.get('v').split(',').map(Number) : items[0].embedding;
      const results = items.filter(x=>x.id!==Number(params.get('excludeId')))
        .slice(0,k).map(x=>({...x,distance:x.id/10}));
      const hnsw={...graph,metric,M:Number(params.get('M')),efConstruction:Number(params.get('efConstruction')),
        efSearch:Number(params.get('efSearch')),effectiveEfSearch:Math.max(k,Number(params.get('efSearch')))};
      const row = algo=>({algo, results, latencyUs:1, exact:algo!=='hnsw',
        ...(algo==='hnsw'?{hnsw}:{}),
        fullTraversal:algo==='kdtree' && metric==='cosine'});
      const common = {...version, k, metric, vector};
      for (const field of ['sourceId','excludeId']) {
        if (params.has(field)) common[field]=Number(params.get(field));
      }
      return json(pathname==='/search' ? {...common,...row(params.get('algo'))} :
        {...common, bruteforceUs:1,kdtreeUs:1,hnswUs:1,methods:['bruteforce','kdtree','hnsw'].map(row)});
    }
  });
  const run = code => runInContext(code, ctx);
  element('qInput').value='binary tree';
  element('queryMode').value='keyword';
  element('metric').value='cosine';
  element('kSlider').value='3';
  run(script);
  await run('loadItems()');
  draws=0;
  return {element,run,ctx,requests,draws:()=>draws};
}

test('Comparison uses the supplied labels and distinguishes an empty filter from a budget miss', async()=>{
  const {run,element}=await page();
  run("demo.hnsw.label='Custom graph'");
  const show = count => run(`renderComparison({metric:'euclidean',k:2,revision:1,methods:[
    {algo:'hnsw',exact:false,latencyUs:1,results:[],eligibleCount:${count},budgetShortfall:${count}}
  ]})`);
  show(2);
  assert.match(element('benchBars').innerHTML,/Custom graph.*No matches returned/s);
  assert.doesNotMatch(element('benchBars').innerHTML,/No eligible vectors/);
  show(0);
  assert.match(element('benchBars').innerHTML,/No eligible vectors/);
});

test('A one-dimensional demo has a finite horizontal plot and case-insensitive keywords', async()=>{
  const {ctx,run}=await page();
  const encoder={groups:[{id:'a',label:'A',keywords:['Snow']}],weights:[0.5],floor:0,baseline:0};
  ctx.fetch=()=>json({...version, demo:{...demo,dimension:1,encoder}, hnswDefaults,
    items:[1,2].map(id=>({id,category:'a',metadata:'row',embedding:[id]}))});
  await run('loadItems()');
  assert.equal(run('pcaPoints.length'),2);
  assert.ok(run('pcaPoints.every(p=>Number.isFinite(p.x) && p.y===0)'));
  assert.equal(run('projectQuery([3])[1]'),0);
  assert.equal(run("textToEmbedding('SNOW')[0]"),0.5);
});

test('PCA reuses the fitted directions, including empty and rank-deficient datasets', async()=>{
  const {run}=await page();
  const fit=run('pca2D');
  assert.deepEqual([...fit(Array(3).fill([0.1,0.2])).project([1,2])],[0,0]);
  for (const rows of [[], [[4,9]], [[2,3],[2,3]], [[-2,-5],[0,1],[2,7]],
                      [[1e-30,2e-30],[3e-30,6e-30]], [[-1e30,2e30],[1e30,-2e30]]]) {
    const model=fit(rows);
    for (const point of [...rows,[2,-9]]) {
      const xy=model.project(point);
      assert.ok(xy.every(Number.isFinite));
      assert.equal(xy[1],0);
      assert.deepEqual(xy,fit(rows).project(point));
    }
  }
  const full=fit([[1,1],[1,5],[3,1],[3,5]]);
  assert.deepEqual([...full.mean],[2,3]);
  assert.ok(Math.abs(Math.abs(full.project([2,7])[0])-4)<1e-9);
  assert.ok(Math.abs(Math.abs(full.project([4,3])[1])-2)<1e-9);
});

test('3D PCA sorts the true axes, preserves full-rank distances and reports retained variance',async()=>{
  const {run}=await page();
  const fit=run('fitPCA');
  const rows=[[2,2,0],[-2,-2,0],[1,-1,0],[-1,1,0],[0,0,1],[0,0,-1]];
  const model=fit(rows,3);
  assert.equal(model.axes.length,3);
  for (const [i,energy] of [16,4,2].entries()) assert.ok(Math.abs(model.variance[i]-energy/22)<1e-12);
  const distance=(a,b)=>Math.hypot(...a.map((x,i)=>x-b[i]));
  for (const a of rows) for (const b of rows) {
    assert.ok(Math.abs(distance(a,b)-distance(model.project(a),model.project(b)))<1e-12);
    assert.deepEqual(model.project(a),fit(rows,3).project(a));
  }
  const plane=fit([[0,0,0],[0,1,2],[1,0,2],[1,1,4]],3);
  assert.equal(plane.project([3,3,-1])[2],0);
  const near=fit([[1,0],[-1,0],[0,1.000001],[0,-1.000001]],3);
  assert.ok(Math.abs(near.project([0,1])[0])>.999999);
  assert.deepEqual([...fit([],3).project([1,2])],[0,0,0]);
});

test('Rotating the 3D plot keeps its pivot and scale fixed',async()=>{
  const {run}=await page();
  const scene3D=run('scene3D');
  const points=[{x:-2,y:0,z:1},{x:4,y:5,z:4}];
  let scale;
  for (const yaw of [0,-.67,1.5,Math.PI]) for (const pitch of [0,.39,-.8,1.5]) {
    const scene=scene3D(points,800,600,{yaw,pitch,zoom:1,panX:.1,panY:-.1});
    assert.deepEqual([...scene.pixel({x:1,y:2.5,z:2.5})],[480,240,1]);
    // A unit offset parallel to the screen has no perspective foreshortening.
    const offset=scene.screen([Math.cos(yaw),-Math.sin(yaw),0])[0]-480;
    scale??=offset;
    assert.ok(Math.abs(offset-scale)<1e-9);
  }
});

test('3D drag batches input, eases to rest and stops immediately on reset',async()=>{
  const {ctx,element,run}=await page();
  const canvas=element('scatter'),camera=run('camera'),start=camera.yaw;
  const frames=[];
  ctx.requestAnimationFrame=fn=>frames.push(fn);
  canvas.setPointerCapture=()=>{};
  const pointer=clientX=>({button:0,pointerId:1,clientX,clientY:0});
  canvas.pointerdown(pointer(0));
  canvas.pointermove(pointer(20));
  canvas.pointermove(pointer(60));
  canvas.pointerup(pointer(60));
  assert.equal(camera.yaw,start);
  const samples=[];
  for (let time=0;frames.length && time<500;time+=16) {
    assert.equal(frames.length,1);
    frames.shift()(time);
    samples.push(camera.yaw);
  }
  assert.ok(samples.length>1 && samples[0]<start);
  assert.ok(samples.every((yaw,i)=>!i || yaw<samples[i-1]));
  assert.ok(Math.abs(camera.yaw-(start-60*.006))<1e-9);
  assert.equal(frames.length,0);
  canvas.pointerdown(pointer(0));
  canvas.pointermove(pointer(-30));
  frames.shift()(500);
  run('resetCamera()');
  frames.shift()(516);
  assert.equal(camera.yaw,start);
  assert.equal(frames.length,0);
});

test('Demo roles, keyword fallback and extra category colors follow the current configuration', async()=>{
  const {run,element}=await page();
  assert.ok(run("textToEmbedding('a').every(x=>x===demo.encoder.baseline)"));
  assert.deepEqual(run("textToEmbedding('zzz','math')"),run("textToEmbedding('calculus')"));
  assert.equal(run("new Set(Array.from({length:12},(_,i)=>categoryColor(i))).size"),12);
  element('qInput').value='zzz';
  element('qInput').input();
  assert.equal(element('keywordHint').hidden,false);
  element('qInput').value='sushi';
  element('qInput').input();
  assert.equal(element('keywordHint').hidden,true);
});

test('Both numeric inputs reject float32 overflow and silent underflow, including exponent extremes',async()=>{
  const {run}=await page();
  const parse=run('parseCoordinates');
  for (const value of ['1e-49','1e-490','-1e-300','4e38','-Infinity','3,,4']) {
    assert.throws(()=>parse(value,1));
  }
  assert.deepEqual([...parse('0e-999,1e-42, 2',3)],[0,1e-42,2]);
  assert.throws(()=>parse('10000000001',1,1e10));
});

test('Document settings follow the active provider and deployment',async()=>{
  const {run,element}=await page();
  run("configureDemo({...demo,documents:{...demo.documents,provider:'TestCloud',idleMinutes:9,chunksPerInsert:7}})");
  assert.match(element('retention').textContent,/TestCloud.*9 minutes.*7 chunks/);
  assert.equal(element('ragK').value,'2');
  assert.equal(element('ragK').options.length,4);
  assert.match(element('ragHint').textContent,/writer/);
  run("configureDemo({...demo,documents:{...demo.documents,idleMinutes:0}})");
  assert.doesNotMatch(element('retention').textContent,/TestCloud/);
});

test('Context modes, templates, fallback and preview come from the active server',async()=>{
  const {run,element}=await page();
  assert.equal(element('contextOptions').hidden,true);
  run(`configureDemo({...demo,documents:{...demo.documents,genModel:'local-writer',
    contextModes:[{label:'Raw',value:'basic'},{label:'Outline',value:'outline',fallback:'title'}],
    contextTemplates:[{label:'Topic',value:'topic-7'}]}})`);
  assert.deepEqual(element('contextMode').options.map(o=>o.text),['Raw','Outline']);
  assert.equal(element('generationOptions').hidden,true);
  element('contextMode').value='outline';
  element('contextMode').onchange();
  assert.equal(element('generationOptions').hidden,false);
  assert.match(element('contextCost').textContent,/local-writer/);
  const options=()=>JSON.parse(run('JSON.stringify(indexOptions())'));
  assert.deepEqual(options(),{contextMode:'outline',templateVersion:'topic-7'});
  element('contextFallback').checked=true;
  assert.equal(options().contextFallback,'title');
  const preview=run("indexPreview({contextMode:'outline',prefix:'<b>topic</b>',generationCalls:1})");
  assert.match(preview,/Outline · 1 generation call</);
  assert.match(preview,/&lt;b&gt;topic/);
  run("configureDemo({...demo,documents:{...demo.documents,contextModes:[{label:'Raw',value:'basic'}]}})");
  assert.deepEqual(options(),{contextMode:'basic'});
  assert.equal(element('generationOptions').hidden,true);
});

test('Document controls and comparison labels use server capabilities and returned ranks',async()=>{
  const {run,element}=await page();
  run(`configureDemo({...demo,hnsw:{label:'Test graph'},documents:{...demo.documents,
    retrievalModes:[{value:'hybrid',label:'Combined',usesDense:true,
      lexicalMethods:[{value:'tfidf',label:'Word similarity'},{value:'bm25',label:'Terms'}]},
      {value:'bm25',label:'Terms'},
      {value:'tfidf',label:'Word similarity'}],
    denseAlgorithms:['hnsw']}})`);
  assert.deepEqual(element('ragRetrieval').options.map(o=>o.text),['Combined','Terms','Word similarity']);
  assert.equal(element('ragDense').options.at(-1).text,'Test graph');
  element('ragRetrieval').value='hybrid';
  run('showDocumentControls()');
  assert.equal(element('ragDense').hidden,false);
  const lexical=element('ragLexical');
  assert.equal(lexical.disabled,false);
  assert.equal(lexical.value,'tfidf');
  assert.deepEqual(lexical.options.map(o=>o.text),['Word similarity','Terms']);
  lexical.value='bm25';
  run('showDocumentControls()');
  assert.equal(lexical.value,'bm25');
  assert.match(run(`documentReport({retrieval:'hybrid',denseAlgorithm:'hnsw',
    comparison:{bm25:[41,8]}}).textContent`),/Combined · Test graph\nTerms · #41, #8/);
  element('ragRetrieval').value='bm25';
  run('showDocumentControls()');
  assert.equal(element('ragDense').hidden,true);
  assert.equal(lexical.disabled,true);
  assert.equal(lexical.hidden,true);
  const label=run(`passageLabel({id:41,title:'New',distance:null,denseRank:null,
    bm25Rank:6,bm25Score:1.56789,matchedTerms:['v7'],rrfScore:null})`);
  assert.match(label,/#41 New\nTerms rank 6 · Score 1.5679 · v7/);
  assert.doesNotMatch(label,/Distance|RRF|NaN|null/);
  assert.equal(run(`passageLabel({id:8,title:'Note',distance:null,bm25Score:null,
    tfidfRank:2,tfidfScore:0.75,matchedTerms:['id','8']})`),
    '#8 Note\nWord similarity rank 2 · Score 0.7500 · id, 8');
});

test('Document overlays use real chunk IDs and never mutate the demo', async()=>{
  const {ctx,run,element}=await page();
  const normal=ctx.fetch;
  let docs=[{id:1,title:'same',preview:'tree'},{id:2,title:'same',preview:'search'}];
  ctx.fetch=url=>{
    if(url==='/insert' || url.startsWith('/delete/')) assert.fail('unexpected demo write');
    if(url==='/doc/list?details=1') return json({...version,documents:docs.map(d=>({...d,documentId:d.id,category:''}))});
    if(url==='/doc/delete/1?'+new URLSearchParams(version)) {docs=docs.slice(1); return json({ok:true});}
    if(url==='/status') return json({ollamaAvailable:false});
    return normal(url);
  };
  await run('runSearch()');
  const state=()=>run('JSON.stringify([demoVersion,allItems,searchResults,queryPt])');
  const before=state();
  await run("allItems[0].category='doc'; loadDocList()");
  assert.equal(run("pcaPoints.filter(p=>p.chunkId).length"),2);
  await run('deleteDoc(1)');
  assert.equal(run('pcaPoints.some(p=>p.chunkId===1)'),false);
  assert.equal(run('pcaPoints.some(p=>p.chunkId===2)'),true);
  assert.equal(run('pcaPoints.some(p=>p.item.id===1)'),true);
  run("allItems[0].category='cs'");
  assert.equal(state(),before);
  assert.equal(element('docCountLabel').textContent,1);
});

test('Workspace changes clear document choices and failed lists cannot send stale filters',async()=>{
  const {ctx,run,element}=await page();
  const original=ctx.fetch;
  const doc={id:5,documentId:5,category:'private',title:'First',preview:'First'};
  let failed=false;
  const posts=[];
  ctx.fetch=async (url,options)=>{
    if (url==='/status') return json({ollamaAvailable:false});
    if (url==='/doc/list?details=1')
      return failed ? json({error:'Offline'},503) : json({...version,documents:[doc]});
    if (url.startsWith('/items')) {
      const data=await (await original(url)).json();
      return json({...data,instanceId:'new-workspace'});
    }
    posts.push([url,options]);
    return json({error:'Unexpected request'},400);
  };
  await run('loadDocList()');
  element('ragDocument').value='5';
  element('ragCategory').value='private';
  await run('loadItems()');
  assert.equal(element('ragDocument').value,'');
  assert.equal(element('ragCategory').value,'');
  await run('loadDocList()');
  element('ragDocument').value='5';
  failed=true;
  await run('loadDocList()');
  element('ragQuestion').value='Find the old document';
  await run('askAI()');
  assert.equal(posts.length,0);
  assert.equal(element('ragDocument').value,'');
  assert.match(element('chatHistory').textContent,/Offline/);
});

test('A late document answer cannot restore a deleted hit or cross a workspace reset', async()=>{
  const {ctx,run,element}=await page();
  const doc={id:1,documentId:1,category:'ops',title:'Same',preview:'First'};
  let view={...version,documents:[doc]};
  let release;
  ctx.fetch=url=>{
    if (url==='/doc/list?details=1') return json(view);
    if (url==='/doc/ask') return new Promise(resolve=>{release=resolve;});
    assert.fail(url);
  };
  await run('loadDocList()');
  for (const replacement of [
    {...version,revision:21,documents:[]},
    {...version,instanceId:'test-2',documents:[{...doc,preview:'Other'}]}
  ]) {
    const old=view;
    element('ragQuestion').value='Which passage?';
    const pending=run('askAI()');
    view=replacement;
    release(json({...old,answer:'Late answer',contexts:[doc]}));
    await pending;
    assert.equal(run("hitIds.has('chunk-1')"),false);
    assert.doesNotMatch(element('chatHistory').textContent,/Late answer/);
    assert.equal(run('pcaPoints.filter(p=>p.chunkId).length'),view.documents.length);
    view=old;
    await run('loadDocList()');
  }
});

test('Graph controls follow server defaults, validate edits and require explicit consent to build',async()=>{
  const {run,ctx,element,requests}=await page();
  for(const key of ['M','efConstruction','efSearch'])
    assert.equal(element(key).value,String(hnswDefaults[key]));
  element('M').value='33';
  element('M').input();
  await run('runSearch()');
  assert.equal(requests.length,0);
  assert.match(element('queryMessage').textContent,/2 to 32/);
  await run("selAlgo='bruteforce'; runSearch()");
  assert.equal(requests[0].has('M'),false);
  element('M').value='4';
  element('M').input();
  const normal=ctx.fetch;
  ctx.fetch=url=>{
    assert.equal(new URL(url,'http://localhost').searchParams.has('build'),false);
    return json({error:'Build required',buildRequired:true},422);
  };
  await run('runBenchmark()');
  assert.equal(element('buildGraph').hidden,false);
  ctx.fetch=normal;
  await element('buildGraph').onclick();
  assert.equal(requests[1].get('build'),'1');
  assert.equal(requests[1].get('M'),'4');
  assert.equal(element('buildGraph').hidden,true);
  assert.match(element('graphStatus').textContent,/Build abc/);
  assert.match(element('benchBars').innerHTML,/efSearch 25/);
});

test('Traversal label follows the server flag in search and comparison',async()=>{
  const {run,element}=await page();
  await run("selAlgo='kdtree'; runSearch()");
  assert.match(element('latSub').textContent,/KD-Tree · Exact · Full traversal/);
  await run('runBenchmark()');
  assert.equal(element('benchBars').innerHTML.match(/Full traversal/g).length,1);
  assert.doesNotMatch(run("methodLabel({algo:'kdtree',exact:true,fullTraversal:false})"),/Full traversal/);
  element('metric').value='manhattan';
  element('metric').change();
  await run('runBenchmark()');
  assert.doesNotMatch(element('benchBars').innerHTML,/Full traversal/);
  assert.match(element('latSub').textContent,/KD-Tree · Exact · manhattan/);
});

test('Q1 repeated searches and Compare share the request and stable projection', async () => {
  const {run,element,requests,draws}=await page();
  await run('runSearch()');
  const point=run('JSON.stringify(queryPt)');
  assert.notEqual(point,'null');
  element('qInput').value='  BINARY   Tree  ';
  await run('runSearch()');
  await run('runBenchmark()');
  assert.equal(requests.length,3);
  for (const params of requests) {
    assert.equal(params.get('k'),'3');
    assert.equal(params.get('revision'),String(version.revision));
    assert.equal(params.get('instanceId'),version.instanceId);
    assert.equal(params.get('metric'),'cosine');
    assert.equal(params.get('v'),requests[0].get('v'));
    assert.equal(params.get('v').split(',').length,16);
  }
  assert.equal(element('benchSec').style.display,'block');
  element('kSlider').value='1';
  element('kSlider').input();
  assert.equal(run('JSON.stringify(queryPt)'),point);
  assert.equal(run('searchResults.length'),0);
  assert.equal(element('benchSec').style.display,'none');
  await element('kSlider').change();
  assert.equal(run('searchResults.length'),1);
  assert.equal(requests[3].get('k'),'1');
  assert.equal(requests[3].get('v'),requests[0].get('v'));
  assert.equal(run('JSON.stringify(queryPt)'),point);
  assert.equal(draws(),0);
  console.log('Q1',requests[0].toString(),'point',point);
});

test('A workspace replacement after a failed refresh cannot silently reuse a stored ID',async()=>{
  const {run,element,ctx,requests}=await page();
  element('queryMode').value='stored';
  element('queryMode').change();
  element('sourceId').value='1';
  element('excludeId').value='2';
  ctx.fetch=()=>Promise.reject(new Error('Offline'));
  await run('loadItems()');
  assert.equal(element('sourceId').value,'1');
  assert.equal(run('pcaPoints.length'),0);
  assert.equal(run('allItems.length'),0);
  ctx.fetch=()=>json({...version,instanceId:'another-workspace',items,hnswDefaults,demo});
  await run('loadItems()');
  assert.equal(element('sourceId').value,'');
  assert.equal(element('excludeId').value,'');
  await run('runSearch()');
  assert.match(element('queryMessage').textContent,/Choose a stored vector/);
  assert.equal(requests.length,0);
});

test('Q2 stored requests send only IDs, report eligibility, and use resolved coordinates', async () => {
  const {run,element,requests}=await page();
  element('queryMode').value='stored';
  element('queryMode').change();
  element('sourceId').value='1';
  element('sourceId').change();
  assert.match(element('eligibility').textContent,/eligible/);
  await run('runSearch()');
  assert.equal(run('searchResults[0].id'),1);
  element('excludeId').value='1';
  element('excludeId').change();
  assert.match(element('eligibility').textContent,/excluded/);
  await run('runBenchmark()');
  assert.equal(run('searchResults[0].id'),2);
  assert.equal(element('queryVector').textContent,items[0].embedding.join(', '));
  assert.equal(requests.length,2);
  for(const params of requests) {
    assert.equal(params.has('v'),false);
    assert.equal(params.get('sourceId'),'1');
  }
  assert.equal(requests[1].get('excludeId'),'1');
  assert.doesNotMatch(element('benchBars').innerHTML,/ID 1 /);
  run('allItems=allItems.filter(item=>item.id!==1); showEligibility()');
  assert.equal(element('eligibility').textContent,'ID 1 is unavailable.');
});

test('Changing category discards late replies and preserves a literal empty category', async () => {
  const {ctx,run,element,requests}=await page();
  const normal=ctx.fetch;
  let release;
  ctx.fetch=url=>new Promise(resolve=>{release=()=>resolve(normal(url));});
  const earlier=run('runSearch()');
  const select=element('categoryFilter');
  select.selectedIndex=1;
  select.value='';
  select.change();
  ctx.fetch=async url=>{
    const reply=await normal(url);
    const row=await reply.json();
    return json({...row,filter:{category:''},eligibleCount:0,results:[],recall:null});
  };
  await run('runSearch()');
  assert.equal(requests[0].get('category'),'');
  release();
  await earlier;
  assert.equal(run('searchResults.length'),0);
  assert.match(element('coverage').textContent,/0 eligible/);
  select.value="Tech & Arts";
  select.change();
  assert.equal(run("buildRequest().params.get('category')"),select.value);
  assert.equal(element('coverage').textContent,'');
});

test('Q3 hold the first reply until a newer search finishes, then write while comparing', async () => {
  const {ctx,run,element}=await page();
  const normal=ctx.fetch;
  let release;
  ctx.fetch=url=>new Promise(resolve=>{release=()=>resolve(normal(url));});
  const earlier=run('runSearch()');
  ctx.fetch=normal;
  element('qInput').value='sushi';
  element('qInput').input();
  await run('runSearch()');
  const latest=element('queryVector').textContent;
  // Food occupies coordinates 8–11, after CS and math.
  assert.deepEqual(latest.split(', ').map(Number),
    [...Array(8).fill(.08), .88,.88,.8096,.7656, ...Array(4).fill(.08)]);
  release();
  await earlier;
  assert.equal(element('queryVector').textContent,latest);

  await run('runBenchmark()');
  assert.equal(element('benchSec').style.display,'block');
  ctx.fetch=url=>new Promise(resolve=>{release=()=>resolve(normal(url));});
  const comparison=run('runBenchmark()');
  ctx.fetch=url=>url==='/insert'?json({id:21}):normal(url);
  element('addMeta').value='fixture';
  await run('addVector()');
  release();
  await comparison;
  assert.equal(element('benchSec').style.display,'none');
  assert.equal(element('benchBars').innerHTML,'');
  assert.equal(run('searchResults.length'),0);
  assert.match(element('queryMessage').textContent,/changed/);
  assert.equal(element('qInput').value,'sushi');
});

test('Numeric sources validate all tokens and preserve coordinates across methods', async ()=>{
  const {run,element,requests}=await page();
  element('qInput').value='   ';
  await run('runBenchmark()');
  assert.match(element('queryMessage').textContent,/keyword/);
  element('queryMode').value='numeric';
  element('queryMode').change();
  const coords=element('coordinates');
  for (const bad of ['','1,2','1,,2'+',0'.repeat(13),'bad'+',0'.repeat(15),
                     'Infinity'+',0'.repeat(15),'1e11'+',0'.repeat(15)]) {
    coords.value=bad;
    await run('runSearch()');
    assert.match(element('queryMessage').textContent,/16/);
    assert.equal(coords.value,bad);
  }
  assert.equal(requests.length,0);
  coords.value='-1.5, 2e-2  '+Array(14).fill('0').join(' ');
  element('metric').value='manhattan';
  await run('runSearch()');
  await run('runBenchmark()');
  assert.equal(requests.length,2);
  for(const p of requests) {
    assert.equal(p.get('v'),'-1.5,0.02'+',0'.repeat(14));
    assert.equal(p.get('metric'),'manhattan');
    assert.equal(p.has('sourceId'),false);
  }
});

test('Stale workspace, HTTP, JSON, and network errors never replace inputs or show old results',async()=>{
  const {run,ctx,element}=await page();
  const normal=ctx.fetch;
  await run('runBenchmark()');
  for (const [reply,pattern] of [
    [()=>json({error:'Source ID not found'},404),/Source ID/],
    [()=>json({error:'Stale version'},409),/Stale version/],
    [()=>json({error:'Validation error'}),/Validation error/],
    [()=>json({}),/version mismatch/],
    [()=>new Response('bad JSON',{status:502}),/JSON.*502/],
    [()=>Promise.reject(new Error('Offline')),/Offline/]
  ]) {
    ctx.fetch=url=>url.startsWith('/search')?reply():normal(url);
    await run('runSearch()');
    assert.match(element('queryMessage').textContent,pattern);
    assert.equal(element('qInput').value,'binary tree');
    assert.equal(element('benchSec').style.display,'none');
  }
  ctx.fetch=normal;
  await run('runSearch()');
  assert.equal(element('queryMessage').textContent,'');
  assert.equal(run('searchResults.length'),3);
});
