"""Exercise a disposable local server with an audited scale.py workload.

Opt in with a new --output directory. Large runs require psutil and numpy.
Use --browser for Chrome and --seconds 60 to include concurrent readers.
"""
import argparse
import json
import math
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from pathlib import Path

import numpy as np
import psutil
from collection_api import version
from phase00 import vector_server

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"benchmark"))
from workload import digest


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def stats(times):
    values = sorted(times)
    return {f"p{p}Ms": round(values[math.ceil(p*len(values)/100)-1], 3) for p in (50,95,99)}


def request(port, path, body=None, method=None, expected=(200,), conn=None):
    raw = None if body is None else json.dumps(body, allow_nan=False, separators=(",",":")).encode()
    client = conn or HTTPConnection("127.0.0.1", port, timeout=240)
    try:
        start = time.perf_counter()
        client.request(method or ("POST" if body is not None else "GET"), path, raw,
                       {"Content-Type":"application/json"})
        res = client.getresponse()
        result = json.loads(res.read())
        elapsed = (time.perf_counter()-start)*1000
        check(res.status in expected, (path, res.status, str(result)[:400]))
        return result, elapsed, len(raw or b""), res.status
    finally:
        if conn is None:
            client.close()


def browser_check(port, count, last_id, too_large):
    from playwright.sync_api import sync_playwright, expect
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        try:
            page = browser.new_page()
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.route("**/status",lambda r: r.fulfill(json={"ollamaAvailable":False}))
            page.goto(f"http://127.0.0.1:{port}/")
            loc = page.locator
            page.evaluate("""() => {
              window.delays=[];
              new PerformanceObserver(l=>delays.push(...l.getEntries().map(e=>e.duration)))
                .observe({type:'longtask'});
            }""")
            start=time.perf_counter()
            loc("#openCollections").click()
            expect(loc("#cVersion")).to_contain_text(f"{count} vectors", timeout=30000)
            expect(loc("#cSearch")).to_be_enabled()
            ready=time.perf_counter()-start
            if too_large:
                expect(loc("#saveSnapshot")).to_be_disabled()
                expect(loc("#cSaved")).to_contain_text("Earlier saves are unchanged")
            else:
                expect(loc("#saveSnapshot")).to_be_enabled()
            shown=loc("#cEdit option").count()-1
            check(0<shown<count, "unbounded record list")
            loc("#cNext").click()
            expect(loc("#cPrevious")).to_be_enabled()
            pinned=loc("#cQuerySource option").nth(1).get_attribute("value")
            loc("#cQuerySource").select_option(pinned)
            loc("#cExcludeId").select_option(pinned)
            loc("#cPrevious").click()
            expect(loc("#cPrevious")).to_be_disabled()
            expect(loc("#cQuerySource")).to_have_value(pinned)
            expect(loc("#cExcludeId")).to_have_value(pinned)
            loc("#cRecord").check()
            with page.expect_response(lambda r:r.url.endswith("/search"), timeout=60000) as offpage:
                loc("#cSearch").click()
            pinned_result=offpage.value.json()
            check(pinned_result["eligibleCount"]==count-1 and
                  all(h["id"]!=int(pinned) for h in pinned_result["results"]),"off-page exclusion lost")
            expect(loc("#cReplay canvas")).to_be_visible(timeout=30000)
            loc("#cStart").fill(str(last_id))
            loc("#cGo").click()
            expect(loc("#cEdit option").last).to_have_attribute("value",str(last_id))
            loc("#cQuerySource").select_option(str(last_id))
            loc("#cExclude").check()
            loc("#cRecord").check()
            with page.expect_response(lambda r:r.url.endswith("/search"), timeout=60000) as reply:
                loc("#cSearch").click()
            result=reply.value.json()
            check(result["eligibleCount"]==count-1 and all(h["id"]!=last_id for h in result["results"]), "page-only results")
            canvas=loc("#cReplay canvas")
            expect(canvas).to_be_visible(timeout=30000)
            expect(loc("#cReplay .hint").first).to_contain_text("this page and the final matches")
            canvas.focus()
            canvas.press("ArrowLeft")
            canvas.press("+")
            canvas.press("0")
            page.set_viewport_size({"width":360,"height":740})
            expect(loc("#cPrevious")).to_be_visible()
            check(not errors,errors)
            return dict(readyMs=round(ready*1000,1),pageRows=shown,offPageSource=int(pinned),
                        longestTaskMs=page.evaluate("Math.max(0,...delays)"),
                        heapBytes=page.evaluate("performance.memory?.usedJSHeapSize"))
        finally:
            browser.close()


def load_test(port, base, body, truth, seconds):
    results={}
    for n in (1,4,8):
        barrier=threading.Barrier(n)
        def reader():
            times=[]
            with HTTPConnectionContext(port) as client:
                barrier.wait(timeout=30)
                deadline=time.perf_counter()+seconds
                while time.perf_counter()<deadline:
                    out,ms,_,_=request(port,base+"/search",body,conn=client)
                    check(version(out)==version(body) and [v["id"] for v in out["results"]]==truth,
                          "version or rank changed under load")
                    times.append(ms)
            return times
        with ThreadPoolExecutor(max_workers=n) as pool:
            start=time.perf_counter()
            times=sum([f.result() for f in [pool.submit(reader) for _ in range(n)]],[])
            results[n]=dict(requests=len(times),rps=round(len(times)/(time.perf_counter()-start),2),**stats(times))
        print(n,"readers",results[n],flush=True)
    return results


class HTTPConnectionContext(HTTPConnection):
    def __init__(self, port):
        super().__init__("127.0.0.1",port,timeout=240)
    def __enter__(self):
        return self
    def __exit__(self,*args):
        self.close()


def execute(args):
    folder=args.workload
    data=json.loads((folder/"workload.json").read_text())
    cfg=json.loads((folder/"settings.json").read_text())
    n=data["count"] if args.rows is None else args.rows
    d=data["dimension"]
    check(1000<=n<=data["count"] and data["metric"]=="euclidean","Expected at least 1000 Euclidean rows")
    for key in ("train","queries"):
        check(digest(folder/(key+".f32"))==data["splits"][key]["sha256"],"changed inputs")
    meta=json.loads((folder/"truth.json").read_text())
    check(digest(folder/"truth.jsonl")==meta["sha256"],"changed reference")
    train=np.memmap(folder/"train.f32",mode="r",dtype="<f4",shape=(n,d))
    queries=np.fromfile(folder/"queries.f32",dtype="<f4").reshape(-1,d)
    k=10
    expected=[r["ids"] for r in map(json.loads,(folder/"truth.jsonl").read_text().splitlines()) if r["k"]==k]
    if n!=data["count"]:
        check(n<=10000,"use matching reference for larger workloads")
        expected=[(np.argsort(np.sum((train-q.astype(float))**2,axis=1),kind="stable")[:k]+1).tolist() for q in queries]
    check(len(expected)==len(queries),"query count")
    size=args.batch or (250 if d<=16 else 25)
    evidence=args.output.resolve()
    evidence.mkdir(parents=True)
    snap=evidence/"snapshots"
    server=args.binary.resolve()
    info=dict(rows=n,dimension=d,batch=size,server=digest(server),workload=str(folder),status="incomplete")
    def save(**fields):
        info.update(fields)
        (evidence/"results.json").write_text(json.dumps(info,indent=2)+"\n")
    save()
    def call(path,body=None,**kw):
        return request(port,path,body,**kw)[0]
    def enough():
        check(psutil.virtual_memory().available>=1024**3,"less than 1 GiB of available RAM")
    enough()
    with vector_server(server,snapshot_dir=snap) as port:
        app=next(child for child in psutil.Process().children() if child.name().lower()==server.name.lower())
        check(call("/healthz")["ok"],"healthz")
        c=call("/collections",dict(name="Scale",source="synthetic",metric="euclidean",dimension=d))
        base="/collections/"+c["collectionId"]
        valid=dict(vector=train[0].tolist())
        for bad in (dict(vector=[1]),dict(vector=[1e39]*d),dict(vector=[1e-50]*d)):
            call(base+"/vectors",dict(version(c),records=[valid,bad,valid]),expected=(400,))
        call(base+"/vectors",dict(version(c),records=[dict(valid,id=1)]*2),expected=(400,))
        check(call("/collections")["collections"][0]["count"]==0,"partial insert")
        durations=[]
        started=time.perf_counter()
        with (evidence/"imports.jsonl").open("w") as log, HTTPConnectionContext(port) as connection:
            for start in range(0,n,size):
                if start%(size*20)==0:
                    enough()
                ids=list(range(start+1,min(n,start+size)+1))
                rows=[dict(id=i,vector=train[i-1].tolist(),category=str(i%7)) for i in ids]
                result,ms,length,_=request(port,base+"/vectors",dict(version(c),records=rows),conn=connection)
                check(result["ids"]==ids and result["count"]==ids[-1] and result["revision"]==c["revision"]+1,"batch")
                c=result
                durations.append(ms)
                print(json.dumps(dict(last=ids[-1],revision=c["revision"],ms=ms,bytes=length)),file=log)
                if not start and len(ids)<n:
                    call(base+"/save",version(c))
                    original=call("/snapshots")[0]
                if ids[-1]%100000==0:
                    print("Imported",ids[-1],flush=True)
        save(importSeconds=round(time.perf_counter()-started,2),batchLatency=stats(durations),
             firstTenMs=sum(durations[:10]),lastTenMs=sum(durations[-10:]),importRSS=app.memory_info().rss)
        v=version(c)
        check(call("/collections")["collections"][0]["count"]==n,"catalog count")
        # File headers and record metadata count towards the limit as well.
        oversize=c["snapshotTooLarge"]
        check(oversize or n*d*4<=c["snapshotMaxBytes"],"snapshot capability mismatch")
        if n==1000:
            export,ms,_,_=request(port,base+"/vectors")
            check([r["id"] for r in export["records"]]==list(range(1,n+1)),"full export")
            save(exportMs=ms)
        call(base+"/save",v,expected=(422,) if oversize else (200,))
        saved=call("/snapshots")[0]
        check(saved==original if oversize else saved["revision"]==v["revision"],"last good snapshot lost")
        save(snapshot="oversize rejected" if oversize else "saved")
        methods=[dict(algorithm="bruteforce")]
        builds={}
        for name in (["kdtree","hnsw","ivfflat","ivfpq"] if args.all else ["kdtree"]):
            enough()
            extra=dict(nlist=cfg["nlist"]) if name.startswith("ivf") else {}
            build=call(base+"/indexes",dict(v,type=name,metric="euclidean",**extra))
            check(build["state"]=="Ready",build.get("message"))
            builds[name]=build["buildUs"]
            method=dict(algorithm=name,buildId=build["buildId"])
            if extra:
                method["nprobe"]=cfg["probes"][0]
            methods.append(method)
        save(buildUs=builds)
        scans,comparisons=[],[]
        hits={m["algorithm"]:0 for m in methods}
        with HTTPConnectionContext(port) as connection:
            for q,truth in zip(queries,expected,strict=True):
                ask=dict(v,k=k,vector=q.tolist())
                body=dict(ask,algorithm="bruteforce")
                scan,ms,_,_=request(port,base+"/search",body,conn=connection)
                scans.append(ms)
                check([r["id"] for r in scan["results"]]==truth,"scan mismatch")
                compare,ms,_,_=request(port,base+"/compare",dict(ask,methods=methods),conn=connection)
                comparisons.append(ms)
                check(len(compare["methods"])==len(methods),"missing method")
                for result in compare["methods"]:
                    ids=[r["id"] for r in result["results"]]
                    check(len(ids)==len(set(ids)) and (not result["exact"] or ids==truth),"ranking")
                    hits[result["algorithm"]]+=len(set(ids)&set(truth))
        save(search=stats(scans),compare=stats(comparisons),queries=len(queries),
             recall={name:value/(len(queries)*k) for name,value in hits.items()})
        if args.browser:
            save(browser=browser_check(port,n,n,oversize))
        if args.seconds:
            save(traffic=load_test(port,base,body,expected[-1],args.seconds))
        race=threading.Barrier(2)
        def writer(i):
            race.wait(timeout=10)
            return request(port,base+"/vectors",dict(v,records=[dict(valid,category=str(i))]),expected=(200,409))
        with ThreadPoolExecutor(max_workers=2) as pool:
            writes=list(pool.map(writer,[1,2]))
        check(sorted(r[-1] for r in writes)==[200,409],"lost update")
        winner=next(r[0] for r in writes if r[-1]==200)
        ident=winner["ids"][0]
        path=base+"/vectors/"+str(ident)
        edited=call(path,dict(version(winner),record=dict(vector=train[-1].tolist(),metadata="updated",category="7")),method="PUT")
        deleted=call(path,version(edited),method="DELETE")
        call(path,version(edited),method="DELETE",expected=(409,))
        call(base+"/search",dict(version(deleted),sourceId=ident,k=k,algorithm="bruteforce"),expected=(404,))
        call(base+"/search",dict(version(deleted),vector=queries[0].tolist(),k=k,**methods[1]),expected=(409,))
        build=call(base+"/indexes",dict(version(deleted),type="kdtree",metric="euclidean"))
        again=call(base+"/search",dict(version(deleted),vector=queries[0].tolist(),k=k,algorithm="kdtree",buildId=build["buildId"]))
        check([r["id"] for r in again["results"]]==expected[0],"post-write ranking")
        save(writers=[200,409],peakRSS=getattr(app.memory_info(),"peak_wset",app.memory_info().rss))
    with vector_server(server,snapshot_dir=snap) as port:
        restored=call("/snapshots/open",dict(handle=saved["handle"],checksum=saved["checksum"],confirm=True))
        check(restored["instanceId"]!=v["instanceId"] and restored["count"]==(size if oversize else n),"restore")
        truth=expected[0]
        if oversize:
            distances=np.sum((train[:size]-queries[0].astype(float))**2,axis=1)
            truth=(np.argsort(distances,kind="stable")[:k]+1).tolist()
        result=call(base+"/search",dict(version(restored),vector=queries[0].tolist(),k=k,algorithm="bruteforce"))
        check([r["id"] for r in result["results"]]==truth,"restore ranking")
        save(status="passed",restored=restored["count"])
    print("PASS",n,d,info["search"],info["recall"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary",type=Path)
    parser.add_argument("workload",type=Path)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--rows",type=int)
    parser.add_argument("--batch",type=int)
    parser.add_argument("--all",action="store_true",help="Build all five methods in one process")
    parser.add_argument("--browser",action="store_true")
    parser.add_argument("--seconds",type=int,default=0,help="Seconds per reader count")
    args=parser.parse_args()
    if args.seconds<0 or (args.batch is not None and args.batch<1):
        parser.error("Use nonnegative seconds and a positive batch size")
    execute(args)
