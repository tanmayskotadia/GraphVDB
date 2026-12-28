"""R2 regression on disposable servers, with and without disk-backed rescoring."""
import os
import struct
import zlib
from pathlib import Path
import sys
import tempfile
import time
from collection_api import version
from phase00 import vector_server
from snapshot_api import request


def rows(n):
    return [dict(vector=[float(i), i%7, i%11, i%13, i%5, i%3, i%17, 1],
                 category="even" if i%2==0 else "odd", metadata=str(i)) for i in range(n)]


def run(server):
    folder=Path(tempfile.mkdtemp(dir=server.parent,prefix="r2-"))
    answers=[]
    for compact in (False,True):
        location=folder/str(compact)
        with vector_server(server,snapshot_dir=location) as port:
            catalog=request(port,"/collections")
            pq=catalog["ivfpq"]
            assert pq["experimental"] and pq["metrics"]==["euclidean"]
            assert "ivfpq" not in request(port,"/items?versioned=1")["demo"]["algorithms"]
            name="compact" if compact else "resident"
            created=request(port,"/collections",dict(name=name,dimension=8,source="numeric",metric="euclidean"))
            handle=created["collectionId"]
            base="/collections/"+handle
            def call(path,body=None,status=200,method=None):
                return request(port,base+"/"+path,body,status,method)
            records=rows(pq["representatives"]+44)
            stamp=version(call("vectors",dict(**version(created),records=records)))
            settings=dict(type="ivfpq",metric="euclidean",groups=2,nlist=4,compact=compact,seed=17)
            query=dict(algorithm="ivfpq",k=10,sourceId=16,filter={"category":"odd"},excludeId=16,nprobe=4)
            def search(**options):
                return call("search",dict(stamp,**query)|options)
            for bad in [dict(metric="cosine"),dict(groups=0),dict(groups=3),dict(compact=1),dict(nlist=0)]:
                call("indexes",dict(stamp,**settings)|bad,400)
            for kind in ("kdtree","hnsw"):
                assert call("indexes",dict(stamp,type=kind,metric="euclidean"))["state"]=="Ready"
            built=call("indexes",dict(stamp,**settings))
            assert built["state"]=="Ready" and built["compact"]==compact
            assert built["codeBytes"]==len(records)*2 and built["originalBytes"]==len(records)*32
            assert bool(built["diskBytes"])==compact
            assert built["partitionId"] in [b["buildId"] for b in call("indexes")["indexes"] if b["type"]=="ivfflat"]
            for bad in [dict(shortlist=9),dict(shortlist=0),dict(nprobe=5),dict(metric="manhattan"),
                        dict(algorithm="ivfflat",shortlist=10),dict(groups=4)]:
                call("search",dict(stamp,**query)|bad,400)
            limited=search(nprobe=1,shortlist=11)
            typical=search()
            assert typical["shortlist"]==query["k"]*pq["shortlistFactor"]
            for r in (limited,typical):
                assert r["buildId"]==built["buildId"] and not r["exact"]
                assert r["rescored"]==min(r["shortlist"],r["candidatesEvaluated"])
                assert r["reads"]==(r["rescored"] if compact else 0)
                assert bool(r["bytesRead"])==compact
                assert all(x["category"]=="odd" and x["id"]!=16 for x in r["results"])
            empty=search(filter={"category":"absent"})
            assert not empty["exact"] and empty["recall"] is None and not empty["reads"] and not empty["nprobe"]
            changed=call("indexes",dict(stamp,**settings)|dict(groups=4))
            assert changed["modelId"]!=built["modelId"] and changed["partitionId"]==built["partitionId"]
            assert search(buildId=built["buildId"])["groups"]==2
            assert search()["groups"]==4
            # Later Flat builds must not silently change the comparison baseline.
            other=call("indexes",dict(stamp,type="ivfflat",metric="euclidean",nlist=2,seed=18))
            def pair(*methods):
                return call("compare",dict(stamp,sourceId=16,k=10,methods=methods))["methods"]
            flat=dict(algorithm="ivfflat")
            compressed=dict(algorithm="ivfpq",buildId=built["buildId"])
            a,b=pair(flat,dict(compressed,nprobe=3))
            assert a["buildId"]==b["partitionId"]==built["partitionId"]
            assert a["nprobe"]==3 and a["listsScanned"]==b["listsScanned"]
            b,a=pair(compressed,dict(flat,nprobe=2))
            assert b["nprobe"]==2 and b["listsScanned"]==a["listsScanned"]
            a,b=pair(dict(flat,buildId=other["buildId"],nprobe=1),dict(compressed,nprobe=3))
            assert a["buildId"]==other["buildId"] and a["nprobe"]==1 and b["nprobe"]==3
            a,b=pair(flat,dict(compressed,buildId="missing"))
            assert a["status"]=="ok" and b["status"]=="error"
            print("PASS",name,"paired partitions, probes, explicit settings and missing build isolation")
            before=stamp
            stamp=version(call("vectors/18",dict(stamp,record=dict(records[17],category="even")),method="PUT"))
            call("search",dict(before,**query),409)
            call("search",dict(stamp,**query),409)
            stamp=version(call("vectors/20",stamp,method="DELETE"))
            assert call("indexes",dict(stamp,**settings))["state"]=="Ready"
            for kind in ("kdtree","hnsw"):
                assert call("indexes",dict(stamp,type=kind,metric="euclidean"))["state"]=="Ready"

            def compare():
                methods=[dict(algorithm=x) for x in ("bruteforce","kdtree","hnsw")]
                methods.extend([dict(algorithm="ivfflat",nprobe=4),
                                dict(algorithm="ivfpq",nprobe=4,shortlist=len(records))])
                q={k:v for k,v in query.items() if k not in ("algorithm","nprobe")}
                result=call("compare",dict(stamp,**q,methods=methods))["methods"]
                assert len(result)==5 and all(r["status"]=="ok" for r in result)
                scan,tree,graph,flat,compressed=result
                assert scan["results"]==tree["results"]==flat["results"]==compressed["results"]
                assert compressed["recall"]==1 and not compressed["exact"]
                assert compressed["eligibleCount"]==147 and compressed["rescored"]==147
                assert all(x["id"] not in (16,18,20) and x["category"]=="odd" for r in result for x in r["results"])
                replay=search(shortlist=len(records),trace=True)
                assert replay["results"]==scan["results"] and replay["trace"]["events"]
                assert replay["replayBytesRead"]==compressed["bytesRead"]
                return compressed
            current=compare()
            answers.append(current["results"])
            saved=call("save",stamp)
            original=location/(handle+".gvdb")
            good=original.read_bytes()
            stamp=version(call("vectors",dict(stamp,records=[dict(vector=[99]*8)])))
            if os.name=="nt":
                with original.open("rb"):
                    call("save",stamp,500)
                assert original.read_bytes()==good and call("vectors")["unsaved"]
            print("PASS",name,"mutations, build reuse, filter, failure preservation",current["buildId"])
        with vector_server(server,snapshot_dir=location) as port:
            entry,=request(port,"/snapshots")
            restored=request(port,"/snapshots/open",dict(handle=handle,checksum=entry["checksum"],confirm=True))
            stamp=version(restored)
            assert stamp["instanceId"]!=saved["instanceId"] and stamp["revision"]==saved["revision"]
            assert call("search",dict(stamp,algorithm="bruteforce",vector=[0]*8,k=1))["results"]
            deadline=time.monotonic()+20
            while any(b["state"]=="Building" for b in call("indexes")["indexes"]):
                assert time.monotonic()<deadline
                time.sleep(.03)
            now=compare()
            assert now["results"]==current["results"] and now["compact"]==compact
            assert now["modelId"]!=current["modelId"] and now["buildId"]!=current["buildId"]
            call("search",dict(stamp,**query,buildId=current["buildId"]),409)
            # The PQ recipe comes last. Recompute CRC so the decoder must check the recipe itself.
            assert struct.unpack_from("<III",good,-12)==(now["modelVersion"],settings["groups"],int(compact))
            try:
                for offset,value,reason in [(-12,now["modelVersion"]+1,"codebook format"),(-4,2,"compact flag")]:
                    damaged=bytearray(good)
                    struct.pack_into("<I",damaged,offset,value)
                    crc=zlib.crc32(damaged[16:])
                    struct.pack_into("<I",damaged,12,crc)
                    original.write_bytes(damaged)
                    error=request(port,"/snapshots/open",dict(stamp,handle=handle,checksum=crc,confirm=True),422)
                    assert reason in error["message"] and original.read_bytes()==damaged
                    assert search(shortlist=len(records))["results"]==now["results"]
            finally:
                original.write_bytes(good)
            print("PASS",name,"invalid codebook version and storage flag leave live index intact")
            small=request(port,"/collections",dict(name="small",dimension=8,metric="euclidean",source="fixture"))
            prefix="/collections/"+small["collectionId"]
            v=version(request(port,prefix+"/vectors",dict(**version(small),records=records[:12])))
            failed=request(port,prefix+"/indexes",dict(v,**settings))
            assert failed["state"]=="Failed" and "training" in failed["message"]
            assert request(port,prefix+"/search",dict(v,k=1,sourceId=1,algorithm="bruteforce"))["results"][0]["id"]==1
            print("PASS",name,"restart, five-method comparison, replay, failed PQ build, exact fallback",now["buildId"])
    assert answers[0]==answers[1]
    print("PASS R2 resident and disk-backed answers identical",folder)


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve())
