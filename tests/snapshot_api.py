"""Phase 09. Real restarts, independent little-endian fixtures and failed opens."""
import json
import os
import struct
import subprocess
import sys
import tempfile
import time
import zlib
from http.client import HTTPConnection
from pathlib import Path

from phase00 import ROOT, vector_server
from collection_api import version


def request(port, path, body=None, status=200, method=None):
    connection=HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        connection.request(method or ("GET" if body is None else "POST"), path,
                           None if body is None else json.dumps(body), {"Content-Type":"application/json"})
        response=connection.getresponse()
        raw=response.read()
        assert response.status==status,(path,status,response.status,raw[:500])
        data=json.loads(raw)
        if status>=400:
            assert data["message"] and data["code"]
        return data
    finally:
        connection.close()


def fixture(handle, *, highest=3, count=2, dims=1, second=2, position=2, x=1.00004,
            size=None, trailing=b"", fmt=1, bad_length=False, recipes=(),
            revision=2, inserted=3, metric="euclidean", lists=2):
    # v1 prefix = magic, version, payload bytes, IEEE CRC32. Strings are u32 + UTF-8.
    def text(s):
        b=s.encode()
        return struct.pack("<I",len(b))+b
    payload=struct.pack("<Q",revision)+text(handle)+text("independent")+text("fixture")+text(metric)
    payload+=struct.pack("<IIQI",dims,highest,inserted,count)
    for key,pos,value in [(1,1,x),(second,position,1.00001)]:
        payload+=struct.pack("<IQ",key,pos)
        payload+=text("meta") if not bad_length else struct.pack("<I",0xffffffff)
        payload+=text("cs")+struct.pack("<f",value)
    payload+=struct.pack("<I",len(recipes))
    for name, extension in recipes:
        payload+=text(name)+text("euclidean")+struct.pack("<6I",16,200,42,lists,1024,50)+extension
    payload+=trailing
    return struct.pack("<4sIII",b"GVDB",fmt,len(payload) if size is None else size,zlib.crc32(payload))+payload


LEGACY_GRAPH = ("vamana", struct.pack("<IId", 32, 64, 1.2))
MIXED = (("kdtree", b""), LEGACY_GRAPH, ("hnsw", b""), ("ivfflat", b""))


def verify_export(source):
    binary=source.parent/("export_records.exe" if os.name=="nt" else "export_records")
    subprocess.run(["g++","-std=c++17","-Ibackend","tools/export_records.cpp","-o",binary],
                   cwd=ROOT,check=True)
    destination=source.parent/"records"
    original=source.read_bytes()
    subprocess.run([binary,source,destination],check=True)
    exported=destination/source.name
    assert exported.read_bytes()==fixture(source.stem)
    for duplicate in (destination,source.parent):
        assert subprocess.run([binary,source,duplicate],capture_output=True).returncode!=0
    assert exported.read_bytes()==fixture(source.stem) and source.read_bytes()==original
    print("PASS records-only export, byte equality and refusal to overwrite")


def ready(port,path):
    deadline=time.monotonic()+10
    while True:
        builds=request(port,path+"/indexes")["indexes"]
        if not any(row["state"]=="Building" for row in builds):
            assert len(builds)==3 and all(row["state"]=="Ready" for row in builds),builds
            return builds
        assert time.monotonic()<deadline
        time.sleep(.025)


def run(server):
    folder=Path(tempfile.mkdtemp(dir=server.parent,prefix="snapshots-"))
    print("Snapshot evidence",folder)
    def call(*args,**kw):
        return request(port,*args,**kw)

    methods=[dict(algorithm=m) for m in ["bruteforce","kdtree","hnsw"]]+[dict(algorithm="ivfflat",nprobe=2)]
    def compare(path,stamp,query,ids):
        out=call(path+"/compare",dict(**stamp,**query,methods=methods))["methods"]
        assert len(out)==4
        for row in out:
            assert [hit["id"] for hit in row["results"]]==ids,row
            assert row["recall"]==(1 if ids else None),row
            assert "trace" not in row
        return out[0]["results"]

    cases=[]
    with vector_server(server,snapshot_dir=folder) as port:
        assert call("/snapshots")==[]
        for scenario in ("S1","F1"):
            created=call("/collections",dict(name=scenario+" β",source="custom numeric",dimension=1,metric="euclidean"))
            assert created["unsaved"] and created["savedRevision"] is None
            handle=created["collectionId"]
            path="/collections/"+handle
            rows=[dict(vector=[i],category=c,metadata="row 🗂 "+str(i))
                  for i,c in enumerate(["sport","food","math","cs","cs","cs"],1)]
            if scenario=="S1":
                rows=rows[:3]
                rows[0]["vector"]=[1.00004]
                rows[1]["vector"]=[1.00001]
                remove,query,ids=3,dict(vector=[1],k=2),[2,1]
            else:
                remove,query,ids=5,dict(vector=[0],k=3,filter=dict(category="cs"),excludeId=4),[2,6]
            initial=call(path+"/vectors",dict(**version(created),records=rows))
            if scenario=="F1":
                assert [r["id"] for r in call(path+"/search",dict(**version(initial),**query,algorithm="bruteforce"))["results"]]==[5,6]
                rows[1]["category"]="cs"
                initial=call(path+"/vectors/2",dict(**version(initial),record=rows[1]),method="PUT")
            stamp=version(call(path+"/vectors/"+str(remove),version(initial),method="DELETE"))
            for recipe in [dict(type="kdtree"),dict(type="hnsw",M=4,efConstruction=16,seed=5),
                           dict(type="ivfflat",nlist=2,seed=13)]:
                call(path+"/indexes",dict(**stamp,metric="euclidean",**recipe))
            old=ready(port,path)
            truth=compare(path,stamp,query,ids)
            assert len(call("/snapshots"))==len(cases)
            call(path+"/save",dict(**stamp,path="outside"),400)
            call(path+"/save",version(initial),409)
            saved=call(path+"/save",stamp)
            assert saved["savedRevision"]==stamp["revision"] and not saved["unsaved"]
            before=call(path+"/vectors")
            file=folder/(handle+".gvdb")
            good=file.read_bytes()
            magic,fmt,size,crc=struct.unpack("<4sIII",good[:16])
            assert (magic,fmt,size,crc)==(b"GVDB",1,len(good)-16,zlib.crc32(good[16:]))
            changed=call(path+"/vectors",dict(**stamp,records=[dict(vector=[5])]))
            assert changed["unsaved"] and changed["savedRevision"]==stamp["revision"]
            if os.name=="nt":
                with file.open("rb"):
                    call(path+"/save",version(changed),500)
                assert file.read_bytes()==good and call(path+"/vectors")["unsaved"]
            cases.append((handle,path,before,query,ids,truth,old,good))
    print("PASS explicit save, changes after save, exact references and v1 CRC")

    with vector_server(server,snapshot_dir=folder) as port:
        assert not call("/collections")["collections"]
        entries={s["handle"]:s for s in call("/snapshots")}
        assert len(entries)==2
        call("/snapshots/open",dict(confirm=True,handle="../x",checksum=0),400)
        for handle,path,before,query,ids,truth,old,good in cases:
            body=dict(handle=handle,checksum=entries[handle]["checksum"],confirm=True)
            call("/snapshots/open",dict(body,confirm=False),400)
            call("/snapshots/open",dict(body,checksum=body["checksum"]^1),409)
            opened=call("/snapshots/open",body)
            assert opened["instanceId"]!=before["instanceId"] and not opened["unsaved"]
            after=call(path+"/vectors")
            assert after==dict(before,instanceId=opened["instanceId"]),after
            stamp=version(opened)
            builds=ready(port,path)
            for a,b in zip(old,builds):
                assert a["buildId"]!=b["buildId"]
                for key in ("type","metric","seed","M","efConstruction","nlist","trainingCount","listSizes"):
                    assert a.get(key)==b.get(key)
            assert compare(path,stamp,query,ids)==truth
            for method in methods:
                search=dict(stamp,**query,**method)
                plain=call(path+"/search",search)
                traced=call(path+"/search",dict(search,trace=True))
                capped=call(path+"/search",dict(search,trace=True,traceLimit=1))
                assert plain["results"]==traced["results"]==capped["results"]==truth
                assert "trace" not in plain and not traced["trace"]["truncated"]
                assert capped["trace"]["truncated"] and capped["trace"]["events"]==traced["trace"]["events"][:1]
                assert traced["instanceId"]==stamp["instanceId"] and traced["revision"]==stamp["revision"]
                assert all(e["buildId"]==plain.get("buildId") for e in traced["trace"]["events"])
            call(path+"/search",dict(**version(before),**query,algorithm="bruteforce"),409)
            call(path+"/search",dict(**stamp,**query,algorithm="kdtree",buildId=old[0]["buildId"]),409)
            call("/snapshots/open",body,409)
            call("/snapshots/open",dict(body,**version(before)),409)
            if ids==[2,1]:
                self_hit=call(path+"/search",dict(**stamp,k=1,sourceId=1,algorithm="bruteforce"))
                assert self_hit["results"][0]["id"]==1 and self_hit["results"][0]["distance"]==0
                added=call(path+"/vectors",dict(**stamp,records=[dict(vector=[3])]))
                assert added["ids"]==[4]
                call("/snapshots/open",dict(body,**stamp),409)
                reopened=call("/snapshots/open",dict(body,**version(added)))
                assert reopened["count"]==2 and reopened["instanceId"]!=stamp["instanceId"]
                ready(port,path)
            else:
                compare(path,stamp,dict(query,filter=dict(category="unknown")),[])
                for method in methods:
                    empty=call(path+"/search",dict(stamp,**method,**query,trace=True) | {"filter":{"category":"unknown"}})
                    assert not empty["results"] and empty["distanceEvaluations"]==0
                    assert [e["type"] for e in empty["trace"]["events"]]==["stop"]
            assert (folder/(handle+".gvdb")).read_bytes()==good
        print("PASS restart S1, ID 4, self, F1, T1 off/on/capped for all four methods, rebuilt recall and stale identity guards")

        # Independent schema fixture. Keep both original saves untouched throughout.
        handle="11-22-33-44"
        file=folder/(handle+".gvdb")
        raw=fixture(handle)
        file.write_bytes(raw)
        body=dict(confirm=True,handle=handle,checksum=zlib.crc32(raw[16:]))
        live=call("/snapshots/open",body)
        path="/collections/"+handle
        before=call(path+"/vectors")
        assert [h["id"] for h in call(path+"/search",dict(**version(live),vector=[1],k=2,algorithm="bruteforce"))["results"]]==[2,1]
        corrupt=[raw[:-1],raw[:-1]+b"\1",fixture("10-20-30-40")]
        corrupt.extend(fixture(handle,**kw) for kw in [
            dict(fmt=2),dict(highest=1),dict(second=1),dict(position=1),dict(count=0xffffffff),
            dict(x=float("nan")),dict(x=float("inf")),dict(dims=0),dict(dims=0xffffffff),
            dict(revision=1),dict(revision=2**53),dict(inserted=2),dict(metric="unknown"),
            dict(recipes=(("ivfflat",b""),),lists=3),
            dict(bad_length=True),dict(size=0xffffffff),dict(trailing=b"extra")])
        for damaged in corrupt:
            file.write_bytes(damaged)
            error=call("/snapshots/open",dict(body,**version(live)),422)
            assert error["code"]=="invalid_snapshot" and error["field"]=="snapshot"
            assert call(path+"/vectors")==before and file.read_bytes()==damaged
            for original,*_,good in cases:
                assert (folder/(original+".gvdb")).read_bytes()==good
        file.write_bytes(raw)
        assert len(call("/snapshots"))==3
        print("PASS independent fixture and",len(corrupt),"invalid snapshots, live records and good files preserved")

        # v1 does not prefix recipes with lengths. A known legacy body can be
        # consumed between two live recipes. Never guess the next boundary.
        mixed=fixture(handle,recipes=MIXED)
        backup=folder/"legacy.backup"
        backup.write_bytes(mixed)
        file.write_bytes(backup.read_bytes())
        verify_export(file)
        opened=call("/snapshots/open",dict(body,**version(live),checksum=zlib.crc32(mixed[16:])))
        assert opened["skippedIndexes"]==["vamana"] and opened["highestId"]==3
        assert file.read_bytes()==mixed
        stamp=version(opened)
        current=call(path+"/vectors")
        assert current==dict(before,instanceId=opened["instanceId"])
        builds=ready(port,path)
        assert [b["type"] for b in builds]==["kdtree","hnsw","ivfflat"]
        compare(path,stamp,dict(vector=[1],k=2),[2,1])
        for bad in [("unknown",b""),("fixture",b""),("ivfrabitq",b"unknown size"),
                    ("vamana",LEGACY_GRAPH[1][:-1]),("vamana",struct.pack("<IId",32,64,float("nan")))]:
            damaged=fixture(handle,recipes=(MIXED[0],bad))
            file.write_bytes(damaged)
            call("/snapshots/open",dict(body,**stamp,checksum=zlib.crc32(damaged[16:])),422)
            assert call(path+"/vectors")==current and ready(port,path)==builds
            assert file.read_bytes()==damaged and backup.read_bytes()==mixed
        file.write_bytes(mixed)
        call(path+"/save",stamp)
        clean=file.read_bytes()
        assert b"vamana" not in clean and backup.read_bytes()==mixed
        restored=call("/snapshots/open",dict(body,**stamp,checksum=zlib.crc32(clean[16:])))
        assert "skippedIndexes" not in restored
        ready(port,path)
        added=call(path+"/vectors",dict(version(restored),records=[dict(vector=[2])]))
        assert added["ids"]==[4]
        print("PASS mixed v1 recipes, unknown lengths, unchanged active builds, clean resave and next ID")

        at_limit=fixture(handle,revision=2**53-1)
        file.write_bytes(at_limit)
        limit=call("/snapshots/open",dict(body,**version(added),checksum=zlib.crc32(at_limit[16:])))
        original=call(path+"/vectors")
        for method,endpoint,fields in [("POST","/vectors",dict(records=[dict(vector=[1])])),
                                       ("PUT","/vectors/1",dict(record=dict(vector=[2],category="",metadata=""))),
                                       ("DELETE","/vectors/1",{})]:
            error=call(path+endpoint,dict(version(limit),**fields),409,method)
            assert error["code"]=="revision_limit" and call(path+"/vectors")==original
        assert file.read_bytes()==at_limit
        print("PASS revision ceiling preserves the last browser-safe state")

        # Empty and fully deleted collections differ in their ID and position history.
        wide=call("/collections",dict(name="Wide",source="numeric",dimension=768,metric="cosine"))
        handle=wide["collectionId"]
        path="/collections/"+handle
        def round_trip(stamp):
            call(path+"/save",stamp)
            before=call(path+"/vectors")
            entry=next(s for s in call("/snapshots") if s["handle"]==handle)
            fresh=call("/snapshots/open",dict(**stamp,handle=handle,checksum=entry["checksum"],confirm=True))
            assert call(path+"/vectors")==dict(before,instanceId=fresh["instanceId"])
            return version(fresh)
        stamp=round_trip(version(wide))
        row=dict(vector=[1.00001]+[0]*767,category="β",metadata="line\n\0two")
        added=call(path+"/vectors",dict(**stamp,records=[dict(row,id=50),dict(row,id=7)]))
        stamp=round_trip(version(added))
        assert [x["position"] for x in call(path+"/vectors")["records"]]==[2,1]
        for key in [50,7]:
            stamp=version(call(path+"/vectors/"+str(key),stamp,method="DELETE"))
        stamp=round_trip(stamp)
        added=call(path+"/vectors",dict(**stamp,records=[row]))
        assert added["ids"]==[51] and call(path+"/vectors")["records"][0]["position"]==3
        print("PASS empty and deleted collections, nonsequential IDs, 768D cosine and embedded text")

        # Independent writers can have equal revisions for different content.
        entry=next(s for s in call("/snapshots") if s["handle"]==handle)
        file=folder/(handle+".gvdb")
        with vector_server(server,snapshot_dir=folder) as other:
            opened=request(other,"/snapshots/open",dict(handle=handle,checksum=entry["checksum"],confirm=True))
            second=request(other,path+"/vectors",dict(version(opened),records=[dict(row,metadata="other")]))
            assert second["revision"]==added["revision"]
            call(path+"/save",version(added))
            latest=file.read_bytes()
            error=request(other,path+"/save",version(second),409)
            assert error["code"]=="snapshot_changed" and file.read_bytes()==latest
            assert request(other,path+"/vectors")["unsaved"]
        # Corruption can change bytes without updating the stored checksum.
        damaged=latest[:-1]+bytes([latest[-1]^1])
        file.write_bytes(damaged)
        assert call(path+"/save",version(added),409)["code"]=="snapshot_changed"
        assert file.read_bytes()==damaged
        file.rename(folder/"damaged.backup")
        call(path+"/save",version(added))
        assert file.read_bytes()==latest and not list(folder.glob("*.tmp")) and not list(folder.glob("*.lock"))
        print("PASS competing writers, changed file protection and backup recovery")


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve())
