"""Phase 08. Independent eligibility checks on a disposable HTTP workspace."""
from http.client import HTTPConnection
import json
import sys
from urllib.parse import urlencode

from collection_api import version


def run(port):
    requests = 0

    def call(path, data=None, method=None, status=200):
        nonlocal requests
        conn = HTTPConnection("127.0.0.1", port, timeout=10)
        try:
            conn.request(method or ("POST" if data is not None else "GET"), path,
                         None if data is None else json.dumps(data), {"Content-Type":"application/json"})
            reply = conn.getresponse()
            result = json.load(reply)
            requests += 1
            assert reply.status == status, (path, reply.status, str(result)[:300])
            return result
        finally:
            conn.close()

    def verify(row, eligible, expected, k, exact=True):
        ids = [hit["id"] for hit in row["results"]]
        assert set(ids) <= set(eligible) and len(set(ids)) == len(ids)
        assert row["eligibleCount"] == len(eligible) and len(ids) <= len(expected)
        assert row["eligibilityShortfall"] == k-len(expected)
        assert row["budgetShortfall"] == len(expected)-len(ids)
        assert row["shortfall"] == k-len(ids)
        if exact:
            assert ids == expected, (ids,expected)
        if not eligible:
            assert row["recall"] is None and row["distanceEvaluations"] == 0
        else:
            assert abs(row["recall"] - len(set(ids)&set(expected))/len(expected)) < 1e-10
        assert row["missingIds"] == [i for i in expected if i not in ids]

    view = call("/items?versioned=1")
    methods = view["demo"]["algorithms"]
    items = view["items"]
    source = items[0]
    special = "Custom & Music + β"
    for label in [special, ""]:
        new = call("/insert", dict(metadata="phase08",category=label,embedding=source["embedding"]))
        assert new["id"]
    view = call("/items?versioned=1")
    for label in (source["category"],special,"","unknown"):
        args = dict(version(view),sourceId=source["id"],excludeId=source["id"],
                    category=label,k=10,metric="euclidean",nprobe=4)
        eligible = [r for r in view["items"] if r["category"]==label and r["id"]!=source["id"]]
        expected = [r["id"] for r in sorted(eligible,key=lambda r: (
            sum((x-y)**2 for x,y in zip(r["embedding"],source["embedding"])),r["id"]))][:10]
        compared = call("/benchmark?"+urlencode(args))
        assert compared["filter"]=={"category":label} and compared["eligibleCount"]==len(eligible)
        for row in compared["methods"]:
            single = call("/search?"+urlencode(dict(args,algo=row["algo"],trace=1)))
            assert single["results"] == row["results"] and single["filter"]==compared["filter"]
            for result in (row,single):
                verify(result,[r["id"] for r in eligible],expected,10)
            if not eligible:
                assert len(single["trace"]["events"])==1
                if row["algo"]=="ivfflat":
                    assert row["ivfflat"]["nprobe"]==0
    call("/search?sourceId=1&category=a&category=b",status=400)
    print("PASS demo Search and Compare, exclusion, exact labels, Unicode, empty category and zero work")

    def create(name, labels):
        c=call("/collections",dict(name=name,source="fixture",dimension=1,metric="euclidean"))
        base="/collections/"+c["collectionId"]
        d=call(base+"/vectors",dict(version(c),records=[
            dict(id=i,vector=[i],category=label) for i,label in enumerate(labels,1)]))
        return base,version(d)

    base,stamp=create("F1",["sport","food","math","cs","cs","cs"])
    for step,expected in enumerate(([5,6],[2,5,6],[2,6])):
        if step==1:
            stamp=version(call(base+"/vectors/2",dict(stamp,record=dict(vector=[2],category="cs",metadata="")),"PUT"))
        if step==2:
            stamp=version(call(base+"/vectors/5",stamp,"DELETE"))
        specs=[]
        for name in methods:
            spec=dict(algorithm=name)
            if name!="bruteforce":
                config=dict(stamp,type=name,metric="euclidean")
                if name=="ivfflat":
                    config["nlist"]=spec["nprobe"]=2
                spec["buildId"]=call(base+"/indexes",config)["buildId"]
            specs.append(spec)
        for category in ("cs","CS"):
            ids=expected if category=="cs" else []
            query=dict(stamp,filter={"category":category},vector=[0],excludeId=4,k=3)
            comparison=call(base+"/compare",dict(query,methods=specs))
            assert comparison["filter"]==query["filter"] and comparison["excludeId"]==4
            for spec,row in zip(specs,comparison["methods"],strict=True):
                verify(row,ids,ids,3)
                for opts in ({},{"trace":True},{"trace":True,"traceLimit":1}):
                    single=call(base+"/search",dict(query,**spec,**opts))
                    assert single["results"]==row["results"]
                    assert [h["distance"] for h in single["results"]]==ids
                    verify(single,ids,ids,3)
                if spec["algorithm"]=="ivfflat":
                    assert row["candidatesEvaluated"]==len(ids) and row["allEligibleScored"]
                    assert row["nprobe"]==(2 if ids else 0)
    for invalid in (None, {}, {"category":1}, {"category":["cs"]}, {"other":"cs"}):
        call(base+"/search",dict(query,algorithm="bruteforce",filter=invalid),status=400)

    base,stamp=create("limits",["common"]*90+["rare"]*6)
    for name,params in [("hnsw",dict(M=2)),("ivfflat",dict(nlist=4))]:
        assert call(base+"/indexes",dict(stamp,type=name,metric="euclidean",**params))["state"]=="Ready"
    query=dict(stamp,vector=[1],k=3,filter={"category":"rare"},excludeId=91)
    for broad in (False,True):
        specs=[dict(algorithm="hnsw",efSearch=96 if broad else 1),
               dict(algorithm="ivfflat",nprobe=4 if broad else 1)]
        compared=call(base+"/compare",dict(query,methods=specs))
        for spec,row in zip(specs,compared["methods"],strict=True):
            verify(row,range(92,97),[92,93,94],3,broad)
            assert row["budgetShortfall"]==(0 if broad else 3)
            single=call(base+"/search",dict(query,**spec,trace=True))
            assert row["results"]==single["results"]
            if spec["algorithm"]=="hnsw":
                assert row["expanded"]<=row["effectiveEfSearch"]<=row["efSearchLimit"]
                assert any(e.get("eligible") is False for e in single["trace"]["events"])
            else:
                assert row["allEligibleScored"]==broad and row["candidatesEvaluated"]==(5 if broad else 0)
    print("PASS F1 edits, deletion, T1, zero scoring, HNSW/IVF limits and recovery,",requests,"requests")


if __name__=="__main__":
    run(int(sys.argv[1]))
