"""Local document growth checks with deterministic 768D embeddings."""
import sys
from pathlib import Path

from keyword_api import verify
from rag_api import Contract, fixture_server


def run(binary):
    with fixture_server(binary,False) as (port,model):
        client=Contract(port,model,timeout=30)
        texts={}
        for i in range(1,1001):
            token=f"marker{i}"
            text=f"Station {token} has platform {i}."
            model.vectors[text]=model.vectors[token]=[1,i/1000]
            doc=client.api("/doc/insert",dict(title=f"Station {i}",text=text,category="rail"))
            key,=doc["ids"]
            texts[key]=text
            if i not in (9,10,100,1000):
                continue
            view=client.api("/doc/list?details=1")
            client.expect(len(view["documents"]),i,"document count")
            for mode in ("bm25","tfidf","dense","hybrid"):
                q=dict(question=token,k=1,retrieval=mode)
                if mode in ("dense","hybrid"):
                    q["denseAlgorithm"]="bruteforce"
                result=client.api("/doc/search",q)
                client.expect([h["id"] for h in result["contexts"]],[key],mode)
                if mode in ("bm25","tfidf"):
                    verify(result,texts,q)
            print("PASS",i,"documents, exact dense, BM25, TF-IDF and hybrid",flush=True)
        print("PASS document growth",client.requests,"requests")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    run(Path(sys.argv[1]).resolve())
