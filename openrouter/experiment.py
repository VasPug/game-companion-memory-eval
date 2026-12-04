"""Run the frozen pilot prompts on OpenRouter without application token caps."""
import argparse
import concurrent.futures
import getpass
import http.client
import json
import os
from pathlib import Path
import threading
import time
import urllib.error
import urllib.request
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT / "memory"))
import run_memory as mem

PROVIDERS = {"google/gemma-3-4b-it": "DeepInfra",
             "deepseek/deepseek-v4.1-flash-1017": "DeepInfra",
             "liquid/lfm-3-1.7b": "Liquid"}
ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"
lock = threading.Lock()

def lines(path):
    if not path.exists(): return []
    with path.open() as f: return [json.loads(line) for line in f]

def adapter(key):
    def call(model, instructions, prompt, schema, _legacy_limit=None):
        # The frozen trajectory passes old per-stage caps; omit them from new requests.
        body={"model":model, "messages":[{"role":"system","content":instructions},{"role":"user","content":prompt}],
              "provider":{"only":[PROVIDERS[model]],"require_parameters":True,"allow_fallbacks":False},
              "response_format":{"type":"json_schema","json_schema":{"name":"result","strict":True,"schema":schema}}}
        request=urllib.request.Request(ENDPOINT,data=json.dumps(body).encode(),
                    headers={"Authorization":"Bearer "+key,"Content-Type":"application/json"})
        start=time.monotonic()
        for attempt in range(5):
            try:
                with urllib.request.urlopen(request,timeout=150) as f: raw=json.load(f)
                if "error" in raw:
                    code=raw["error"].get("code")
                    raise RuntimeError("Provider error "+str(code))
                break
            except (urllib.error.URLError,ConnectionError,TimeoutError,http.client.IncompleteRead) as error:
                code=getattr(error,"code",None)
                if code not in (None,429,500,502,503,504) or attempt==4:
                    raise RuntimeError("OpenRouter request failed: "+str(code or type(error).__name__)) from None
                time.sleep(min(30,2**(1+attempt)))
        choice=raw["choices"][0]
        prediction=None
        status=choice["finish_reason"]
        if status=="stop":
            try:
                prediction=json.loads(choice["message"]["content"])
            except (TypeError,ValueError):
                status="invalid_json"
        return {"response_id":raw["id"],"returned_model":raw["model"],"provider":raw.get("provider"),
                "input_sha256":mem.baseline.digest(prompt.encode()),"usage":raw["usage"],
                "response_message":choice["message"],
                "cost_usd":raw["usage"].get("cost"),"prediction":prediction,"api_status":status,
                "latency_s":time.monotonic()-start}
    return call

def safe_name(model):
    return model.replace("/","__")

def baseline(path,model,cases,call):
    previous={(r["question_id"],r["repeat"]):r for r in lines(path)}
    def job(qid,rep):
        prompt,gold,_=cases[qid]
        r=call(model,mem.baseline.INSTRUCTIONS,prompt,mem.baseline.SCHEMA)
        r.update(model=model,question_id=qid,repeat=rep,gold=gold,
                 correct=bool(r["prediction"] and r["prediction"]["choice"]==gold))
        with lock, path.open("a") as f:f.write(json.dumps(r)+"\n")
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        fs=[pool.submit(job,q,rep) for q in cases for rep in range(5) if (q,rep) not in previous]
        for f in concurrent.futures.as_completed(fs):f.result()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    ap.add_argument("--dry-run",action="store_true")
    args=ap.parse_args()
    cases=mem.baseline.prepare()
    eps=mem.load_episodes()
    config={"providers":PROVIDERS,"repeats":5,"reasoning":"provider default","context":"same frozen pilot prompts",
            "output_token_limit":None,
            "runner_sha256":mem.baseline.digest(Path(__file__).read_bytes()),"dependencies":{
        str(p.relative_to(ROOT)):mem.baseline.digest(p.read_bytes()) for p in
        [ROOT/"baseline/run.py",ROOT/"memory/run_memory.py",ROOT/"baseline/questions.json"]}}
    if args.dry_run:
        print(len(cases),"questions,",len(eps),"episodes,",sum(max(v[2])+1 for v in eps.values())*5,"writes per model")
        return
    root=args.out;root.mkdir(parents=True,exist_ok=True)
    config_path=root/"config.json"
    if config_path.exists(): assert json.loads(config_path.read_text())==config
    else: config_path.write_text(json.dumps(config,indent=2))
    key=os.environ.get("OPENROUTER_API_KEY") or getpass.getpass("OpenRouter credential: ")
    call=adapter(key)
    # The original trajectory helper uses the model label as a local filename.
    names={safe_name(m):m for m in PROVIDERS}
    mem.call=lambda safe,*rest:call(names[safe],*rest)
    def run_model(m):
        d=root/safe_name(m); d.mkdir(exist_ok=True)
        baseline(d/"baseline.jsonl",m,cases,call)
        print(m,"baseline finished",flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
            fs=[pool.submit(mem.trajectory,d,safe_name(m),ep,rep,e) for rep in range(5) for ep,e in eps.items()]
            for f in concurrent.futures.as_completed(fs):f.result()
        print(m,"memory finished",flush=True)
    fail=False
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(PROVIDERS)) as pool:
        fs={pool.submit(run_model,m):m for m in PROVIDERS}
        for f in concurrent.futures.as_completed(fs):
            try: f.result()
            except Exception as e:
                print(fs[f],type(e).__name__,str(e)[:150],flush=True); fail=True
    if fail:raise SystemExit(1)
if __name__=="__main__":main()
