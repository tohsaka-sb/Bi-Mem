"""Run the clean LoCoMo reader with real incremental retrieval on OpenLux."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[name]='1'
os.environ.update(HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false',CUDA_VISIBLE_DEVICES='')
import json, hashlib, time, getpass, threading, traceback, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from collections import Counter
from openai import OpenAI
from scripts.eval.test_locomo import advancedMemAgent, AgenticMemorySystem, load_locomo_dataset
from scripts.eval.locomo_prompt import PROMPT_VERSION
from src.bimem.core import utils

ROOT=Path('output/benchmarks/locomo-group-c-openlux')
MODEL='gpt-4o-mini:floor'
BASE='https://api.openlux.ai/v1'
DATA=Path('data/locomo10.json')
def sha(data):
    return hashlib.sha256(data).hexdigest()

def save(path,obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2))
    tmp.replace(path)

def append(path,obj):
    with path.open('a') as f:
        f.write(json.dumps(obj,ensure_ascii=False)+'\n')

def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

def report():
    rows=[r for p in ROOT.glob('sample*/qa.jsonl') for r in read(p)]
    assert len({(r['sample'],r['index']) for r in rows})==len(rows)
    def score(group):
        return dict(n=len(group),**{k:round(100*sum(r[k] for r in group)/len(group),4) for k in ('f1','bleu1','exact_match')}) if group else dict(n=0)
    save(ROOT/'summary.json',dict(model=MODEL,version=PROMPT_VERSION,overall=score(rows),
        by_category={c:score([r for r in rows if r['category']==c]) for c in range(1,5)},
        nonempty_retrieval=sum(bool(r['nodes'] and r['context']) for r in rows)))

class Client:
    def __init__(self,folder,key):
        self.folder=folder
        self.client=OpenAI(api_key=key,base_url=BASE,timeout=100,max_retries=0)
        self.lock=threading.Lock()
        self.local=threading.local()
        self.cache={r['hash']:r['text'] for r in read(folder/'calls.jsonl') if 'text' in r}
        self.failed=False

    def get_completion(self,prompt,response_format=None,temperature=0.7):
        if prompt.startswith("Incrementally update a scene memory"):
            prompt="Keep the scene summary concise (at most 120 words), with at most 8 keywords and 6 tags. Consolidate older details. "+prompt
        params=dict(model=MODEL,messages=[dict(role='system',content='You must respond with a JSON object.'),
            dict(role='user',content=prompt)],response_format=response_format,temperature=temperature,max_tokens=1000)
        h=sha(json.dumps(params,sort_keys=True).encode())
        self.local.last_hash=h
        if h in self.cache:
            return self.cache[h]
        for attempt in range(5):
            if self.failed:
                raise RuntimeError('API stopped')
            try:
                res=self.client.chat.completions.create(**params)
                msg=res.choices[0]
                if msg.finish_reason!='stop':
                    params['max_tokens']=min(4000,params['max_tokens']*2)
                    raise ValueError('incomplete')
                text=msg.message.content
                decoded=json.loads(text.strip().removeprefix('```json').removesuffix('```'))
                if not isinstance(decoded,dict):
                    raise ValueError('invalid object')
                if response_format:
                    field=next(iter(response_format['json_schema']['schema']['properties']))
                    if not isinstance(decoded.get(field),str) or not decoded[field].strip():
                        raise ValueError('empty field')
                with self.lock:
                    append(self.folder/'calls.jsonl',dict(hash=h,model=res.model,usage=res.usage.model_dump() if res.usage else None,text=text))
                    self.cache[h]=text
                return text
            except Exception as exc:
                status=getattr(exc,'status_code',None)
                with self.lock:
                    append(self.folder/'calls.jsonl',dict(hash=h,error=type(exc).__name__,status=status,attempt=attempt))
                if status in (400,401,402,403,404,422) or attempt==4:
                    self.failed=True
                    raise RuntimeError(f'API failure {type(exc).__name__} {status}') from None
                time.sleep(2**attempt*2)

def sample_run(sample,key):
    folder=ROOT/('sample'+sample.sample_id)
    folder.mkdir(exist_ok=True)
    if (folder/'done.json').exists():
        return
    client=Client(folder,key)
    memory=AgenticMemorySystem(model_name='data/benchmarks/models/MiniLM',llm_model=MODEL,api_key=key)
    memory.llm_controller.llm=memory.scene_manager.llm=memory.persona_manager.llm=client
    analyze=memory.persona_manager.analyze_scene
    def retry_persona(scene, profiles):
        for attempt in range(6):
            try:
                return analyze(scene,profiles)
            except ValueError as exc:
                if client.failed or attempt==5:
                    raise
                client.cache.pop(client.local.last_hash,None)
                append(folder/'rejected.jsonl',dict(hash=client.local.last_hash,error=str(exc)))
    memory.persona_manager.analyze_scene=retry_persona
    agent=advancedMemAgent.__new__(advancedMemAgent)
    agent.memory_system=memory
    agent.retriever_llm=SimpleNamespace(llm=client)
    agent.retrieval_strategy='graph_traversal'
    agent.top_k_levels=[2,3,5]
    agent.include_scene_insights=True
    turns=[(s.date_time,f'Speaker {t.speaker} says: {t.text}') for _,s in sorted(sample.conversation.sessions.items()) for t in s.turns]
    ck=folder/'memory.pkl'
    if ck.exists():
        memory.load(ck)
    def progress(stage):
        save(folder/'status.json',dict(stage=stage,turn=memory.turn_count,total=len(turns),levels=dict(Counter(a['level'] for _,a in memory.graph.nodes(data=True)))))
    if not (folder/'ready.json').exists():
        progress('build')
        with ThreadPoolExecutor(max_workers=3) as pool:
            original=memory._analyze_content
            pending={}
            for i in range(memory.turn_count,len(turns)):
                for j in range(i,min(i+9,len(turns))):
                    if j not in pending:
                        pending[j]=pool.submit(original,turns[j][1])
                metadata=pending.pop(i).result()
                if client.failed or not metadata:
                    raise RuntimeError('fact analysis failed')
                memory._analyze_content=lambda content: metadata
                try:
                    agent.add_memory(turns[i][1],time=turns[i][0])
                finally:
                    memory._analyze_content=original
                if client.failed:
                    raise RuntimeError('maintenance failed')
                if memory.turn_count%25==0:
                    memory.save(ck)
                    progress('build')
        memory.save(ck)
        progress('refine')
        memory.build_hierarchy_batch(enable_refinement=True)
        if client.failed:
            raise RuntimeError('hierarchy failed')
        memory.save(ck)
        save(folder/'ready.json',dict(turns=memory.turn_count))
    assert memory.turn_count==len(turns)
    progress('qa')
    qa=folder/'qa.jsonl'
    done={r['index'] for r in read(qa)}
    questions=[(i,q) for i,q in enumerate(sample.qa) if q.category in (1,2,3,4)]
    def answer(pair):
        i,q=pair
        pred,prompt,ctx,ids=agent.answer_question(q.question,q.category)
        assert ctx and ids and not client.failed
        ref=str(q.final_answer)
        a,b=map(lambda s:set(utils.simple_tokenize(s.strip())),(pred,ref))
        return dict(sample=sample.sample_id,index=i,category=q.category,question=q.question,prediction=pred,
            reference=ref,nodes=ids,context=ctx,prompt_sha256=sha(prompt.encode()),
            f1=2*len(a&b)/(len(a)+len(b)) if a and b else 0,
            bleu1=utils.calculate_bleu_scores(pred.strip(),ref.strip())['bleu1'],
            exact_match=int(pred.strip().lower()==ref.strip().lower()))
    memory.retriever._build_bm25()
    with ThreadPoolExecutor(max_workers=3) as pool:
        for row in pool.map(answer,[x for x in questions if x[0] not in done]):
            append(qa,row)
    assert len(read(qa))==len(questions)
    save(folder/'done.json',dict(n=len(questions)))
    progress('done')

def main():
    key=getpass.getpass('OpenLux key: ')
    ROOT.mkdir(exist_ok=True,parents=True)
    sources=[DATA,Path('scripts/eval/locomo_prompt.py'),Path('scripts/eval/test_locomo.py'),*Path('src/bimem/core').glob('*.py')]
    config=dict(model=MODEL,base=BASE,version=PROMPT_VERSION,refinement=True,strategy='graph_traversal',hashes={str(p):sha(p.read_bytes()) for p in sources})
    manifest=ROOT/'manifest.json'
    if manifest.exists():
        assert json.loads(manifest.read_text())==config
    save(manifest,config)
    samples=load_locomo_dataset(DATA)
    save(ROOT/'protocol.json',dict(scene_update='120 words, 8 keywords, 6 tags after oversized scene failures',resume_boundary={p.parent.name:json.loads(p.read_text()).get('turn') for p in ROOT.glob('sample*/status.json')})) if not (ROOT/'protocol.json').exists() else None
    selected=set(sys.argv[1:] or [s.sample_id for s in samples])
    samples=[s for s in samples if s.sample_id in selected]
    import multiprocessing as mp
    def worker(sample):
        try:
            sample_run(sample,key)
        except Exception as e:
            save(ROOT/('sample'+sample.sample_id)/'status.json',dict(stage='error',error=type(e).__name__,detail=str(e).replace(key,'[redacted]')[:150],line=traceback.extract_tb(e.__traceback__)[-1].lineno))
            sys.exit(1)
    ctx=mp.get_context('fork')
    live=[]
    while samples or live:
        live=[p for p in live if p.is_alive()]

        while samples and len(live)<10:
            p=ctx.Process(target=worker,args=(samples.pop(0),))
            p.start()
            live.append(p)
        if not sys.argv[1:]: report()
        time.sleep(5)
    if not sys.argv[1:]: report()
    print((ROOT/'summary.json').read_text())
if __name__=='__main__':
    main()
