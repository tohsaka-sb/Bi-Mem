"""Verify the saved reader requests and independently recompute group C metrics."""
import hashlib
import json
from pathlib import Path
from collections import Counter
from statistics import mean
from scripts.eval.locomo_prompt import build_locomo_prompt
from src.bimem.core import utils

root = Path('output/benchmarks/locomo-group-c-openlux')
manifest = json.loads((root/'manifest.json').read_text())
for path, digest in manifest['hashes'].items():
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
data = json.loads(Path('data/locomo10.json').read_text())
expected = {(str(i), j): q for i,s in enumerate(data) for j,q in enumerate(s['qa']) if q['category'] in (1,2,3,4)}
rows = {}
models = Counter()
for folder in sorted(root.glob('sample*')):
    if not (folder/'qa.jsonl').exists():
        continue
    calls = {c['hash']:c for c in map(json.loads,(folder/'calls.jsonl').open()) if 'text' in c}
    for r in map(json.loads,(folder/'qa.jsonl').open()):
        key = (r['sample'], r['index'])
        assert key not in rows
        q = expected[key]
        assert (r['question'],r['category'],r['reference']) == (q['question'],q['category'],str(q['answer']))
        assert r['nodes'] and r['context'].strip()
        prompt = build_locomo_prompt(r['question'],r['category'],r['context'])
        assert hashlib.sha256(prompt.encode()).hexdigest() == r['prompt_sha256']
        schema = dict(type='object',properties={'answer':{'type':'string'}},required=['answer'],additionalProperties=False)
        request = dict(model=manifest['model'],messages=[dict(role='system',content='You must respond with a JSON object.'),dict(role='user',content=prompt)],
                       response_format=dict(type='json_schema',json_schema=dict(name='response',schema=schema,strict=True)),temperature=0.0,max_tokens=1000)
        call = calls[hashlib.sha256(json.dumps(request,sort_keys=True).encode()).hexdigest()]
        models[call['model']] += 1
        rows[key] = r
utils.calculate_bert_scores = lambda *args: {}
utils.calculate_meteor_score = lambda *args: 0
utils.calculate_sentence_similarity = lambda *args: 0
utils.calculate_rouge_scores = lambda *args: {}
for r in rows.values():
    m = utils.calculate_metrics(r['prediction'], r['reference'])
    for k in ('f1','bleu1','exact_match'):
        assert abs(m[k]-r[k]) < 1e-9
print(len(rows),models)
assert rows.keys() == expected.keys()
old = json.loads(Path('output/benchmarks/2026-12-24-prompt-leakage-audit/local/audit.json').read_text())
hits = {(r['sample_id'],r['qa_index_zero_based']) for r in old['rows'] if r['category']==3 and r['instructions_has_answer_quoted_exactly']}
assert len(hits)==32
groups = {'总体':list(rows.values())}
for c,label in enumerate(['多跳','时间','开放域','单跳'],1):
    groups[label]=[r for r in rows.values() if r['category']==c]
groups['开放域 · 旧指令命中']=[r for k,r in rows.items() if k in hits]
groups['开放域 · 其余']=[r for k,r in rows.items() if k not in hits and r['category']==3]
lines=['# LoCoMo 实验组 C','', '使用 OpenLux 的 gpt-4o-mini:floor 和 locomo-format-v1。每段对话独立建图，逐条写入 5,882 个事实，启用场景校准。检索采用 MiniLM、BM25 和 graph_traversal。类别 1–4 的初始 k 分别为 35、25、30、25。按题平均，分值乘以 100。','',
'| 范围 | 题数 | F1 | BLEU-1 | 精确匹配率（%） |','|---|---:|---:|---:|---:|']
for name,group in groups.items():
    lines.append(f'| {name} | {len(group)} | '+' | '.join(f'{100*mean(r[k] for r in group):.2f}' for k in ('f1','bleu1','exact_match'))+' |')
lines+=['','逐题核对了问题、参考答案、非空上下文、节点 ID 列表、新版提示词哈希及对应 API 请求记录。按仓库评分函数复算一致。作答响应模型标识为 '+str(dict(models))+'。','',
'初次建图出现摘要输出截断，随后从头重建所有对话并复用成功的事实分析。增量场景更新提示要求最多 120 个英文词、8 个关键词和 6 个标签，属于本次实验的额外设置。无效 persona 决策重试，保留原校验。未运行旧提示词对照，两个开放域子集难度可能不同，分差不能用于估计泄漏带来的增益。']
Path('docs/benchmarks/locomo-group-c-openlux.md').write_text('\n'.join(lines)+'\n')
