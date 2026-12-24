"""Controlled evidence/reader/judge diagnostics on frozen AMA and PerMem runs."""
import argparse
import json
import pickle
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from scripts.eval.benchmark_recent import MeteredLLM, graph_digest, read_key_stdin, write_json
from src.bimem.benchmarks.datasets import load_ama, load_permem


def parallel(tasks, function, workers=3):
    results = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = [pool.submit(function, task) for task in tasks]
        for future in as_completed(pending):
            results.append(future.result())
    return results


def grade_batches(llm, rows, batch_size=6):
    shuffled = list(rows)
    random.Random(1025).shuffle(shuffled)
    batches = [shuffled[i:i + batch_size] for i in range(0, len(shuffled), batch_size)]
    def grade(batch):
        visible = [{key: row[key] for key in ['id', 'question', 'reference', 'answer']} for row in batch]
        prompt = ('Evaluate each candidate against its reference for factual accuracy, essential detail and relevance. '
                  'Accept equivalent wording. Judge only the candidate, without inferring missing information. '
                  'Return JSON {"grades": [{"id": "...", "correct": true, "reason": "brief reason"}]}. '
                  'Return exactly one grade per input ID.\nCases:\n' + json.dumps(visible, ensure_ascii=False))
        data = json.loads(llm.complete(prompt, json_mode=True, max_tokens=2000))['grades']
        if (len(data) != len(batch) or {r['id'] for r in data} != {r['id'] for r in batch}
                or not all(isinstance(r.get('correct'), bool) for r in data)):
            raise ValueError('Invalid blinded judge batch')
        return data
    return {r['id']: r for batch in parallel(batches, grade) for r in batch}


def memory_from(path, model_path):
    from src.bimem.core.memory_layer import AgenticMemorySystem
    return AgenticMemorySystem(model_name=model_path, storage_path=path)


def stats(memory):
    facts = memory.fact_node_ids
    n = len(facts)
    edges = sum(memory.graph.nodes[a].get('level') == memory.graph.nodes[b].get('level') == 'fact'
                for a, b in memory.graph.edges())
    corpus = memory.retriever.corpus
    lengths = [len(memory.retriever.model.tokenizer.encode(text, truncation=False, verbose=False)) for text in corpus]
    limit = memory.retriever.model.max_seq_length
    return {'facts': n, 'fact_edges': edges, 'fact_edge_density': edges / (n * (n - 1)) if n > 1 else 0,
            'scene_sizes': [len(memory._scene_facts(node)) for node, attrs in memory.graph.nodes(data=True)
                            if attrs.get('level') == 'scene'],
            'embedding_token_limit': limit, 'documents_over_embedding_limit': sum(x > limit for x in lengths),
            'document_count': len(lengths), 'document_tokens_median': float(np.median(lengths)),
            'document_tokens_max': max(lengths),
            'graph_digest': graph_digest(memory.graph)}


def ranked_fact_ids(memory, question, user_only=False, k=10):
    ids = list(memory.graph)
    ranked = memory.retriever.search(question, k=len(ids))
    return [ids[i] for i in ranked if memory.graph.nodes[ids[i]].get('level') == 'fact'
            and (not user_only or '— user:' in memory.graph.nodes[ids[i]]['content'])][:k]


def text_for(memory, ids):
    return '\n\n'.join(memory.graph.nodes[n]['content'] for n in ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--old-root', default='output/benchmarks/2026-10-25')
    parser.add_argument('--ama-data', default='/tmp/bimem-benchmarks/ama.jsonl')
    parser.add_argument('--permem-data', default='/tmp/bimem-benchmarks/permem.zip')
    parser.add_argument('--model', default='deepseek-v4-flash-ascend')
    parser.add_argument('--embedding-model', default='/tmp/bimem-benchmark-model')
    parser.add_argument('--output', required=True)
    parser.add_argument('--key-stdin', action='store_true')
    args = parser.parse_args()
    if args.key_stdin:
        read_key_stdin()
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    if (root / 'api_calls.jsonl').exists():
        raise ValueError('Use a fresh diagnostic output directory')
    llm = MeteredLLM(args.model, root / 'api_calls.jsonl', 128)
    started = time.monotonic()
    old_root = Path(args.old_root)
    ama_root, permem_root = old_root / 'ama_episode0', old_root / 'permem_user0_prefix12_fixed'
    ama = memory_from(ama_root / 'memory.pkl', args.embedding_model)
    permem = memory_from(permem_root / 'memory.pkl', args.embedding_model)
    write_json(root / 'structural.json', {'ama': stats(ama), 'permem': stats(permem)})
    ama_old = json.loads((ama_root / 'results.json').read_text())
    permem_old = json.loads((permem_root / 'results.json').read_text())
    case = load_ama(args.ama_data, '0')
    pc = load_permem(args.permem_data, max_sessions=12)

    # Exact old answers, blinded and reshuffled: isolate judge substitution.
    old_answers = []
    for i, row in enumerate(ama_old):
        for name, answer_key, score_key in [('bimem', 'answer', 'score'), ('no_memory', 'no_memory_answer', 'no_memory_score')]:
            old_answers.append({'id': f'old-{i}-{name}', 'question': row['question'], 'reference': row['reference'],
                                'answer': row[answer_key], 'previous_score': row[score_key], 'condition': name})
    prior_judgments = old_root.parent / '2026-10-25-deepseek' / 'diagnosis' / 'old_answer_rejudge.json'
    if prior_judgments.exists():
        old_answers = json.loads(prior_judgments.read_text())
        write_json(root / 'rejudge_reuse.json', {'source': str(prior_judgments), 'note': 'Same DeepSeek judge and exact frozen answers; initial attempt provenance retained.'})
    else:
        grades = grade_batches(llm, old_answers)
        for row in old_answers:
            row['rejudge'] = grades[row['id']]
    write_json(root / 'old_answer_rejudge.json', old_answers)
    print(json.dumps({'stage': 'old_answer_rejudge', 'done': len(old_answers)}), flush=True)

    # Four answer conditions share the same reader and blinded judge.
    tasks = []
    all_facts = '\n\n'.join(item.content for item in case.inputs)
    for i, row in enumerate(ama_old):
        contexts = {'original_graph': row['retrieved_context'],
                    'fact_ranking_k10': text_for(ama, ranked_fact_ids(ama, row['question'])),
                    'full_trajectory_control': all_facts, 'no_memory': '(No memory available.)'}
        for name, context in contexts.items():
            tasks.append({'id': f'new-{i}-{name}', 'condition': name, 'question': row['question'],
                          'reference': row['reference'], 'context': context, 'question_index': i})
    def answer(task):
        prompt = ('Answer the question using only the provided trajectory memories. '
                  'If necessary evidence is absent, say it is not available. Return JSON with an answer string. '
                  '\nTask:\n' + case.metadata['task'] + '\nMemories:\n' + task['context']
                  + '\nQuestion:\n' + task['question'])
        task['answer'] = json.loads(llm.complete(prompt, json_mode=True, max_tokens=1000))['answer']
        with (root / 'answer_cache.jsonl').open('a') as stream:
            stream.write(json.dumps(task) + '\n')
        return task
    answered = parallel(tasks, answer)
    write_json(root / 'ama_ablation_answers.json', answered)
    grades = grade_batches(llm, answered)
    for row in answered:
        row['grade'] = grades[row['id']]
    write_json(root / 'ama_ablation.json', sorted(answered, key=lambda r: (r['question_index'], r['condition'])))
    print(json.dumps({'stage': 'ama_ablation', 'done': len(answered)}), flush=True)

    # Original context is byte-for-byte from the previous run. Source-session
    # variants are explicitly oracle diagnostics, never normal retrieval scores.
    retention_tasks = []
    for i, row in enumerate(permem_old):
        source = [item for item in pc.inputs if item.session_id == row['source_session']]
        fact_ids = ranked_fact_ids(permem, row['question'])
        user_ids = ranked_fact_ids(permem, row['question'], user_only=True)
        contexts = {'original_graph': row['retrieved_context'], 'ranked_facts_k10': text_for(permem, fact_ids),
                    'ranked_users_k10': text_for(permem, user_ids),
                    'oracle_source_session': '\n\n'.join(item.content for item in source),
                    'oracle_source_users': '\n\n'.join(item.content for item in source if '— user:' in item.content)}
        for name, context in contexts.items():
            retention_tasks.append({'id': f'permem-{i}-{name}', 'condition': name, 'fact_id': row['id'],
                                    'reference': row['reference'], 'context': context,
                                    'context_chars': len(context), 'oracle': name.startswith('oracle_')})
    def retain(task):
        prompt = ('Determine whether the supplied memory text clearly preserves the meaning of the fact. '
                  'Equivalent wording is acceptable. Do not use the fact itself as evidence. '
                  'Return JSON with supported (boolean), reason (brief string), and evidence_quote '
                  '(a short verbatim quote from Memory text, or an empty string if none). '
                  '\nFact:\n' + task['reference'] + '\nMemory text:\n' + task['context'])
        response = json.loads(llm.complete(prompt, json_mode=True, max_tokens=500))
        if not isinstance(response.get('supported'), bool):
            raise ValueError('Invalid support judgment')
        quote = response.get('evidence_quote', '')
        response['quote_is_verbatim'] = isinstance(quote, str) and (not quote or quote in task['context'])
        task['judge'] = response
        return task
    retained = parallel(retention_tasks, retain)
    write_json(root / 'permem_ablation.json', retained)
    summary = {'model': args.model, 'scope': 'frozen old graphs, local diagnostic; no gold labels used in normal retrieval',
               'ama_old_rejudge': {}, 'ama_new_conditions': {}, 'permem_conditions': {},
               'elapsed_seconds': time.monotonic() - started, 'api_calls': len(llm.calls)}
    for condition in ['bimem', 'no_memory']:
        rows = [r for r in old_answers if r['condition'] == condition]
        summary['ama_old_rejudge'][condition] = {'n': len(rows), 'old_correct': sum(r['previous_score'] for r in rows),
                                                'deepseek_correct': sum(r['rejudge']['correct'] for r in rows),
                                                'disagreements': sum(bool(r['previous_score']) != r['rejudge']['correct'] for r in rows)}
    for condition in sorted({r['condition'] for r in answered}):
        rows = [r for r in answered if r['condition'] == condition]
        summary['ama_new_conditions'][condition] = {'n': len(rows), 'correct': sum(r['grade']['correct'] for r in rows)}
    for condition in sorted({r['condition'] for r in retained}):
        rows = [r for r in retained if r['condition'] == condition]
        summary['permem_conditions'][condition] = {'n': len(rows), 'supported': sum(r['judge']['supported'] for r in rows),
                                                  'mean_context_chars': sum(r['context_chars'] for r in rows) / len(rows),
                                                  'nonverbatim_quotes': sum(not r['judge']['quote_is_verbatim'] for r in rows)}
    summary['usage'] = {key: sum((r.get('usage') or {}).get(key, 0) for r in llm.calls)
                        for key in ['prompt_tokens', 'completion_tokens', 'total_tokens']}
    write_json(root / 'summary.json', summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
