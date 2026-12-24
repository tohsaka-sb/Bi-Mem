"""Normalize official data without putting evaluation labels into memory input."""
import hashlib
import json
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path


@dataclass
class MemoryInput:
    source_id: str
    content: str
    timestamp: str
    session_id: int


@dataclass
class BenchmarkCase:
    benchmark: str
    case_id: str
    inputs: list
    checks: list
    metadata: dict = field(default_factory=dict)


def fingerprint(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def ordinal_time(index):
    # Neither source supplies real per-message dates. Preserve source order and
    # label this synthetic basis; never mistake ingestion wall time for event time.
    return (datetime(2000, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=index)).isoformat()


def load_ama(path, case_id='0', max_checks=20):
    with Path(path).open(encoding='utf-8') as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    row = next((r for r in rows if str(r['episode_id']) == str(case_id)), None)
    if row is None:
        raise ValueError(f'AMA episode not found: {case_id}')
    inputs = []
    for index, turn in enumerate(row['trajectory']):
        inputs.append(MemoryInput(
            source_id=f"{case_id}:step:{turn['turn_idx']}", session_id=index,
            timestamp=ordinal_time(index),
            content=f"Step {turn['turn_idx']}\nAction: {json.dumps(turn['action'], ensure_ascii=False)}"
                    f"\nObservation: {json.dumps(turn['observation'], ensure_ascii=False)}",
        ))
    checks = [{'id': str(q.get('question_uuid', i)), 'question': q['question'],
               'reference': q['answer'], 'type': q.get('type'), 'kind': 'qa'}
              for i, q in enumerate(row['qa_pairs'][:max_checks])]
    return BenchmarkCase('ama', str(case_id), inputs, checks, {
        'source_url': 'https://huggingface.co/datasets/AMA-bench/AMA-bench',
        'source_sha256': fingerprint(path), 'source_episodes': len(rows),
        'scope': 'complete_episode', 'time_basis': 'synthetic_source_order',
        'task': row['task'], 'task_type': row['task_type'], 'domain': row['domain'],
        'reported_source_tokens': row['total_tokens'],
    })


def load_permem(path, case_id=None, max_sessions=12, max_checks=20):
    with zipfile.ZipFile(path) as archive:
        sessions = []
        for name in archive.namelist():
            if name.endswith('.json') and not name.startswith('__MACOSX'):
                row = json.loads(archive.read(name))
                if 'uuid' in row and 'session_id' in row and 'dialogue' in row:
                    sessions.append(row)
    users = sorted({row['uuid'] for row in sessions})
    case_id = case_id or users[0]
    full = sorted((row for row in sessions if row['uuid'] == case_id), key=lambda r: r['session_id'])
    if not full:
        raise ValueError(f'PerMem user not found: {case_id}')
    selected = full[:max_sessions] if max_sessions else full
    project_ends = {}
    for session in full:
        key = (session.get('domain'), session.get('project_id'))
        project_ends[key] = max(project_ends.get(key, 0), session['session_id'])
    inputs = []
    for session in selected:
        for i, message in enumerate(session['dialogue']):
            # Only source dialogue enters the system. No gt_memory, skeleton,
            # memory_required, event_description, or persona annotation is copied.
            inputs.append(MemoryInput(
                source_id=f"{case_id}:session:{session['session_id']}:message:{i}",
                session_id=session['session_id'], timestamp=ordinal_time(len(inputs)),
                content=f"Session {session['session_id']} — {message['role']}: {message['content']}",
            ))
    final_session = selected[-1]['session_id']
    checks = []
    for session in selected:
        for index, item in enumerate(session.get('gt_memory', [])):
            if item.get('type') == 'user_profile':
                valid_through = full[-1]['session_id']
            elif item.get('type') == 'ongoing_state':
                valid_through = project_ends[(session.get('domain'), session.get('project_id'))]
            else:
                continue
            if valid_through < final_session:
                continue
            checks.append({'id': f"s{session['session_id']}:gt{index}", 'kind': 'retention',
                           'reference': item['fact'], 'question': item['fact'],
                           'type': item['type'], 'source_session': session['session_id'],
                           'valid_through_session': valid_through})
    return BenchmarkCase('permem', case_id, inputs, checks[:max_checks], {
        'source_url': 'https://github.com/yeonjun-in/PerMemBench',
        'source_sha256': fingerprint(path), 'source_users': len(users),
        'scope': 'session_prefix' if len(selected) < len(full) else 'complete_user',
        'time_basis': 'synthetic_source_order', 'selected_sessions': len(selected),
        'total_sessions': len(full), 'final_session': final_session,
        'metric': 'final_snapshot_retention_at_k',
        'check_sampling': 'first eligible annotations in source session order',
        'eligible_checks': len(checks),
    })
