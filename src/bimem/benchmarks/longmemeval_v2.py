"""Text trajectory adapter for pinned official LongMemEval-V2 data."""
import difflib
import json
from collections import Counter
from pathlib import Path

DATA_REVISION = 'f152293e235517d504809563c833d7190b8c713b'
CODE_REVISION = '2cc8c540bdb87fe6761629b585e727e1c4704520'
TEXT_TYPES = ('static-environment', 'dynamic-environment', 'procedure',
              'static-environment-abs', 'dynamic-environment-abs', 'procedure-abs')


def select_questions(root, per_type=2):
    """Select in published order by public domain/type, never by gold answer."""
    counts, selected = Counter(), []
    with (Path(root) / 'questions.jsonl').open() as stream:
        for line in stream:
            row = json.loads(line)
            key = (row['domain'], row['question_type'])
            if row.get('image') or key[1] not in TEXT_TYPES or counts[key] >= per_type:
                continue
            counts[key] += 1
            selected.append(row)
    if any(counts[(domain, kind)] != per_type for domain in ('web', 'enterprise') for kind in TEXT_TYPES):
        raise ValueError('Insufficient text questions for the declared stratification')
    return selected


def load_selected_trajectories(path, ids):
    found = {}
    with Path(path).open() as stream:
        for line in stream:
            row = json.loads(line)
            if row['id'] in ids:
                if row['id'] in found:
                    raise ValueError('Duplicate source trajectory')
                found[row['id']] = row
    if set(found) != set(ids):
        raise ValueError('Missing haystack trajectories')
    return found


def trajectory_text(trajectory):
    """All text fields, with reversible unified diffs for successive ATs.

    This removes repeated observations, not states. Screenshots are excluded.
    Every action, thought and changed AT line remains in source order. LLM notes
    subsequently compress this text and are explicitly a lossy adapter.
    """
    parts = [json.dumps({k: v for k, v in trajectory.items() if k != 'states'}, ensure_ascii=False)]
    previous = []
    for state in trajectory['states']:
        header = {k: v for k, v in state.items() if k not in ('accessibility_tree', 'screenshot')}
        parts.append('\nSTATE ' + json.dumps(header, ensure_ascii=False))
        tree = state.get('accessibility_tree') or ''
        lines = tree.splitlines(keepends=True)
        if lines and not lines[-1].endswith('\n'):
            lines[-1] += '\n'
        if not previous:
            parts.append('INITIAL ACCESSIBILITY TREE:\n' + ''.join(lines))
        elif lines == previous:
            parts.append('ACCESSIBILITY TREE UNCHANGED')
        else:
            parts.append('ACCESSIBILITY TREE DIFF AGAINST PREVIOUS STATE:\n' + ''.join(
                difflib.unified_diff(previous, lines, fromfile='previous', tofile='current', n=2)))
        previous = lines
    return '\n'.join(parts)


def text_chunks(text, max_chars=120000):
    if max_chars < 1:
        raise ValueError('Chunk size must be positive')
    # Partition without overlap or dropped characters. Boundaries may cross a
    # line: each prompt explicitly identifies its position in the same stream.
    return [text[i:i + max_chars] for i in range(0, len(text), max_chars)] or ['']
