"""Reconcile the episode description with the actual tracks and review evidence.

No prescribed solver or vocabulary of actions. A missing track calls for evidence,
not an assumption that the hand is absent from the source or should be imputed.
"""
from pathlib import Path
import numpy as np
from .delivery import read, sha


def gaps(mask, offset):
    edges = np.flatnonzero(np.diff(np.r_[False, ~mask, False]))
    return [[int(a + offset), int(b + offset - 1)] for a, b in edges.reshape(-1, 2)]


def visual_samples(views, n, pending):
    """Read an agent's explicit claims. Never infer viewing from a render log.

    Input frame numbers are 1-based. Output indices agree with the rest of
    coverage (zero-based). Findings are declarations, not proof of perception.
    """
    source, primary = views.get('source_view'), views.get('primary_view')
    def valid(v):
        return isinstance(v, str) and bool(v.strip())
    names = views.get('views')
    if not isinstance(names, list) or not all(map(valid, names)):
        names = []
    source_ok = source in names and primary in names and source != primary
    if not source_ok:
        pending.append('identify source and primary reconstruction in views')
    rows = views.get('observations')
    if not isinstance(rows, list) or not rows:
        pending.append('missing explicit agent visual observations')
        rows = []
    by_view = {name:set() for name in names}
    notes, rechecked = [], set()
    for j, row in enumerate(rows):
        if not isinstance(row, dict):
            pending.append(f'invalid observation {j}')
            continue
        frames, cameras = row.get('frames'), row.get('views')
        if (not isinstance(frames, list) or not frames
                or not all(type(f) is int and 1 <= f <= n for f in frames)
                or not isinstance(cameras, list) or not cameras
                or not all(c in names for c in cameras)
                or not valid(row.get('finding'))
                or type(row.get('recheck', False)) is not bool):
            pending.append(f'incomplete or invalid visual observation {j}')
            continue
        frames = {f-1 for f in frames}
        for c in cameras:
            by_view[c].update(frames)
        if source_ok and any(c != source for c in cameras):
            notes.append((j, frames))
            if row.get('recheck'):
                rechecked.update(frames)
    if not source_ok:
        compared, alternate = set(), set()
    else:
        compared = by_view[primary] & by_view[source]
        alternate = set().union(*(v for c,v in by_view.items() if c not in (source, primary)))
    if not alternate:
        pending.append('no observed alternate reconstruction')
    return dict(observed={k:sorted(v) for k,v in by_view.items()},
                source_and_primary=sorted(compared), alternate=sorted(alternate),
                rechecked=sorted(rechecked), unspecified_legacy_ids='ids' in views and not rows), notes


def inspect(folder, scan, views):
    folder = Path(folder)
    task = read(folder / 'task.json')
    phases, pending, flags = [], [], set()
    episode = None
    if 'schema' in task or ('source' not in task and (folder/'quality.json').exists()):
        from .delivery import load
        episode = load(folder)
    with np.load(folder / 'motion.npz', allow_pickle=False) as data:
        n = len(data['t_ns'])
        if episode is not None:
            entities={k for k, o in episode.objects.items() if not o['static']}
            required=set(entities)
            intervals=[]
            for ph in episode.task['phases']:
                a,b=ph['start'],ph['end']
                events=[e for e in episode.task['interactions'] if e['start']<=b and e['end']>=a]
                targets=sorted({k for e in events for k in e['object_ids']})
                required.update(targets)
                intervals.append(dict(frames=[a,b],action=ph['description'],targets=targets,
                                      hands=sorted({e['hand'] for e in events if e['hand']})))
            if (episode.motion.get('hand_inference',np.array([-1]))==1).any():
                flags.add('inferred hand pose')
        else:
            entities = {k[:-5] for k in data.files if k.endswith('_show')}
            required = entities | {k for k, v in task['entities'].items() if v['role'] != 'support'}
            intervals=task['task']['phases']
        unchecked = sorted(required - set(scan.get('measured_objects', [])))
        if unchecked:
            pending.append('missing geometry for ' + ', '.join(unchecked))
        if n != scan.get('frames') or scan.get('midpoints', 0) < n - 1:
            pending.append('incomplete time or subframe coverage')
        evidence, notes = visual_samples(views, n, pending)
        ids = evidence['source_and_primary']
        if views.get('task_sha256') != sha(folder/'task.json'):
            pending.append('visual observations for current task required')
        if not {0,n-1} <= set(ids):
            pending.append('source and primary review at endpoints')
        # Programmatic coverage and agent judgements have different provenance.
        machine = dict(geometry_frames=scan.get('frames'), midpoints=scan.get('midpoints'),
                       rendered=views.get('rendered'), decoded=views.get('decoded'))
        mask = episode.motion['valid'] if episode else data['mask']
        order = episode.scene['human']['order'] if episode else 'RL'
        for p in intervals:
            a, b = p['frames'][0] - 1, p['frames'][1] - 1
            targets = p['targets'] if episode else [p['target'].split('.')[0]]
            sampled = sorted(i for i in ids if type(i) == int and a <= i <= b)
            if not sampled:
                pending.append(f'no visual evidence for phase {a + 1}–{b + 1}')
            missing = {s: gaps(mask[a:b+1, order.index(s)], a) for s in p['hands']}
            for key in targets:
                if key in entities:
                    use = episode.track(key)[1] if episode else data[key + '_show']
                    missing[key] = gaps(use[a:b+1], a)
            if any(missing.values()):
                flags.add('visibility')
            phases.append(dict(action=p['action'], target=targets if episode else targets[0], interval=[a,b],
                               missing_track=missing, inspected=sampled,
                               observations=[j for j,fs in notes if any(a<=i<=b for i in fs)]))
    if not phases:
        pending.append('no action coverage')
    if scan.get('support_alerts'):
        flags.add('support')
    for ev in scan.get('events', []):
        if ev['kind'] not in ('approach', 'possible_hold'):
            flags.add(ev['kind'])
    return dict(zero_based=True, task_sha256=sha(folder / 'task.json'), frames=n, phases=phases,
                visual=evidence, program=machine,
                measured=sorted(scan.get('measured_objects', [])), unmeasured=unchecked,
                risk_groups=sorted(flags), pending=pending)
