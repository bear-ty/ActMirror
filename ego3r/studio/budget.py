"""Optional resource accounting. Protect time for a last verified delivery.
Time covers the recorder's workspace, not jobs submitted by another scheduler.
"""
from pathlib import Path
import datetime,json
def read(p):return json.loads(p.read_text(encoding='utf8'))
def status(w,now=None):
    meta=read(w/'source.json');limit=meta.get('limits',{})
    now=now or datetime.datetime.now(datetime.timezone.utc)
    records=[read(f) for f in sorted((w/'record').glob('*.json'))]
    first=next(x for x in records if x['event']=='start')
    elapsed=max(0,(now-datetime.datetime.fromisoformat(first['utc'])).total_seconds())
    hard=limit.get('seconds');left=None if not hard else round(hard-elapsed,2)
    usage=[e for e in records if e['event']=='usage']
    tok=sum(x['tokens'] for x in usage if x.get('tokens') is not None) if any(x.get('tokens') is not None for x in usage) else None
    images=sum(x.get('images',0) for x in usage);decisions=len([x for x in records if x['event']=='decision'])
    reserve=limit.get('reserve',0);why=[]
    if left is not None and left<=reserve:why.append('reserve_for_delivery')
    if tok is not None and limit.get('tokens') and tok>=limit['tokens']:why.append('reported_token_limit')
    if limit.get('images') and images>=limit['images']:why.append('reported_image_limit')
    signals=[x.get('outcome') for x in usage if x.get('outcome')]
    if signals and signals[-1] in ('adequate','unidentifiable','blocked'):why.append(signals[-1])
    # Repeated failure of one approach calls for a different hypothesis, not a stop.
    rethink=signals[-2:]==['flat','flat']
    return dict(elapsed_s=round(elapsed,2),remaining_s=left,reserve_s=reserve,reported_tokens=tok,reported_images=images,
        decisions=decisions,stop_search=why,reconsider_strategy=rethink,command_time_s=round(sum(x.get('elapsed_s',0) for x in records),2))
