"""An optional project recorder. No model dispatch, planner, tool list or recipe dependency."""
import argparse,datetime as dt,hashlib,json,sys,platform,os,shutil,subprocess,time,uuid
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
def digest(f):
    with f.open('rb') as handle:return hashlib.file_digest(handle,'sha256').hexdigest()
def inventory(base):
    base=Path(base)
    if base.is_file():return {base.name:digest(base)}
    if not base.is_dir():raise FileNotFoundError(str(base))
    return {p.relative_to(base).as_posix():digest(p) for p in sorted(base.rglob('*')) if p.is_file() and not p.is_symlink() and '__pycache__' not in p.parts}
def write(f,data):
    f.parent.mkdir(exist_ok=True,parents=True)
    with f.open('x',encoding='utf8') as fd:json.dump(data,fd,ensure_ascii=False,indent=2)
def load(f):return json.loads(f.read_text(encoding='utf8'))
def event(work,kind,**info):
    now=dt.datetime.now(dt.timezone.utc)
    key=now.strftime('%Y%m%dT%H%M%S%f')+'_'+uuid.uuid4().hex[:6]
    write(work/'record'/(key+'.json'),dict(event=kind,utc=now.isoformat(),**info))
def archive(w,src):
    manifest=inventory(src)
    for name,h in manifest.items():
        dest=w/'archive'/h
        if not dest.is_file():
            dest.parent.mkdir(exist_ok=True)
            shutil.copyfile(src/name if src.is_dir() else src,dest)
        if digest(dest)!=h:raise ValueError('snapshot mismatch')
    return manifest
def start(w,src,aim,budget,limits=None,episode=None):
    w.mkdir(exist_ok=False,parents=True)
    for d in ('record','scratch','tools','evidence','candidates','archive'):(w/d).mkdir()
    env=dict(os=platform.platform(),python=sys.version,interpreter=sys.executable)
    write(w/'source.json',dict(path=str(src.resolve()),files=inventory(src),environment=env,
         goal=aim,limits=limits or {},episode=episode or {},resource_note=budget,recorder=digest(Path(__file__))))
    event(w,'start',source=digest(w/'source.json'))
def check(w,source=None):
    meta=load(w/'source.json')
    if inventory(Path(meta['path']) if source is None else Path(source))!=meta['files']:raise ValueError('input has changed')
    for f in (w/'record').glob('*.json'):
        a=load(f)
        if a['event']=='start' and digest(w/'source.json')!=a['source']:raise ValueError('source manifest modified')
        for k in ['snapshot','tools','evidence']:
            for h in a.get(k,{}).values():
                if digest(w/'archive'/h)!=h:raise ValueError('missing archived evidence')
    return meta
def run(w,cmd):
    # Only launch the explicit argv of a trusted local caller. No eval and no downloaded commands.
    if not cmd:raise ValueError('supply an explicit command after --')
    from .budget import status
    limits=status(w)
    if limits['stop_search']:
        print(json.dumps(limits));return 75
    timeout=None if limits['remaining_s'] is None else max(.01,limits['remaining_s']-limits['reserve_s'])
    start=time.monotonic();log=w/'record'/(uuid.uuid4().hex+'.log')
    snap=archive(w,w/'tools');rc=-1
    # Python invoked on JOB/tools/program.py starts with that script's
    # directory. Expose the running kit without requiring a global install.
    env=dict(os.environ,EGO_WORK=str(w.resolve()),EGO_SOURCE=load(w/'source.json')['path'],
             EGO_STUDIO_ROOT=str(ROOT))
    env['PYTHONPATH']=os.pathsep.join(filter(None,(str(ROOT),env.get('PYTHONPATH'))))
    try:
        with log.open('xb') as output:
            try:rc=subprocess.run(cmd,env=env,stdout=output,stderr=subprocess.STDOUT,timeout=timeout).returncode
            except subprocess.TimeoutExpired:rc=124
    finally:
        event(w,'execution',command=cmd,cwd=str(Path.cwd()),tools=snap,log=log.name,log_sha=digest(log),
              status=rc,elapsed_s=time.monotonic()-start)
    if rc:print(log.read_text(encoding='utf8',errors='replace')[-1700:])
    return rc
def note(w,why,paths):
    event(w,'decision',reason=why,tools=archive(w,w/'tools'),evidence=archive(w,w/'evidence'),
          other=[dict(path=str(x),files=inventory(x)) for x in paths])
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    verbs=ap.add_subparsers(dest='op',required=True)
    def verb(name):
        x=verbs.add_parser(name);x.add_argument('work',type=Path);return x
    a=verb('open');a.add_argument('source',type=Path);a.add_argument('--goal',required=True);a.add_argument('--budget',default='development, report actual use')
    a.add_argument('--viewpoint',help='Optional source description, e.g. egocentric or exocentric')
    a.add_argument('--camera-motion',help='Initial hypothesis only. Confirm using background tracks.')
    a.add_argument('--representation',help='One requested final motion format, e.g. MANO, BLENDER or SMPL-X')
    a.add_argument('--seconds',type=int,help='explicit runtime limit, optional in development');a.add_argument('--reserve',type=int,default=180)
    a.add_argument('--tokens',type=int);a.add_argument('--images',type=int)
    a=verb('run');a.add_argument('cmd',nargs=argparse.REMAINDER)
    a=verb('note');a.add_argument('why');a.add_argument('paths',type=Path,nargs='*')
    a=verb('audit');a.add_argument('folder',type=Path)
    a=verb('seal');a.add_argument('folder',type=Path);a.add_argument('--decision',required=True)
    a=verb('pack');a.add_argument('folder',type=Path);a.add_argument('dest',type=Path)
    a.add_argument('--use',required=True,help='intended use of this reviewed delivery')
    a=verb('verify')
    a.add_argument('--source',type=Path,help='verify a relocated source against the original manifest without rewriting it')
    verb('status')
    a=verb('usage');a.add_argument('--tokens',type=int);a.add_argument('--images',type=int,default=0)
    a.add_argument('--outcome',choices=['adequate','blocked','unidentifiable','flat','progress'])
    a=verbs.add_parser('inspect',help='read a delivery, optionally compare saved Blender meshes')
    a.add_argument('folder',type=Path);a.add_argument('--frame',type=int)
    a.add_argument('--blend',action='store_true',help='reopen with Blender, all frames and edit test')
    a=verbs.add_parser('normalize',help='copy a supported legacy episode into a new verified layout')
    a.add_argument('folder',type=Path);a.add_argument('dest',type=Path)
    a=verbs.add_parser('tools',help='discover optional local Python functions without importing them')
    a.add_argument('query',nargs='?',default='')
    a.add_argument('--guide',action='store_true',help='optional short example, limits and Skill reference for a symptom')
    a=verbs.add_parser('api',help='read kit or local Python signatures without executing the module')
    a.add_argument('targets',nargs='+',help='module[.Class.method] or path.py[:function]')
    a.add_argument('--source',action='store_true',help='show only the selected definition(s)')
    a=verbs.add_parser('brief',help='read-only phase and review gap index, no render or approval')
    a.add_argument('folder',type=Path)
    a.add_argument('--job',type=Path,help='use working evidence instead of an attached review')
    verbs.add_parser('doctor',help='check the current interpreter and optional resources')
    args=ap.parse_args()
    if args.op=='api':
        from ._api import show
        try:print(show(args.targets,source=args.source))
        except (ValueError,OSError,SyntaxError) as exc:ap.error(str(exc))
        return
    if args.op=='brief':
        from .brief import describe
        print(json.dumps(describe(args.folder,args.job),ensure_ascii=False,separators=(',',':')))
        return
    if args.op in ('doctor','tools'):
        from .environment import doctor,discover,guide
        data=doctor() if args.op=='doctor' else (guide if args.guide else discover)(args.query)
        print(json.dumps(data,ensure_ascii=False,indent=2))
        return
    if args.op=='normalize':
        from .episode_audit import normalize
        print(normalize(args.folder,args.dest))
        return
    if args.op=='inspect':
        from .delivery import load as read_episode
        from .bundle import _review_details
        ep=read_episode(args.folder)
        data=dict(ep.validate(),object_ids=list(ep.objects),schema=ep.scene['schema'],adapted=ep.legacy,
                  title=ep.task['title'],representation=ep.scene['representation'],structural_only=True,
                  review=_review_details(args.folder,ep)[0])
        if args.frame is not None:data['sample']=ep.sample(args.frame)
        if args.blend:
            from .episode_audit import audit_episode
            data['blender']=audit_episode(args.folder.resolve())
        print(json.dumps(data,ensure_ascii=False,indent=2))
        return
    w=args.work.resolve()
    if args.op=='open':
        if args.reserve<0 or (args.seconds is not None and args.reserve>=args.seconds):ap.error('require 0 <= reserve < seconds')
        start(w,args.source,args.goal,args.budget,dict(seconds=args.seconds,reserve=args.reserve,tokens=args.tokens,images=args.images),
              {k:getattr(args,k) for k in ('viewpoint','camera_motion','representation') if getattr(args,k)})
    elif args.op in ('status','usage'):
        if args.op=='usage':
            if args.images<0 or (args.tokens is not None and args.tokens<0):ap.error('negative usage')
            event(w,'usage',tokens=args.tokens,images=args.images,outcome=args.outcome)
        from .budget import status
        print(json.dumps(status(w)))
    elif args.op=='run':return run(w,args.cmd[1:] if args.cmd[:1]==['--'] else args.cmd)
    elif args.op=='note':note(w,args.why,args.paths)
    elif args.op=='pack':
        from .bundle import pack
        check(w)
        summary=pack(w,args.folder.resolve(),args.dest,args.use)
        print(json.dumps(dict(file=str(args.dest),sha256=digest(args.dest),review=summary),ensure_ascii=False))
    elif args.op=='verify':
        check(w,args.source)
        for f in (w/'record').glob('*.json'):
            data=load(f)
            if data['event']=='execution' and digest(w/'record'/data['log'])!=data['log_sha']:
                raise ValueError('execution log changed')
            if data['event']=='seal' and inventory(w/'delivery')!=data['files']:
                raise ValueError('sealed files changed')
        print('verified',w)
    else:
        from .audit import audit
        check(w);report=audit(args.folder.resolve(),w)
        # New episodes use an independent mesh pass. Migration previews are
        # read-only; generate evidence after normalizing their manifests.
        evidence=w/'evidence/global.json'
        measurement_error=None
        if report.get('schema') and not report.get('adapted'):
            from .measurement import reconcile
            try:
                report['measurement']=reconcile(w,args.folder.resolve())
            except ValueError as exc:
                measurement_error=str(exc)
        elif not evidence.exists() and not report.get('adapted'):
            from .quality import measure,report as quality_report
            import tempfile
            with tempfile.TemporaryDirectory() as tmp:
                measure(args.folder.resolve(),Path(tmp))
                write(evidence,quality_report(args.folder.resolve(),Path(tmp)))
        from .gate import judgement
        report['quality']=judgement(w,args.folder)
        if measurement_error:
            report['quality']['status']='repair_required'
            report['quality']['issues'].append(measurement_error)
        if args.op=='seal':
            if report['quality']['status']!='reviewed':
                event(w,'repair_required',candidate=str(args.folder),audit=report)
                print(json.dumps(report,ensure_ascii=False))
                return 2
            if (w/'delivery').exists():raise FileExistsError('use a new working copy')
            shutil.copytree(args.folder,w/'delivery')
            write(w/'quality.json',report)
            event(w,'seal',files=inventory(w/'delivery'),decision=args.decision,audit=report,tools=archive(w,w/'tools'),evidence=archive(w,w/'evidence'))
        print(json.dumps(report,ensure_ascii=False))
if __name__=='__main__':sys.exit(main())
