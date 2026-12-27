"""Read the proposed delivery only. No dependency on a segmentation, recipe or solver."""
from pathlib import Path
import os,sys,subprocess,tempfile,json
import numpy as np
from ego3r.task import BLENDER, binding, read
def audit(folder,work):
    task=read(folder/'task.json')
    if 'schema' in task or ('source' not in task and (folder/'quality.json').is_file()):
        from .episode_audit import audit_episode
        return audit_episode(folder,work)
    requested=read(work/'source.json').get('episode',{}).get('representation')
    scene=read(folder/'scene.json') if (folder/'scene.json').is_file() else {}
    mode=scene.get('representation')
    if requested and requested!=mode:raise ValueError('requested motion and delivered representation differ')
    assert binding(folder)==task['source'],'stale file binding'
    with np.load(folder/'motion.npz',allow_pickle=False) as m:
        n=len(m['t_ns'])
        assert n>1 and m['t_ns'].dtype==np.int64 and np.all(np.diff(m['t_ns'])>0)
        assert m['mask'].shape==(n,2) and m['mask'].dtype==np.bool_ and m['mask'].any()
        assert m['C'].shape==(n,4,4) and m['K'].shape==(n,3,3)
        assert np.isfinite(m['C']).all() and np.isfinite(m['K']).all() and (m['K'][:,0,0]>0).all()
        assert np.isfinite(m['V'][m['mask']]).all() and np.isfinite(m['J'][m['mask']]).all()
        if mode=='MANO':
            for k,tail in [('mano_rotmat',(16,3,3)),('mano_transl',(3,)),('mano_betas',(10,)),('valid',())]:
                if k not in m or m[k].shape!=(n,2)+tail:raise ValueError('bad MANO stream '+k)
            use=m['valid']
            if use.dtype!=np.bool_ or np.any(m['mask'] & ~use):raise ValueError('invalid visible MANO sample')
            for k in ['mano_rotmat','mano_transl','mano_betas']:
                if not np.isfinite(m[k][use]).all():raise ValueError('invalid MANO '+k)
            rot=m['mano_rotmat'][use]
            if not np.allclose(rot.swapaxes(-1,-2)@rot,np.eye(3),atol=1.e-4) or not np.allclose(np.linalg.det(rot),1,atol=1.e-4):
                raise ValueError('improper MANO rotations')
        streams=[s[:-2] for s in m.files if s.endswith('_T') and s[:-2]+'_show' in m]
        assert streams
        for key in streams:
            valid=m[key+'_show'];r=m[key+'_R']
            assert valid.shape==(n,) and valid.dtype==np.bool_ and valid.any()
            assert np.isfinite(m[key+'_T'][valid]).all() and np.allclose(np.linalg.det(r[valid]),1,atol=1e-4)
            assert np.allclose(r[valid].transpose(0,2,1)@r[valid],np.eye(3),atol=1e-4)
        src=Path(read(work/'source.json')['path'])
        if src.is_dir() and (src/'base.npz').exists():
            with np.load(src/'base.npz') as b:assert np.array_equal(b['t'],m['t_ns']),'source clock mismatch'
    with tempfile.TemporaryDirectory() as temp:
        dest=Path(temp)/'report.json'
        q=subprocess.run([BLENDER,'-b','--factory-startup','-Y','-t','2','--python-exit-code','16','--python',str(Path(__file__).with_name('verify_blend.py')),'--',str(folder),str(dest)],
            env={**os.environ,'PYTHONPATH':''},stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        if q.returncode:raise ValueError(q.stdout.decode('utf8','replace')[-1500:])
        result=read(dest)
    assert binding(folder)==task['source']
    result.update(goal=task.get('goal',{}).get('verdict','unscored'),structural_only=True)
    return result
