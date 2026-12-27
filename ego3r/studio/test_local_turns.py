import unittest
from pathlib import Path
import numpy as np

from .environment import discover,guide
from .review import local_turns,screen,triage


def z(deg):
    c,s=np.cos(np.deg2rad(deg)),np.sin(np.deg2rad(deg))
    return [[c,-s,0],[s,c,0],[0,0,1]]


class Turns(unittest.TestCase):
    def test_time_and_validity(self):
        R=np.tile(np.eye(3),(5,2,1,1))
        t=np.array([0,10,30,40,70])*10**6
        R[1,0]=z(180)
        R[2:,0]=z(178)
        R[2,1]=np.nan
        expected=[[np.nan,np.nan],[18000,0],[100,np.nan],[0,np.nan],[0,0]]
        np.testing.assert_allclose(local_turns(R,t),expected,atol=1e-10)
        ok=np.ones((5,2),bool)
        ok[1,0]=False
        self.assertTrue(np.isnan(local_turns(R,t,ok)[:3,0]).all())
        self.assertTrue(np.isnan(local_turns(R,t,ok[:,0])[2]).all())
        with self.assertRaises(ValueError):local_turns(R,t[::-1])

    def test_root_excluded_and_hidden(self):
        n=13
        rot=np.tile(np.eye(3),(n,2,16,1,1))
        rot[5:,0,0]=z(90)
        rot[6:,1,8]=z(25)
        valid=np.ones((n,2),bool)
        m=dict(t_ns=np.arange(n)*40000000,mask=valid.copy(),valid=valid,
               C=np.tile(np.eye(4),(n,1,1)),mano_rotmat=rot)
        r=screen(m)
        event,=[e for e in r['events'] if e['kind']=='finger_turn']
        self.assertEqual((event['side'],event['finger'],event['inspect'],event['peak']),('L','little',6,625.))
        self.assertIn(6,triage(r,3))
        self.assertFalse(screen(m,finger_alert_deg_s=650)['events'])
        for key in ('mask','valid'):
            m[key][5,1]=False
            q=screen(m)
            self.assertEqual(q['coverage']['L']['fingers']['intervals'],n-3)
            self.assertFalse(any(e['kind']=='finger_turn' for e in q['events']))
            m[key][5,1]=True
        del m['mano_rotmat']
        self.assertIsNone(screen(m)['coverage']['L']['fingers'])


class Guides(unittest.TestCase):
    def test_examples_and_references(self):
        root=Path(__file__).resolve().parents[2]
        modules={row['module'] for row in discover()}
        for topic in guide()['topics']:
            row=next(r for r in guide(topic)['guides'] if r['topic']==topic)
            self.assertTrue(set(row['modules'])<=modules)
            compile(row['example'],topic,'exec')
            ref,section=row['see'].split('#')
            self.assertIn('## '+section.capitalize(),(root/ref).read_text(encoding='utf8').splitlines())

    def test_lookup_and_fallback(self):
        for query,target in [('joint jitter','review'),('手指自交','wrist_fit'),('光流','planar'),
                             ('手腕拟合','wrist_fit'),('按钮行程','plunger')]:
            self.assertTrue(any(target in g['modules'] for g in guide(query)['guides']))
            self.assertIn(target,{row['module'] for row in discover(query)})
        self.assertEqual(guide('contact_surface_UNLISTED')['tools'],[])
        self.assertIn('bundle',{r['module'] for r in guide('bundle')['tools']})
