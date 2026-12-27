"""Synthetic interfaces only: no old scenes, expert weights or Blender required."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

from .delivery import load, mano_episode, save, pose_fields, read, sha, _dump
from .legacy_episode import adapt
from .relative import relative_track
from .coverage import inspect
from .episode_audit import audit_episode


class EpisodeTests(unittest.TestCase):
    def test_camera_world_and_reserved_object_frames(self):
        e=self.ep
        C=e.motion["C"]
        C[:,:3,:3]=[[0,-1,0],[1,0,0],[0,0,1]]
        C[:,0,3]=np.arange(len(C))+.02
        w,ok=e.track("slide",relative_to="world")
        cam,live=e.track("slide",relative_to="camera")
        np.testing.assert_array_equal(ok,live)
        np.testing.assert_allclose(C[live]@cam[live],w[live])
        self.assertTrue(np.isnan(cam[-1]).all())
        self.assertIsNone(e.pose("slide",4,relative_to="camera"))
        e.scene["objects"].append(dict(e.objects["body"],id="camera"))
        a,_=e.track("table",relative_to=("object","camera"))
        b,_=e.track("table",relative_to="body")
        np.testing.assert_allclose(a,b)
        self.assertFalse(np.allclose(a,e.track("table",relative_to="camera")[0]))

    def test_goal_check_status_rejects_contradictory_and_missing_results(self):
        from .delivery import goal_check_status
        for row in (dict(verdict='pass'), dict(passed=True), dict(status='pass', passed=True)):
            self.assertEqual(goal_check_status(row), 'pass')
        for row in (dict(passed=False), dict(verdict='fail',passed=True), dict(status='pass',passed=False)):
            self.assertEqual(goal_check_status(row), 'fail')
        for row in ({}, None, dict(passed=1), dict(passed="true"), dict(verdict='unknown',passed=True)):
            self.assertEqual(goal_check_status(row), 'unknown')

    def test_authored_wrist_still_checks_task(self):
        e = self.ep
        m = e.motion
        m["palm_valid"] = m["valid"].copy()
        m["palm_world"] = np.tile(np.eye(4), (e.n, 2, 1, 1))
        m["palm_world"][:,:,:3,3] = m["J"][:,:,0]
        e.validate()
        self.assertTrue(e.wrist_track("R")["valid"].any())
        e.task["phases"][0]["start"] = 2
        with self.assertRaisesRegex(ValueError, "phase gap"):
            e.validate()

    def test_rigid_pairs(self):
        e=self.ep
        e.scene["pair_traces"]=[dict(source="body",targets=["slide","table"],gap_mm="g",points_m="p")]
        m=e.motion
        m["p"]=np.zeros((4,2,2,3))
        m["g"]=np.full((4,2),3.)
        m["p"][:,:,1,0]=.003
        with self.assertRaisesRegex(ValueError,"without pose"):
            e.validate()
        m["p"][-1,0]=np.nan
        m["g"][-1,0]=np.nan
        e.validate()
        self.assertEqual(len(e.sample(1)["pair_samples"]),2)
        self.assertEqual(list(e.pair_samples(4))[0]["target"],"table")
        self.assertEqual(list(e.pair_samples(1,max_mm=2.9)),[])
        m["g"][0,1]=30
        with self.assertRaisesRegex(ValueError,"inconsistent surface"):
            e.validate()

    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.source=self.root/"video"
        self.source.write_bytes(b"synthetic source")
        n=4
        def eye(*shape):
            return np.broadcast_to(np.eye(3),shape+(3,3)).copy()
        arr=dict(t_ns=np.arange(n,dtype=np.int64)*40000000,source_wh=np.array([600,400]),
                 hands=np.array(["L","R"]),valid=np.ones((n,2),bool),
                 C=np.tile(np.eye(4),(n,1,1)),K=eye(n),
                 J=np.zeros((n,2,21,3)),V=np.zeros((n,2,778,3)),
                 faces=np.zeros((2,1538,3),int),mano_rotmat=eye(n,2,16),
                 mano_transl=np.zeros((n,2,3)),mano_betas=np.zeros((n,2,10)),
                 shell_R=eye(n),shell_T=np.zeros((n,3)),driver_R=eye(n),
                 driver_T=np.zeros((n,3)),driver_ok=np.array([True,True,True,False]),
                 desk_R=np.eye(3),desk_T=np.array([0,0,-.2]),
                 extension=np.arange(5))
        arr["shell_T"][:,1]=.2
        arr["driver_T"][-1]=999
        arr["J"][:,0,0,0]=1
        mask=np.zeros((n,2,1),bool)
        mask[2,0,0]=True
        arr.update(use=mask,skin_vertex=np.zeros(mask.shape,int),skin_surface_m=np.zeros(mask.shape+(3,)),
                   skin_part=np.full(mask.shape,"grip"),skin_gap_mm=np.zeros(mask.shape))
        self.ep=mano_episode(source=self.source,scale="assumed",coordinates="world Z up",motion=arr,fps=25,
             objects=[dict(id="body",root="Unit",pose=pose_fields("shell")),
                      dict(id="slide",parent="body",pose=pose_fields("driver","driver_ok")),
                      dict(id="table",static=True,pose=pose_fields("desk"))],
             task=dict(title="Handle",description="Pull a slider",phases=[
                       dict(start=1,end=2,description="reach"),dict(start=3,end=4,description="pull")],
                       interactions=[dict(hand="L",object_ids=["slide"],start=2,end=3,description="grip")]),
             contacts=[dict(prefix="skin",active="use",regions=["finger"],object_id="slide")])
        self.dest=self.root/"episode"

    def write(self):
        save(self.dest,self.ep,blend=self.source,preview=self.source)

    def test_staging_is_sibling_and_failure_leaves_no_partial_episode(self):
        parent = self.root / "selected"
        target = parent / "candidate"
        def fail(stage, **kwargs):
            self.assertEqual(stage.parent, parent)
            self.assertFalse(target.exists())
            raise ValueError("failed validation")
        with patch("ego3r.studio.delivery.load", side_effect=fail):
            with self.assertRaisesRegex(ValueError, "failed validation"):
                save(target,self.ep,blend=self.source,preview=self.source)
        self.assertEqual(list(parent.iterdir()), [])
        save(target,self.ep,blend=self.source,preview=self.source)
        self.assertEqual(list(parent.iterdir()), [target])
        with self.assertRaises(FileExistsError):
            save(target,self.ep,blend=self.source,preview=self.source)

    def test_free_mesh_and_provenance(self):
        from .delivery import blender_episode
        m={k:v for k,v in self.ep.motion.items() if not k.startswith("mano_")}
        m["V"]=m["V"][:,:,:14]
        m.pop("faces")
        m["detector_score"]=np.full((4,2),.6)
        m["detector_score"][0,1]=np.nan
        native=blender_episode(source=self.source,motion=m,objects=list(self.ep.objects.values()),
                    fps=25,coordinates="world",scale="unit",task=self.ep.task,
                    contacts=self.ep.scene["contacts"])
        self.assertEqual(native.scene["human"]["skin_vertices"],14)
        self.assertEqual(native.hand("L",1)["observations"],{})
        self.assertEqual(native.hand("L",1)["scores"],{"detector":.6})
        self.assertIsNone(native.hand("R",1)["scores"]["detector"])
        self.assertNotIn("mano_rotmat",native.hand("R",1))
        self.assertEqual(next(native.contacts())["channel"],"skin")
        native.motion.pop("V")
        with self.assertRaises(ValueError):
            native.validate()

    def test_support_footprint(self):
        from .support import footprint_margin
        try:
            import scipy
        except ImportError:
            self.skipTest("SciPy unavailable")
        x=[[0,0,3],[0,4,3],[4,4,3],[4,0,3]]
        self.assertEqual(footprint_margin(x,[2,2,12]),2)
        self.assertEqual(footprint_margin(x,[2,6,12]),-2)
        self.assertIsNone(footprint_margin(x[:2],[1,1,3]))

    def test_write_read(self):
        self.write()
        a=load(self.dest)
        self.assertEqual(a.frame_at(40000000),2)
        self.assertEqual(a.phase_at(3)["description"],"pull")
        self.assertEqual(a.sample(3)["contacts"][0]["hand"],"L")
        self.assertEqual(a.hand("L",3)["inference_flag"],None)
        self.assertEqual(a.pose("slide",3)[1,3],0)
        self.assertEqual(a.pose("slide",3,relative_to="body")[1,3],-.2)
        self.assertEqual(a.pose("table",2)[2,3],-.2)
        self.assertIsNone(a.pose("slide",4))
        self.assertTrue(np.isnan(a.track("slide")[0][-1]).all())
        np.testing.assert_array_equal(a.motion["extension"],np.arange(5))
        for bad in (0,-1,5,2.2,True):
            with self.assertRaises(IndexError):a.sample(bad)
        with self.assertRaises(IndexError):a.frame_at(200000000)
        with self.assertRaises(FileExistsError):self.write()

    def test_solver_view_is_detached(self):
        view=self.ep.solver_view()
        pos,_,ok=relative_track(view,"body","slide")
        self.assertFalse(ok[-1])
        np.testing.assert_allclose(pos[:3,1],-.2)
        self.assertEqual(view["J"][0,1,0,0],1)
        view["body_T"][:]=4
        self.assertEqual(self.ep.pose("body",1)[1,3],.2)

    def test_wrong_video_rejected_without_blender(self):
        self.write()
        _dump(self.root/"source.json",dict(path=str(self.source),files={"video":"not this input"}))
        with patch("ego3r.studio.episode_audit.run_blender") as call:
            with self.assertRaisesRegex(ValueError,"input RGB"):audit_episode(self.dest,self.root)
            call.assert_not_called()

    def test_visual_observations_separate_from_machine_coverage(self):
        self.write()
        scan = dict(frames=4,midpoints=3,measured_objects=["body","slide"])
        views = dict(frames=4,views=["clip","head","side"],
                     task_sha256=sha(self.dest/"task.json"),source_view="clip",primary_view="head",
                     ids=list(range(4)),rendered={"head":4},decoded={"preview":4})
        def check():
            return inspect(self.dest, scan, views)
        self.assertTrue(check()["pending"])
        self.assertFalse(any(p["inspected"] for p in check()["phases"]))
        views["observations"] = [
            dict(frames=[1],views=["clip","head","side"],finding="approach"),
            dict(frames=[4],views=["clip"],finding="end state")]
        result=check()
        self.assertEqual(result["visual"]["source_and_primary"],[0])
        self.assertFalse(result["phases"][1]["inspected"])
        views["observations"].append(dict(frames=[4],views=["head"],finding="open after edit",recheck=True))
        result=check()
        self.assertEqual(result["pending"],[])
        self.assertEqual(result["visual"]["rechecked"],[3])
        self.assertEqual(result["phases"][1]["observations"],[2])
        views["observations"][0]["views"]=["clip","head"]
        self.assertTrue(check()["pending"])
        views["observations"][0]["views"].append("side")
        for key,value in [("frames",[True]),("frames",[0,1]),("finding"," "),("views",["3rd"])]:
            row=views["observations"][0]
            old=row[key]
            row[key]=value
            self.assertTrue(check()["pending"])
            row[key]=old
        views["task_sha256"]="changed"
        self.assertTrue(check()["pending"])

    def test_coverage_tracks_new_schema(self):
        self.write()
        cov=inspect(self.dest,dict(frames=4,midpoints=3,measured_objects=["slide"]),dict(ids=[0,1]))
        self.assertEqual(cov["unmeasured"],["body"])
        self.assertEqual(cov["phases"][1]["missing_track"]["slide"],[[3,3]])
        self.assertTrue(any("visual" in row for row in cov["pending"]))

    def test_change_is_not_accepted(self):
        self.write()
        f=self.dest/"scene.json"
        f.write_bytes(f.read_bytes()+b" ")
        with self.assertRaisesRegex(ValueError,"stale"):load(self.dest)
        q=read(self.dest/"quality.json")
        q["hashes"]["scene.json"]=sha(f)
        _dump(self.dest/"quality.json",q)
        with self.assertRaisesRegex(ValueError,"binding"):load(self.dest)

    def test_invalid_never_published(self):
        self.ep.task["phases"][1]["start"]=2
        with self.assertRaisesRegex(ValueError,"phase"):self.write()
        self.assertFalse(self.dest.exists())

    def test_collision_of_aliases(self):
        ep=self.ep
        m=dict(ep.motion,task_contact=ep.motion["use"],compat_R=ep.motion["shell_R"],
               compat_T=ep.motion["shell_T"]+.1)
        s=dict(ep.scene,objects=[dict(id="body",track="shell_R,shell_T",alias="compat")])
        with self.assertRaisesRegex(ValueError,"conflicting"):adapt(s,ep.task,m,{})

    def test_unknown_alias_or_bad_rotations(self):
        self.ep.motion["orphan_R"]=self.ep.motion["driver_R"]
        self.ep.motion["orphan_T"]=self.ep.motion["driver_T"]
        with self.assertRaisesRegex(ValueError,"undeclared pose"):self.ep.validate()
        self.ep.motion.pop("orphan_R")
        self.ep.motion["mano_rotmat"][0,0,0,0,0]=-1
        with self.assertRaisesRegex(ValueError,"MANO"):self.ep.validate()

    def test_inactive_target_not_a_contact(self):
        self.ep.motion["driver_ok"][2]=False
        with self.assertRaisesRegex(ValueError,"invalid active contact"):self.ep.validate()

    def test_stale_surface(self):
        self.ep.motion["skin_surface_m"][2,0,0,0]=.03
        with self.assertRaisesRegex(ValueError,"stale contact"):self.ep.validate()

    def test_parent_cycle(self):
        self.ep.scene["objects"][0]["parent"]="slide"
        with self.assertRaisesRegex(ValueError,"cycle"):self.ep.validate()


if __name__=="__main__":
    unittest.main()
