"""Exercise the portable decision offline with a synthetic Episode and mocked Blender reader."""
from pathlib import Path
from unittest import TestCase, mock
from zipfile import ZipFile
import tempfile

from . import test_delivery as fixtures
from .bundle import pack, review_status
from .delivery import read, sha, _dump, load


class BundleTest(TestCase):
    def setUp(self):
        case = fixtures.EpisodeTests()
        case.setUp()
        self.addCleanup(case.doCleanups)
        case.ep.task["goal"] = dict(verdict="pass",checks=[dict(label="operation",verdict="pass")])
        case.write()
        self.w = case.root
        self.folder = case.dest
        self.z = self.w / "bundle.zip"
        self.out = self.w / "extracted"
        self.e = e = self.w / "evidence"
        e.mkdir()
        src = read(case.dest / "task.json")["source"]
        binding = dict(source=src, task_sha256=sha(case.dest/"task.json"), frames=4)
        (e/"panels").mkdir()
        (e/"panels/view.jpg").write_bytes(b"mock image")
        (e/"private.bin").write_bytes(b"not for publication")
        _dump(e/"views.json",dict(**binding, views=["a","b","c"],source_view="a",primary_view="b",
              observations=[dict(views=["a","b","c"],frames=[1,4],finding="table",recheck=True,
                                 evidence="panels/view.jpg",sha256=sha(e/"panels/view.jpg"),
                                 media="preview.mp4")],
              videos={"preview":sha(case.dest/"preview.mp4")}))
        _dump(e/"global.json",dict(**binding, measured_objects=["body","slide","table"],
              midpoints=3,subframes=2,samples=7,hand_object_pair_frames=0,midpoint_only_pair_times=0,
              checks=[dict(status="pass",label="operation")],events=[]))
        _dump(e/"review.json",dict(**binding,decision="verified",rationale="test",
              before_after="test",episode_review="observed",risk_review="noted",unresolved=[],
              limitations=["sample"]))
        _dump(e/"interaction.json",dict(**binding,verdict="pass",unresolved=[],
              visual=["pre/post"],alternative_evidence=["measured"]))
        p = mock.patch("ego3r.studio.bundle.audit_episode",return_value=dict(frames=4,edit=dict(frames=[1,3,4])))
        self.audit = p.start()
        self.addCleanup(p.stop)
        obj=read(e/"global.json")
        obj.update(subframe_only_pair_times=0,whole_frame_hit_times=0,unscanned=[])
        receipt=dict(inputs={k:sha(case.dest/k) for k in ('scene.blend','motion.npz','scene.json')},
                     subframes=2,objective=obj,conflicts=0)
        scan=mock.patch("ego3r.studio.bundle.reconcile",return_value=receipt)
        self.scan=scan.start()
        self.addCleanup(scan.stop)

    def publish(self):
        return pack(self.w, self.folder, self.z, "kinematics")

    def extract(self):
        self.publish()
        with ZipFile(self.z) as z:
            z.extractall(self.out)

    def test_no_in_place_change_or_unrelated_files(self):
        before = {p.name:sha(p) for p in self.folder.iterdir()}
        self.assertEqual(review_status(self.folder)["status"], "no_attached_review")
        self.extract()
        self.assertEqual(self.audit.call_count,1)
        self.assertEqual(before,{p.name:sha(p) for p in self.folder.iterdir()})
        self.assertFalse((self.out/"review/evidence/private.bin").exists())
        self.assertFalse(load(self.out).quality["reviewed"])
        self.assertEqual(review_status(self.out)["status"],"reviewed")
        self.assertEqual(review_status(self.out)["limitations"],["sample"])
        self.assertEqual(self.audit.call_count,1)
        with self.assertRaises(FileExistsError):
            self.publish()

    def test_previous_review_text_is_verified_exactly(self):
        from .bundle import _legacy_guide
        self.extract()
        path = self.out / "review/manifest.json"
        note = self.out / "READ_ME.txt"
        note.write_bytes(_legacy_guide(load(self.out), read(path)["summary"], sha(path)).encode("utf8"))
        self.assertEqual(review_status(self.out)["status"], "reviewed")
        note.write_bytes(note.read_bytes() + b"extra")
        with self.assertRaisesRegex(ValueError, "review summary changed"):
            review_status(self.out)

    def test_plain_notes_do_not_certify(self):
        p = self.folder / "READ_ME.txt"
        p.write_text("Open scene.blend. Playback notes only.", encoding="utf8")
        summary = review_status(self.folder)
        self.assertEqual(summary["status"], "no_attached_review")
        self.assertEqual(summary["unverified_note"], p.name)
        p.write_text(r"See review\manifest.json", encoding="utf8")
        with self.assertRaisesRegex(ValueError, "missing attached review"):
            review_status(self.folder)

    def test_missing_review_still_rejected(self):
        self.extract()
        (self.out / "review").rename(self.out / "detached")
        with self.assertRaisesRegex(ValueError, "missing attached review"):
            review_status(self.out)

    def test_review_path_boundaries(self):
        note = self.folder / "READ_ME.txt"
        for text in ("Open preview/manifest.json", r"See preview\evidence\clip.jpg",
                     "Template: review/manifest.json.example"):
            note.write_text(text, encoding="utf8")
            self.assertEqual(review_status(self.folder)["status"], "no_attached_review", text)
        for text in (r"See .\REVIEW\manifest.json.", "See review/evidence/views.json",
                     "复核见review/manifest.json。", "保存后已通过重建复核"):
            note.write_text(text, encoding="utf8")
            with self.assertRaisesRegex(ValueError, "missing attached review", msg=text):
                review_status(self.folder)

    def test_old_assessment_is_readable_but_not_certified(self):
        (self.folder/"review").mkdir()
        _dump(self.folder/"review/assessment.json",dict(status="reviewed"))
        self.assertEqual(review_status(self.folder)["status"],"unverified_legacy_review")
        self.extract()
        (self.out/"review/manifest.json").rename(self.out/"review/assessment.json")
        with self.assertRaises(ValueError):
            review_status(self.out)

    def test_stale_observation(self):
        (self.e/"panels/view.jpg").write_bytes(b"replacement")
        with self.assertRaisesRegex(ValueError,"stale observation"):
            self.publish()
        self.assertFalse(self.z.exists())

    def test_unlinked_movie(self):
        v=read(self.e/"views.json")
        v["videos"]["preview"]="outdated"
        _dump(self.e/"views.json",v)
        with self.assertRaisesRegex(ValueError,"stale movie"):
            self.publish()

    def test_escape(self):
        v=read(self.e/"views.json")
        v["observations"][0]["evidence"]="../private.jpg"
        _dump(self.e/"views.json",v)
        with self.assertRaisesRegex(ValueError,"unsafe evidence"):
            self.publish()

    def test_incomplete_or_conflicting(self):
        f=self.e/"global.json"
        g=read(f)
        for change in (dict(midpoints=2), dict(subframe_only_pair_times=1),
                       dict(hand_object_pair_frames=1), dict(checks=[dict(status="unknown")])):
            _dump(f, dict(g,**change))
            with self.assertRaisesRegex(ValueError,"review not complete"):
                self.publish()
            self.assertFalse(self.z.exists())

    def test_damage_after_extraction(self):
        self.extract()
        for name in ("scene.blend", "preview.mp4", "quality.json", "READ_ME.txt",
                     "review/evidence/panels/view.jpg", "review/evidence/review.json",
                     "review/manifest.json"):
            p=self.out/name
            old=p.read_bytes()
            p.write_bytes(old+b" ")
            with self.assertRaises(ValueError,msg=name):
                review_status(self.out)
            p.write_bytes(old)
        (self.out/"review/evidence/interaction.json").unlink()
        with self.assertRaisesRegex(ValueError,"missing evidence"):
            review_status(self.out)

    def test_failed_replay(self):
        self.audit.side_effect=ValueError("edit disagrees")
        with self.assertRaisesRegex(ValueError,"edit disagrees"):
            self.publish()
        self.assertFalse(self.z.exists())
