"""Read the included scene from anywhere using the installed package and NumPy."""
from pathlib import Path

import numpy as np

from ego3r.studio import bundle, delivery


def main():
    folder = Path(__file__).resolve().parent / "push"
    ep = delivery.load(folder)
    print(ep.task["title"], "·", ep.n, "frames")
    print("Objects", {k: v["root"] for k, v in ep.objects.items()})
    print("Review", bundle.review_status(folder)["status"])
    print("Hand representation", ep.scene["representation"])
    slider, valid = ep.track("slider")
    world = ep.wrist_track("R")
    local = ep.wrist_track("R", relative_to="slider")
    ok = valid & local["valid"] & world["valid"]
    np.testing.assert_allclose(slider[ok] @ local["T"][ok], world["T"][ok], atol=1e-7)
    print("frame    time    slider Y    wrist Y in slider    stage")
    for frame in (1, 9, 18, 27, 36):
        i = ep.index(frame)
        if ok[i]:
            print(f"{frame:5d} {local['t_ns'][i]*1e-9:6.2f}s"
                  f" {slider[i,1,3]*1000:8.1f} mm {local['T'][i,1,3]*1000:12.1f} mm"
                  f"      {ep.phase_at(frame)['description']}")
    rows = list(ep.contacts())
    print(len(rows), "authored contacts. First location on slider in metres", rows[0]["local_m"])
    assert [r["frame"] for r in rows] == list(range(9,28))
    assert ep.hand("L", 18) is None
    np.testing.assert_allclose(local["T"][8:27,1,3], -.194, atol=1e-6)
    np.testing.assert_allclose(slider[-1,1,3]-slider[0,1,3], .080, atol=1e-6)


if __name__ == "__main__":
    main()

