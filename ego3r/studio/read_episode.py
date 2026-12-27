"""Read any supported delivery. Optionally write hand/object contacts for analysis."""
from pathlib import Path
import argparse
import csv
import json
from ego3r.studio.delivery import load
from ego3r.studio.bundle import review_status


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--contacts",type=Path,help="new UTF-8 CSV; rows are positive annotations only")
    p.add_argument("--relative",nargs=2,metavar=("OBJECT","REFERENCE"))
    p.add_argument("--wrist",choices=("R","L"))
    p.add_argument("--reference",default="world",help="world, camera or object id")
    p.add_argument("--axes",default="palm",choices=("palm","mano"))
    p.add_argument("--wrist-npz",type=Path,help="export wrist transforms and independent evidence channels")
    args=p.parse_args()
    if args.wrist_npz and not args.wrist:p.error("--wrist-npz needs --wrist")
    e=load(args.folder)
    summary=dict(title=e.task["title"],frames=e.n,review=review_status(args.folder),
                 objects={k:int(e.track(k)[1].sum()) for k in e.objects},
                 phases=[(p["start"],p["end"],p["description"]) for p in e.task["phases"]])
    if args.relative:
        obj,ref=args.relative
        matrix,valid=e.track(obj,relative_to=ref)
        summary["relative"]=dict(object=obj,reference=ref,available=int(valid.sum()),
                                  first_valid_transform=matrix[valid][0].tolist() if valid.any() else None)
    if args.wrist:
        import numpy as np
        from ego3r.studio.wrist import dynamics
        w=e.wrist_track(args.wrist,relative_to=args.reference,axes=args.axes)
        data=dynamics(w['T'],w['valid'],w['t_ns'])
        summary['wrist']=dict(side=w['side'],axes=w['axes'],reference=w['reference'],origin=w['origin'],
                              source=w['source'],available=int(w['valid'].sum()),frames=e.n)
        if args.wrist_npz:
            for key in ('observations','scores'):
                for k,v in w.pop(key).items():w[key+'_'+k]=v
            with args.wrist_npz.open('xb') as out:np.savez_compressed(out,**w,**data)
    if args.contacts:
        with args.contacts.open("x",encoding="utf-8-sig",newline="") as file:
            w=csv.writer(file)
            w.writerow(["frame","t_ns","hand","region","object_id","part","vertex","gap_mm",
                        "local_x_m","local_y_m","local_z_m","world_x_m","world_y_m","world_z_m",
                        "skin_x_m","skin_y_m","skin_z_m","phase"])
            total=0
            for row in e.contacts():
                w.writerow([row[k] for k in ("frame","t_ns","hand","region","object_id","part","vertex","gap_mm")]+
                           row["local_m"]+row["world_m"]+row["skin_m"]+[e.phase_at(row["frame"])["description"]])
                total+=1
        summary["contact_rows"]=total
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
