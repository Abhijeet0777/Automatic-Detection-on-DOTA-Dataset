"""Run actual pretrained inference on the official DOTA8 validation subset."""
import argparse
import hashlib
import json
from pathlib import Path
from collections import Counter
from .sample import sample_images, sample_truth
from .predict import load_model
from .report import inspect_scene, match_detections, summarize_matches, make_archive

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--weights",default="yolo11n-obb.pt")
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    paths=sample_images(args.data)
    if not paths: raise ValueError("No DOTA8 validation images")
    model=load_model(args.weights)
    settings={"tile_size":1024,"overlap":256,"confidence":.25,"iou":.45,"imgsz":1024,"device":"cpu"}
    scenes=[];matches=[]
    for path in paths:
        scene=inspect_scene(path.name,path.read_bytes(),model,**settings)
        scenes.append(scene)
        truth=sample_truth(args.data/"labels"/"val"/(path.stem+".txt"),*scene.original.size)
        matches.append(match_detections(scene.predictions,truth))
    summary=summarize_matches(matches)
    args.output.mkdir(parents=True,exist_ok=True)
    result={"images":len(scenes),"detections":sum(len(s.predictions) for s in scenes),
            "classes":dict(Counter(p.name for s in scenes for p in s.predictions)),
            "settings":settings,"model":args.weights,"match_iou":.5,
            "input_hashes":{s.name:s.sha256 for s in scenes},
            "weights_sha256":hashlib.sha256(Path(args.weights).read_bytes()).hexdigest() if Path(args.weights).is_file() else None,
            "scope":"DOTA8 validation smoke check, not independent benchmark",**summary}
    (args.output/"sample_check.json").write_text(json.dumps(result,indent=2)+"\n")
    (args.output/"inspection.zip").write_bytes(make_archive(scenes,settings,args.weights,summary))
    print(json.dumps(result,indent=2))

if __name__=="__main__": main()
