"""Fetch an official DOTA8 smoke-test subset; never redistribute the imagery."""
from pathlib import Path
from urllib.request import urlopen
import shutil
import tempfile
import zipfile
import math
from .annotations import CLASSES
from .geometry import order_quad
from .predict import Prediction

URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/dota8.zip"

def sample_images(path):
    return sorted((Path(path)/"images"/"val").glob("*.jpg"))

def download_sample(destination):
    destination=Path(destination)
    destination.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        root=Path(tmp)
        data=root/"dota8.zip"
        with urlopen(URL,timeout=60) as response:
            payload=response.read(20_000_001)
        if len(payload)>20_000_000:
            raise ValueError("Unexpected DOTA8 archive size")
        data.write_bytes(payload)
        with zipfile.ZipFile(data) as archive:
            files=[i for i in archive.infolist() if not i.is_dir()]
            if sum(i.file_size for i in files)>100_000_000:
                raise ValueError("Unexpected unpacked dataset size")
            for i in files:
                p=Path(i.filename)
                if p.parts[:1]!=("dota8",) or ".." in p.parts or p.is_absolute():
                    raise ValueError("Unsafe DOTA8 archive path")
                if p.suffix not in {".jpg",".png",".txt",".md"} and p.name!="LICENSE":
                    continue
                target=root.joinpath(*p.parts)
                target.parent.mkdir(parents=True,exist_ok=True)
                with archive.open(i) as f,target.open("wb") as out:
                    shutil.copyfileobj(f,out)
        if not sample_images(root/"dota8"):
            raise ValueError("DOTA8 validation images not found")
        shutil.copytree(root/"dota8",destination,dirs_exist_ok=True)
    return sample_images(destination)

def sample_truth(path,width,height):
    """Read YOLO normalized DOTA8 labels, as oriented quadrilaterals."""
    result=[]
    for line in Path(path).read_text().splitlines():
        if not line.strip(): continue
        parts=line.split()
        if len(parts)!=9: raise ValueError("Expected DOTA8 OBB label with 9 values")
        cid=int(parts[0])
        if not 0<=cid<len(CLASSES): raise ValueError("Invalid class")
        nums=list(map(float,parts[1:]))
        # Official DOTA8 sometimes has a rotated box crossing an image edge.
        # Preserve its geometry rather than clipping corners into a distorted box.
        if not all(math.isfinite(v) and -.25<=v<=1.25 for v in nums):
            raise ValueError("Invalid normalized coordinate")
        xs,ys=nums[::2],nums[1::2]
        if max(xs)<=0 or min(xs)>=1 or max(ys)<=0 or min(ys)>=1:
            raise ValueError("Annotation is outside the image")
        corners=order_quad([(nums[i]*width,nums[i+1]*height) for i in range(0,8,2)])
        result.append(Prediction(cid,CLASSES[cid].replace("-", " "),1.,corners))
    return result
