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

TRAFFIC_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/dota128.zip"
TRAFFIC_NAMES = (
    "P0087__682__1396___0.jpg",      # urban rooftops and roadside cars
    "P2632__682__0___396.jpg",       # buildings, streets, parking
    "P1393__1024__3668___5240.jpg",  # dense parking area
)


def traffic_images(directory):
    root=Path(directory)
    return [root/name for name in TRAFFIC_NAMES if (root/name).is_file()]


def download_traffic(directory):
    """Download the official subset; retain only three documented demo images."""
    directory=Path(directory)
    directory.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory.parent) as tmp:
        archive_path=Path(tmp)/"dota128.zip"
        with urlopen(TRAFFIC_URL,timeout=120) as response, archive_path.open("wb") as out:
            total=0
            while chunk:=response.read(1024*1024):
                total+=len(chunk)
                if total>70_000_000: raise ValueError("Unexpected DOTA128 download size")
                out.write(chunk)
        with zipfile.ZipFile(archive_path) as archive:
            directory.mkdir(parents=True,exist_ok=True)
            for name in TRAFFIC_NAMES:
                member=archive.getinfo("dota128/images/train/"+name)
                if member.file_size>30_000_000: raise ValueError("Unexpected sample image size")
                dest=directory/name
                with archive.open(member) as src, dest.with_suffix(".part").open("wb") as out:
                    shutil.copyfileobj(src,out)
                dest.with_suffix(".part").replace(dest)
    return traffic_images(directory)
