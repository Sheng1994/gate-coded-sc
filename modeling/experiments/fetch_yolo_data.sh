#!/bin/bash
# Fetch only what the YOLOv3-tiny conversion needs: darknet cfg + weights, COCO val2017 images (evaluation),
# instances_val2017.json (range-read out of annotations_trainval2017.zip, 6.2 of its 253 MB), 512 unlabeled test2017
# images for calibration (disjoint from val2017 and from darknet's training set), pycocotools (built from source: PyPI
# has no cp314 wheel).  Idempotent; writes data/coco/READY when everything is present.
#     bash experiments/fetch_yolo_data.sh          (from cpsnn/modeling)
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
PY="$HERE/../.venv/bin/python"
PIP="$HERE/../.venv/bin/pip"
D="$HERE/data"
mkdir -p "$D/darknet" "$D/coco/annotations" "$D/coco/calib_test2017"

echo "== darknet cfg + weights ($(date +%T))"
cd "$D/darknet"
[ -s yolov3-tiny.cfg ] || curl -fsSL -o yolov3-tiny.cfg https://raw.githubusercontent.com/pjreddie/darknet/master/cfg/yolov3-tiny.cfg
[ -s yolov3-tiny.alexeyab.cfg ] || curl -fsSL -o yolov3-tiny.alexeyab.cfg https://raw.githubusercontent.com/AlexeyAB/darknet/master/cfg/yolov3-tiny.cfg
[ -s yolov3-tiny.weights ] || curl -fsSL -o yolov3-tiny.weights https://pjreddie.com/media/files/yolov3-tiny.weights
ls -l
shasum -a 256 yolov3-tiny.weights
echo "-- diff pjreddie vs AlexeyAB cfg (weights are pjreddie's):"
diff yolov3-tiny.cfg yolov3-tiny.alexeyab.cfg || true

echo "== pycocotools ($(date +%T))"
"$PY" -c "import pycocotools.cocoeval" 2>/dev/null || "$PIP" install pycocotools==2.0.11 2>&1 | tail -3
"$PY" -c "import pycocotools, pycocotools.cocoeval; print('pycocotools', pycocotools.__version__ if hasattr(pycocotools, '__version__') else 'ok')"

echo "== instances_val2017.json by HTTP range ($(date +%T))"
cd "$D/coco"
[ -s annotations/instances_val2017.json ] || "$PY" - <<'EOF'
import io, urllib.request, zipfile
URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"

class HttpFile(io.RawIOBase):
    def __init__(self, url):
        self.url, self.pos, self.fetched = url, 0, 0
        self.size = int(urllib.request.urlopen(urllib.request.Request(url, method="HEAD")).headers["Content-Length"])
    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos
    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos
    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{self.pos + n - 1}"})
        d = urllib.request.urlopen(req).read()
        b[:len(d)] = d
        self.pos += len(d); self.fetched += len(d)
        return len(d)

raw = HttpFile(URL)
z = zipfile.ZipFile(io.BufferedReader(raw, buffer_size=1 << 20))
z.extract("annotations/instances_val2017.json", ".")
print(f"extracted instances_val2017.json, fetched {raw.fetched / 2**20:.1f} MB of {raw.size / 2**20:.1f} MB")
EOF
ls -l annotations/instances_val2017.json

echo "== 512 test2017 calibration images ($(date +%T))"
if [ ! -s annotations/image_info_test2017.json ]; then
  curl -fsSL -o image_info_test2017.zip http://images.cocodataset.org/annotations/image_info_test2017.zip
  unzip -oq image_info_test2017.zip && rm image_info_test2017.zip
fi
"$PY" - <<'EOF'
import json, random
names = sorted(im["file_name"] for im in json.load(open("annotations/image_info_test2017.json"))["images"])
pick = random.Random(20260912).sample(names, 512)
open("calib_test2017.txt", "w").write("\n".join(pick) + "\n")
print(len(names), "test2017 images listed, picked", len(pick), "(seed 20260912)")
EOF
cd calib_test2017
xargs -P 8 -I{} sh -c '[ -s {} ] || curl -fsS --retry 3 -o {} http://images.cocodataset.org/test2017/{}' < ../calib_test2017.txt
echo "calibration images: $(ls | wc -l) ($(du -sh . | cut -f1))"
cd ..

echo "== val2017 images ($(date +%T))"
if [ ! -d val2017 ] || [ "$(ls val2017 | wc -l)" -lt 5000 ]; then
  curl -fsSL --retry 3 -o val2017.zip http://images.cocodataset.org/zips/val2017.zip
  unzip -q val2017.zip && rm val2017.zip
fi
echo "val2017 images: $(ls val2017 | wc -l) ($(du -sh val2017 | cut -f1))"

[ "$(ls val2017 | wc -l)" -eq 5000 ] && [ "$(ls calib_test2017 | wc -l)" -eq 512 ] && [ -s annotations/instances_val2017.json ] && touch READY
echo "== done ($(date +%T)); READY: $([ -e READY ] && echo yes || echo NO)"
