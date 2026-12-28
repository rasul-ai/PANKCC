"""E5: public pretrained weights, converted to the network of our plans.

Both sources are nnU-Net ResEnc-L networks trained on 1 mm isotropic volumes. Our ResEnc-M network has the same stages,
blocks and channels. It only differs where our 3 mm slices call for flat kernels, so nearly every weight is copied as it is.
Training on PANTHER would invalidate our cross-validation. OpenMind holds head scans only. MultiTalentV2 was published in
September 2024, before the PANTHER challenge (2025); its checkpoint does not list its datasets."""
import hashlib
import io
import json
import urllib.request
import zipfile
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from time import sleep

from . import config as c


@dataclass(frozen=True)
class Source:
    url: str
    sha256: str  # of the checkpoint itself
    credit: str
    member: str | None = None  # path inside a zip archive


SOURCES = {
    # Supervised, many public CT, MRI and PET datasets. The archive holds three models; this is the one trained with
    # z-score normalization, which is also what our plans use.
    "multitalent": Source(
        "https://zenodo.org/api/records/13753413/files/MultiTalentV2_challengeversion.zip/content",
        "624206e8799dc014ee0adac41b4a968abbee56f31645f76e50630c868c03094d",
        "MultiTalentV2 challenge edition, CC BY 4.0, doi:10.5281/zenodo.13753413",
        "Dataset617_nativect/MultiTalent_trainer_4000ep__nnUNetResEncUNetL1x1x1_Plans_znorm_bs24__3d_fullres/fold_all/checkpoint_final.pth"),
    # Self-supervised (masked autoencoder), brain and head-and-neck MRI.
    "openmind": Source(
        "https://huggingface.co/MIC-DKFZ/ResEncL-OpenMind-MAE/resolve/2fa30f642db8e9b2c04bdfb526582fed86ec5850/checkpoint_final.pth",
        "7a847af785635335c00e711d16ff4d225d86ecd5992b14c059df2b520e3ee933",
        "OpenMind MAE ResEnc-L, CC BY 4.0, arXiv:2412.17041"),
}


# ------------------------------------------------------------------ download
class RemoteFile(io.RawIOBase):
    """Read-only file over HTTP ranges, six chunks at a time: one model can be taken out of a large archive."""
    CHUNK, AHEAD = 4 << 20, 6

    def __init__(self, url: str):
        self.url, self.position = url, 0
        self.pool, self.chunks = ThreadPoolExecutor(self.AHEAD), {}
        with urllib.request.urlopen(urllib.request.Request(url, headers={"Range": "bytes=0-0"}), timeout=20) as r:
            if r.status != 206:
                raise OSError(f"{url} does not support partial downloads")
            self.size = int(r.headers["Content-Range"].split("/")[1])

    def _fetch(self, index: int) -> bytes:
        start = index * self.CHUNK
        end = min(start + self.CHUNK, self.size)
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end - 1}"})
        for attempt in range(10):
            try:
                with urllib.request.urlopen(request, timeout=20) as r:
                    data = r.read()
                if len(data) == end - start:
                    return data
            except OSError:
                pass
            sleep(2 * attempt + 1)
        raise OSError(f"download failed: {self.url}")

    def _chunk(self, index: int) -> bytes:
        for i in range(index, min(index + self.AHEAD, (self.size - 1) // self.CHUNK + 1)):
            if i not in self.chunks:
                self.chunks[i] = self.pool.submit(self._fetch, i)
        for i in [i for i in self.chunks if not index <= i < index + self.AHEAD]:
            self.chunks.pop(i).cancel()
        future: Future = self.chunks[index]
        return future.result()

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        self.position = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence] + offset
        return self.position

    def readinto(self, buffer):
        if self.position >= self.size or not len(buffer):
            return 0
        index, inside = divmod(self.position, self.CHUNK)
        data = self._chunk(index)[inside:inside + len(buffer)]
        buffer[:len(data)] = data
        self.position += len(data)
        return len(data)

    def close(self):
        if not self.closed:
            self.pool.shutdown(wait=False, cancel_futures=True)
        super().close()


def _copy(stream, target: Path, size: int) -> None:
    with open(target, "wb") as f:
        for i, block in enumerate(iter(lambda: stream.read(1 << 20), b"")):
            f.write(block)
            if i % 100 == 0:
                print(f"  {i} of {size >> 20} MB", flush=True)


def download(source: Source, target: Path) -> None:
    with RemoteFile(source.url) as remote:
        if source.member is None:
            return _copy(remote, target, remote.size)
        with zipfile.ZipFile(io.BufferedReader(remote, 1 << 16)) as archive, archive.open(source.member) as member:
            _copy(member, target, archive.getinfo(source.member).file_size)


def sha256(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


# ------------------------------------------------------------------ conversion
def adapt(own: dict, public: dict) -> tuple[dict, list[str]]:
    """
    Public weights in the shapes of our network. Returns them and the names of the layers that were reshaped.

    A convolution that spans 3 slices there and 1 slice here is summed over the slices: it then answers the same as
    before wherever neighbouring slices look alike. An upsampling layer writes 2 slices there and 1 here, so its two
    slices are averaged. The segmentation layers keep our random start, because the classes differ.
    """
    out, reshaped = {}, []
    for name, mine in own.items():
        if ".seg_layers." in name:
            out[name] = mine
            continue
        if name not in public:
            raise ValueError(f"{name} is missing in the public weights")
        theirs = public[name]
        if theirs.shape != mine.shape:
            depth = 2  # (out, in, slices, rows, columns)
            same = theirs.ndim == mine.ndim == 5 and mine.shape[depth] == 1 and \
                theirs.shape[:depth] + theirs.shape[depth + 1:] == mine.shape[:depth] + mine.shape[depth + 1:]
            if not same:
                raise ValueError(f"{name}: public {tuple(theirs.shape)}, ours {tuple(mine.shape)}")
            theirs = theirs.mean(depth, keepdim=True) if ".transpconvs." in name else theirs.sum(depth, keepdim=True)
            reshaped.append(name)
        out[name] = theirs.to(mine.dtype).contiguous()
    return out, reshaped


def build_network(plans: dict):
    from nnunetv2.utilities.get_network_from_plans import get_network_from_plans
    a = plans["configurations"][c.CONFIGURATION]["architecture"]
    return get_network_from_plans(a["network_class_name"], a["arch_kwargs"], a["_kw_requires_import"], 1, 2, deep_supervision=True)


def prepare(name: str, plans_file: Path, local: Path | None = None) -> Path:
    """Download (or take `local`), verify, convert and save as an nnU-Net checkpoint."""
    from nnunetv2.utilities.checkpoints import save_checkpoint_file
    from nnunetv2.utilities.serialization import torch_load_restricted

    source, target = SOURCES[name], c.pretrained_file(name)
    if target.is_file():
        print(f"{target} exists already")
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    original = local or target.with_name(f"{name}_original.pth")
    if not original.is_file():
        if local:
            raise SystemExit(f"{local} not found")
        print(f"downloading {source.credit}")
        part = original.with_suffix(".part")
        download(source, part)
        part.replace(original)
    if sha256(original) != source.sha256:
        raise SystemExit(f"{original} is damaged or a different file (checksum differs). Delete it and try again.")
    network = build_network(json.loads(plans_file.read_text()))
    weights, reshaped = adapt(network.state_dict(), torch_load_restricted(str(original), map_location="cpu")["network_weights"])
    network.load_state_dict(weights)  # through the network, so that shared layers are stored once
    save_checkpoint_file({"network_weights": network.state_dict(), "source": source.credit}, str(target))
    if local is None:
        original.unlink()
    layers = sorted(n for n in reshaped if ".all_modules." not in n and not n.startswith("decoder.encoder."))
    print(f"{target}: {source.credit}\nall layers copied except the segmentation layers; made flat: {', '.join(layers)}")
    return target
