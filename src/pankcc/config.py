"""Paths, dataset constants and access to the official starter kit."""
import importlib.util
import os
from functools import lru_cache
from pathlib import Path
from types import ModuleType

REPO = Path(__file__).resolve().parents[2]
STARTER_KIT = REPO / "pinkcc-challenge-starter-kit"
SPLITS_FILE = REPO / "splits" / "splits_3fold.json"
EXPERIMENTS = Path(os.environ.get("PANKCC_EXPERIMENTS", REPO / "experiments"))
TRAINERS = Path(__file__).resolve().parent / "trainers"

DATASET_ID = 501
DATASET_NAME = f"Dataset{DATASET_ID}_PANKCC"
TUMOUR_LABEL = "tumour"
IMAGE_SHAPE = (256, 208, 72)  # every challenge exam, stored axis order (x, y, z)

DEFAULT_TRAINER = "PANKCCTrainer"
DEFAULT_PLANS = "nnUNetResEncUNetMPlans"
DEFAULT_PLANNER = "nnUNetPlannerResEncM"
CONFIGURATION = "3d_fullres"


def data_root() -> Path:
    """Folder of the released training set (contains dataset.json, imagesTr/, labelsTr/)."""
    return Path(os.environ.get("PANKCC_DATA", REPO / "dataset" / "training_ds"))


def work_root() -> Path:
    """Folder for everything derived from patient images. Never commit it."""
    return Path(os.environ.get("PANKCC_WORK", REPO / "work"))


def setup_environment() -> None:
    """Point nnU-Net at the work folder and at the trainers of this package (existing values win)."""
    work = work_root()
    defaults = {
        "nnUNet_raw": work / "nnUNet_raw",
        "nnUNet_preprocessed": work / "nnUNet_preprocessed",
        "nnUNet_results": work / "nnUNet_results",
        "nnUNet_extTrainer": TRAINERS,
        # nnU-Net picks its worker count from a hostname table; 10 suits a 20-thread CPU with 32 GB of RAM.
        "nnUNet_n_proc_DA": 10,
    }
    for name, value in defaults.items():
        os.environ.setdefault(name, str(value))
    for name in ("nnUNet_raw", "nnUNet_preprocessed", "nnUNet_results"):
        Path(os.environ[name]).mkdir(parents=True, exist_ok=True)


def raw_dataset() -> Path:
    return Path(os.environ["nnUNet_raw"]) / DATASET_NAME


def preprocessed_dataset() -> Path:
    return Path(os.environ["nnUNet_preprocessed"]) / DATASET_NAME


def model_folder(trainer: str, plans: str) -> Path:
    return Path(os.environ["nnUNet_results"]) / DATASET_NAME / f"{trainer}__{plans}__{CONFIGURATION}"


def pretrained_file(name: str) -> Path:
    """Public weights after `pankcc weights <name>`."""
    return work_root() / "pretrained" / f"{name}.safetensors"


@lru_cache
def starter_kit(module: str) -> ModuleType:
    """Import a script of the official starter kit, so that scores use the organizers' own definitions."""
    spec = importlib.util.spec_from_file_location(f"pankcc_starter_kit_{module}", STARTER_KIT / f"{module}.py")
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded
