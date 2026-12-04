"""Adaptador para la cascada v3 de Fabricio Vélez; recibe una CT en HU."""
import argparse
import sys
import shutil
from tempfile import TemporaryDirectory
from pathlib import Path
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "src" / name) for name in ("inference", "models")]

from concatenado_v3 import run_one_case, strip_state_dict
from unet_multiclass_3D import UNet3D


def modelo(nombre, clases, device):
    path = REPO / "pesos" / nombre
    if not path.is_file():
        raise FileNotFoundError(f"Falta el checkpoint local: {path}")
    network = UNet3D(in_channels=1, num_classes=clases, base_filters=16, norm="in")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    network.load_state_dict(strip_state_dict(checkpoint), strict=True)
    return network.to(device).eval()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("ct", type=Path)
    parser.add_argument("salida", type=Path)
    parser.add_argument("device", choices=["cpu", "cuda"])
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA no está disponible en este Python. Elegí CPU o instalá PyTorch con CUDA.")
    if args.device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 8))
    ref = nib.load(args.ct)
    if len(ref.shape) != 3:
        raise ValueError("Se requiere una CT escalar 3D en HU.")
    canonical = nib.as_closest_canonical(ref)
    if canonical.shape[2] < 32 or min(canonical.shape[:2]) < 16:
        raise ValueError("Se requieren al menos 32 cortes axiales y 16 vóxeles en los otros dos ejes.")
    values = canonical.get_fdata(dtype=np.float32)
    if not np.isfinite(values).all() or (values.min() >= 0 and values.max() <= 1):
        raise ValueError("Seleccioná la TC original en HU, con intensidades finitas.")
    del values
    options = SimpleNamespace(
        prefer_oriented=True, oriented_suffix="_orientada", window_mode="always",
        wl=-200., wh=250., norm="01", win=32, stride=8, amp=False,
        thr_liver=0.5, soft_gating=False, mask_couinaud_with_liver=True,
        num_classes=9, save_liver_prob=False, save_ct_masked=False,
    )
    liver = modelo("higado.pth", 1, args.device)
    cou = modelo("couinaud.pth", 9, args.device)
    if nib.aff2axcodes(ref.affine) == ("R", "A", "S"):
        options.prefer_oriented = False
        run_one_case(args.ct, args.salida, liver, cou, options)
    else:
        with TemporaryDirectory(prefix="orientacion-") as folder:
            original = Path(folder) / "ct.nii.gz"
            if args.ct.name.lower().endswith(".nii"):
                original = original.with_suffix("")
            shutil.copyfile(args.ct, original)
            nib.save(canonical, Path(folder) / "ct_orientada.nii.gz")
            run_one_case(original, args.salida, liver, cou, options)
    for filename, maximum in [("liver_mask.nii.gz", 1), ("couinaud_pred.nii.gz", 8)]:
        path = args.salida / filename
        result = nib.load(path)
        if result.shape != ref.shape or not np.allclose(result.affine, ref.affine, atol=1e-4):
            raise RuntimeError("La máscara no coincide con la geometría del estudio.")
        labels = np.asarray(result.dataobj)
        if not np.isin(labels, np.arange(maximum + 1)).all():
            raise RuntimeError("La máscara contiene etiquetas inválidas.")
        # Encabezado propio para almacenar etiquetas enteras incluso con CT float.
        nib.save(nib.Nifti1Image(labels.astype(np.uint8), ref.affine), path)


if __name__ == "__main__":
    main()
