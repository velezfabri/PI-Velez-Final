"""Comprueba los dos checkpoints originales y exporta únicamente los parámetros."""
import argparse
import hashlib
from pathlib import Path

import torch
from ejecutar import UNet3D, strip_state_dict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--higado", type=Path, required=True)
    parser.add_argument("--couinaud", type=Path, required=True)
    parser.add_argument("--salida", type=Path, required=True)
    args = parser.parse_args()
    specs = [(args.higado, "higado.pth", 1), (args.couinaud, "couinaud.pth", 9)]
    if args.salida.exists():
        parser.error("Elegí una carpeta de salida nueva para conservar los archivos existentes.")
    verified = {}
    for source, filename, classes in specs:
        model = UNet3D(in_channels=1, num_classes=classes, base_filters=16, norm="in")
        checkpoint = torch.load(source, map_location="cpu", weights_only=True)
        model.load_state_dict(strip_state_dict(checkpoint), strict=True)
        verified[filename] = model.state_dict()
    args.salida.mkdir(parents=True)
    for filename, state in verified.items():
        path = args.salida / filename
        torch.save(state, path)
        with path.open("rb") as stream:
            print(f"{hashlib.file_digest(stream, 'sha256').hexdigest()}  {filename}")


if __name__ == "__main__":
    main()
