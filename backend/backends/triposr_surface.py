"""CPU isosurface extraction compatible with TripoSR's marching-cubes convention.

Neural inference stays on the selected GPU. This fallback is useful on hosted
runtimes where a matching torchmcubes C++/CUDA wheel cannot be compiled.
"""
from pathlib import Path


def marching_cubes(volume, threshold):
    import torch
    from skimage.measure import marching_cubes as extract

    vertices, faces, _, _ = extract(
        volume.detach().to(device='cpu', dtype=torch.float32).numpy(),
        level=float(threshold),
        allow_degenerate=False,
    )
    # torchmcubes returns reversed axis order; TripoSR reverses it again.
    return (
        torch.from_numpy(vertices[:, ::-1].copy()).float(),
        torch.from_numpy(faces.copy()).long(),
    )


def enable_cpu_surface(triposr_root: Path) -> None:
    """Opt in to the fallback in a local upstream TripoSR checkout only."""
    source = Path(triposr_root) / 'tsr' / 'models' / 'isosurface.py'
    original = 'from torchmcubes import marching_cubes'
    replacement = 'from backend.backends.triposr_surface import marching_cubes'
    text = source.read_text(encoding='utf-8')
    if replacement in text:
        return
    if text.count(original) != 1:
        raise RuntimeError('Unsupported TripoSR isosurface source; inspect the upstream version.')
    source.write_text(text.replace(original, replacement), encoding='utf-8')
