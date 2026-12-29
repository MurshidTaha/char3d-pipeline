"""CPU texture preparation and optional Blender subdivision."""

from pathlib import Path
import os
import shutil
import subprocess

from PIL import Image


def upscale_textures(texture_paths: list[Path], output_dir: Path, target: str = '4k') -> list[Path]:
    """Resize the longest texture edge to the requested size using Lanczos.

    Preserves aspect ratio and alpha. This is a CPU resampling fallback;
    neural super-resolution requires a separately configured model.
    """
    resolutions = {'1k': 1024, '2k': 2048, '4k': 4096, '8k': 8192}
    if target not in resolutions:
        raise ValueError(f'Unsupported texture resolution: {target}')
    output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for index, texture_path in enumerate(texture_paths, 1):
        texture_path = Path(texture_path)
        output = output_dir / f'{index:03d}_{texture_path.stem}_{target}.png'
        with Image.open(texture_path) as texture:
            texture.load()
            edge = max(texture.size)
            if edge < resolutions[target]:
                scale = resolutions[target] / edge
                texture = texture.resize(tuple(max(1, round(length * scale)) for length in texture.size), Image.Resampling.LANCZOS)
            texture.save(output, format='PNG')
        results.append(output)
    return results


def remesh_if_needed(mesh_path: Path, output_dir: Path, force: bool = False) -> Path:
    if not force:
        return mesh_path
    blender = os.environ.get('BLENDER_PATH') or os.environ.get('BLENDER_EXECUTABLE') or shutil.which('blender')
    if not blender:
        raise RuntimeError('Optional mesh subdivision requires Blender on PATH or BLENDER_PATH.')
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / f'{mesh_path.stem}_remeshed.glb'
    script = Path(__file__).parent / 'blender_scripts' / 'subdivide.py'
    subprocess.run([blender, '--background', '--python', str(script), '--', str(mesh_path), str(destination)], check=True, timeout=600)
    if not destination.is_file() or destination.stat().st_size == 0:
        raise RuntimeError('Blender did not produce the subdivided mesh.')
    return destination
