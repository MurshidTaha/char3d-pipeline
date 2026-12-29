"""
TripoSR backend — fast draft/preview pass, single forward pass, no diffusion loop.
Repo: https://github.com/VAST-AI-Research/TripoSR
"""

import sys
import gc
from pathlib import Path
import torch
from PIL import Image

# Dynamically add the cloned TripoSR repo to Python's path so it can be imported
triposr_path = Path("/kaggle/working/char3d-pipeline/TripoSR")
if str(triposr_path) not in sys.path:
    sys.path.append(str(triposr_path))

from .base import Backend3DGenerator


class TripoSRBackend(Backend3DGenerator):
    name = "triposr"
    vram_gb_estimate = 7

    def __init__(self):
        super().__init__()
        self._model = None

    def load(self):
        if self._loaded:
            return
        
        from tsr.system import TSR
        
        print("Loading TripoSR weights to GPU...")
        self._model = TSR.from_pretrained(
            "stabilityai/TripoSR",
            config_name="config.yaml",
            weight_name="model.ckpt",
        )
        # Lower chunk size prevents VRAM spikes on the T4 GPU during rendering
        self._model.renderer.set_chunk_size(8192)
        self._model.to("cuda:0")
        self._model.eval()
        
        self._loaded = True

    def unload(self):
        if self._model is not None:
            print("Unloading TripoSR and freeing VRAM...")
            del self._model
            self._model = None
            
            # Force garbage collection to clear out the VRAM for the next backend
            gc.collect()
            torch.cuda.empty_cache()
            
        self._loaded = False

    def generate(self, reference_image_path: Path, output_dir: Path, pose_hint: str) -> dict:
        output_dir.mkdir(parents=True, exist_ok=True)
        
        from tsr.utils import remove_background, resize_foreground
        import numpy as np
        
        print(f"Loading reference image: {reference_image_path}")
        image = Image.open(reference_image_path).convert("RGBA")
        
        # TripoSR requires a cleanly cropped foreground with no background
        print("Removing background and centering subject...")
        image = remove_background(image)
        if image.getchannel("A").getextrema()[1] == 0:
            raise ValueError("Reference image has no visible foreground.")
        image = resize_foreground(image, 0.85)

        # remove_background/resize_foreground both return RGBA (alpha marks
        # the foreground) — the model expects 3-channel RGB. Composite onto a
        # neutral 50% gray background and drop the alpha channel, matching
        # TripoSR's own run.py reference pipeline. A plain .convert("RGB")
        # here would instead flatten transparent pixels to black and hurt
        # mesh quality.
        print("Compositing foreground onto neutral gray + dropping alpha...")
        image_arr = np.array(image).astype(np.float32) / 255.0
        rgb, alpha = image_arr[:, :, :3], image_arr[:, :, 3:4]
        image_arr = rgb * alpha + (1 - alpha) * 0.5
        image = Image.fromarray((image_arr * 255.0).astype(np.uint8))

        print("Running TripoSR 3D generation...")
        with torch.no_grad():
            scene_codes = self._model([image], device="cuda:0")
            pythonmeshes = self._model.extract_mesh(scene_codes, has_vertex_color=True)
            mesh = pythonmeshes[0]

        # Use the same "raw_mesh.<ext>" naming convention as the other three
        # backends (charactergen/instantmesh/trellis all export raw_mesh.glb)
        # so downstream stages (rigging.py, packaging.py) see one consistent
        # output contract regardless of which backend ran. trimesh picks the
        # exporter from the extension, and GLB preserves TripoSR's per-vertex
        # colors just fine (glTF COLOR_0 attribute) — no quality loss vs. OBJ.
        mesh_path = output_dir / "raw_mesh.glb"
        print(f"Exporting raw mesh to: {mesh_path}")
        mesh.export(mesh_path)

        return {
            "mesh_path": mesh_path,
            "texture_paths": [],  # TripoSR uses vertex colors, not separate PBR texture maps
            "pose": "arbitrary_input_pose",
        }