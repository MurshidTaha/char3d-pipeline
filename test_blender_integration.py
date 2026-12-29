import json
import tempfile
import unittest
from pathlib import Path

from backend.rigging import upload_and_rig, validate_rig
from backend.upscaling import remesh_if_needed


class BlenderIntegrationTests(unittest.TestCase):
    def test_subdivide_and_rig_synthetic_humanoid(self):
        import trimesh

        def ellipsoid(center, axes):
            part = trimesh.creation.icosphere(subdivisions=3)
            part.apply_scale(axes)
            part.apply_translation(center)
            return part

        parts = [
            ellipsoid((0, 0, 1.53), (.26, .19, .35)),
            ellipsoid((0, 0, 2.03), (.18, .18, .22)),
            ellipsoid((-.36, 0, 1.40), (.24, .10, .11)),
            ellipsoid((.36, 0, 1.40), (.24, .10, .11)),
            ellipsoid((-.13, 0, .74), (.12, .13, .46)),
            ellipsoid((.13, 0, .74), (.12, .13, .46)),
        ]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / 'synthetic-humanoid.glb'
            trimesh.util.concatenate(parts).export(source)
            subdivided = remesh_if_needed(source, root, True)
            self.assertGreater(subdivided.stat().st_size, 0)
            rig = upload_and_rig(source, root / 'rig', 'A-pose')
            validate_rig(rig)
            self.assertEqual(rig.bone_count, 20)
            self.assertGreater(rig.rigged_fbx_path.stat().st_size, 0)
            self.assertGreater(rig.rigged_fbx_path.with_suffix('.glb').stat().st_size, 0)
            report = json.loads((root / 'rig' / 'rig_report.json').read_text())
            self.assertTrue(report['has_standard_hierarchy'])
            print(f'Blender subdivision: {subdivided.stat().st_size} bytes, rig: {rig.bone_count} bones, FBX: {rig.rigged_fbx_path.stat().st_size} bytes')


if __name__ == '__main__':
    unittest.main()
