import tempfile
import unittest
from pathlib import Path

import torch
from backend.backends.triposr_surface import enable_cpu_surface, marching_cubes


class TripoSRSurfaceTests(unittest.TestCase):
    def test_real_surface_from_asymmetric_volume(self):
        x, y, z = torch.meshgrid(torch.arange(20.), torch.arange(20.), torch.arange(20.), indexing='ij')
        field = 16 - ((x-5)**2 + (y-9)**2 + (z-12)**2)
        vertices, faces = marching_cubes(field, 0)
        self.assertGreater(len(vertices), 100)
        self.assertGreater(len(faces), 100)
        self.assertTrue(torch.isfinite(vertices).all())
        self.assertLess(faces.max().item(), len(vertices))
        self.assertGreaterEqual(faces.min().item(), 0)
        self.assertTrue(torch.allclose(vertices.mean(0), torch.tensor([12.,9.,5.]), atol=.2))

    def test_opt_in_is_idempotent(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / 'tsr/models/isosurface.py'
            source.parent.mkdir(parents=True)
            source.write_text('from torchmcubes import marching_cubes\n',encoding='utf-8')
            enable_cpu_surface(root)
            enable_cpu_surface(root)
            self.assertEqual(source.read_text(encoding='utf-8'), 'from backend.backends.triposr_surface import marching_cubes\n')


if __name__ == '__main__':
    unittest.main()
