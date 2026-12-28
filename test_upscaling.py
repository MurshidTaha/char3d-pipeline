import tempfile
import unittest
from pathlib import Path
from PIL import Image
from backend.upscaling import remesh_if_needed, upscale_textures


class TextureTests(unittest.TestCase):
    def test_actual_cpu_texture_resize_preserves_alpha(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / 'sample.png'
            Image.new('RGBA', (16, 8), (40, 100, 200, 90)).save(source)
            outputs = upscale_textures([source], root / 'textures', target='1k')
            self.assertEqual(len(outputs), 1)
            with Image.open(outputs[0]) as result:
                self.assertEqual(result.size, (1024, 512))
                self.assertEqual(result.mode, 'RGBA')
                self.assertEqual(result.getchannel('A').getpixel((10, 10)), 90)
            self.assertEqual(remesh_if_needed(root / 'mesh.glb', root / 'mesh'), root / 'mesh.glb')
            with self.assertRaises(ValueError):
                upscale_textures([source], root, 'unknown')


if __name__ == '__main__':
    unittest.main()
