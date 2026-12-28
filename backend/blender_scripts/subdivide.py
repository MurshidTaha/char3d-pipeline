"""Run inside Blender, with source and destination arguments after --."""
import sys
from pathlib import Path

import bpy


def main():
    source, destination = map(Path, sys.argv[sys.argv.index('--') + 1:])
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete(use_global=False)
    if source.suffix.lower() in ('.glb', '.gltf'):
        bpy.ops.import_scene.gltf(filepath=str(source))
    elif source.suffix.lower() == '.fbx':
        bpy.ops.import_scene.fbx(filepath=str(source))
    elif source.suffix.lower() == '.obj':
        if hasattr(bpy.ops.wm, 'obj_import'):
            bpy.ops.wm.obj_import(filepath=str(source))
        else:
            bpy.ops.import_scene.obj(filepath=str(source))
    else:
        raise ValueError(f'Unsupported mesh format: {source.suffix}')
    meshes = [obj for obj in bpy.context.scene.objects if obj.type == 'MESH']
    if not meshes:
        raise RuntimeError('The input contains no mesh objects.')
    for mesh in meshes:
        bpy.context.view_layer.objects.active = mesh
        modifier = mesh.modifiers.new('Simple subdivision', 'SUBSURF')
        modifier.subdivision_type = 'SIMPLE'
        modifier.levels = 1
        bpy.ops.object.modifier_apply(modifier=modifier.name)
    bpy.ops.export_scene.gltf(filepath=str(destination), export_format='GLB')


if __name__ == '__main__':
    main()
