# Work Tools

Version 1.5.0. Blender tools for matching mesh seams and sending meshes to Maya. For Blender 4.5 or newer.

Versions use three numbers. A fix is 1.0.1, a new tool is 1.1.0, and a change that can break an existing scene is 2.0.0. The number in the addon is `bl_info["version"]`.

The active mesh is the target. The other selected mesh is the source.

![Work Tools sidebar](docs/sidebar.png)

- **Snap Seams** snaps selected vertices to the source, then copies normals onto them.
- **Snap UVs** snaps nearby UV points to the source. It does not replace the whole UV map.
- **UV Overlaps** moves islands that sit on top of another island one tile left for a bake. The bottom island stays. **Restore UVs** puts them back.
- **Shrinkwrap** shrinkwraps the target onto the source and applies the modifier.
- **Check Mesh** finds unwelded vertices, extra UV channels, and n-gons. **Show UV Seams** highlights edges whose UVs are not exactly shared, including points that only look stitched. It does not block a send.
- **Maya** sends the selected meshes to an open Maya scene, keeping custom normals and sharp edges. Check Mesh can stop the send when it finds a problem.
- **Vertex Color** writes a 0–255 value into the green channel of the selected faces. Zones are split into Body and Outfits, then into smaller regions. Picking a part fills its green value. The number can still be typed by hand. **Select Value** selects vertices with that green. **Select Same** selects vertices painted like the active vertex.

Install `work_tools.zip` from the repository root.
