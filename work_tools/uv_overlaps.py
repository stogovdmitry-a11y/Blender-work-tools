"""Move overlapping UV islands aside for a bake, then put them back.

Islands that cover the same UV area are a stack. The lowest one stays.
The islands on top of it move one tile left, to U - 1. Restore moves
those same faces back. A face remembers that it was moved.
"""

import bpy
import bmesh

_MARK = "wt_uv_shift"
_EPS = 1e-6


class UVOverlapError(Exception):
    """User-facing UV overlap failure. The message is shown in the status bar."""


def _close(a, b):
    return abs(a[0] - b[0]) <= _EPS and abs(a[1] - b[1]) <= _EPS


def _orient(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _in_triangle(point, a, b, c):
    first = _orient(a, b, point)
    second = _orient(b, c, point)
    third = _orient(c, a, point)
    return (first >= -_EPS and second >= -_EPS and third >= -_EPS) or (
        first <= _EPS and second <= _EPS and third <= _EPS
    )


def _crosses(a, b, c, d):
    first = _orient(a, b, c)
    second = _orient(a, b, d)
    third = _orient(c, d, a)
    fourth = _orient(c, d, b)
    if abs(first) <= _EPS or abs(second) <= _EPS or abs(third) <= _EPS or abs(fourth) <= _EPS:
        return False
    return (first > 0) != (second > 0) and (third > 0) != (fourth > 0)


def _triangles(face, uv):
    points = [tuple(loop[uv].uv) for loop in face.loops]
    if len(points) < 3:
        return []
    origin = points[0]
    triangles = []
    for index in range(1, len(points) - 1):
        triangle = (origin, points[index], points[index + 1])
        if abs(_orient(*triangle)) > _EPS:
            triangles.append(triangle)
    return triangles


def _covers(triangle, other):
    return all(_in_triangle(point, *other) for point in triangle)


def _triangles_overlap(triangle, other):
    if _covers(triangle, other) or _covers(other, triangle):
        return True
    edges = ((triangle[0], triangle[1]), (triangle[1], triangle[2]), (triangle[2], triangle[0]))
    other_edges = ((other[0], other[1]), (other[1], other[2]), (other[2], other[0]))
    return any(_crosses(a, b, c, d) for a, b in edges for c, d in other_edges)


def _bbox(triangles):
    points = [point for triangle in triangles for point in triangle]
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    return min(xs), min(ys), max(xs), max(ys)


def _boxes_hit(a, b):
    return not (a[2] < b[0] - _EPS or b[2] < a[0] - _EPS or a[3] < b[1] - _EPS or b[3] < a[1] - _EPS)


def _edge_uvs(face, edge, uv):
    for loop in face.loops:
        if loop.edge == edge:
            return (tuple(loop[uv].uv), tuple(loop.link_loop_next[uv].uv))
    return None


def _same_edge(a, b):
    return (_close(a[0], b[0]) and _close(a[1], b[1])) or (_close(a[0], b[1]) and _close(a[1], b[0]))


def _islands(bm, uv, skip_marked, mark):
    visited = set()
    islands = []
    for face in bm.faces:
        if face in visited or (skip_marked and mark is not None and face[mark]):
            continue
        stack = [face]
        visited.add(face)
        island = [face]
        while stack:
            current = stack.pop()
            for edge in current.edges:
                ours = _edge_uvs(current, edge, uv)
                if ours is None:
                    continue
                for other in edge.link_faces:
                    if other is current or other in visited:
                        continue
                    if skip_marked and mark is not None and other[mark]:
                        continue
                    theirs = _edge_uvs(other, edge, uv)
                    if theirs is not None and _same_edge(ours, theirs):
                        visited.add(other)
                        stack.append(other)
                        island.append(other)
        islands.append(island)
    return islands


def _overlap(first, second):
    if not _boxes_hit(first["box"], second["box"]):
        return False
    return any(
        _triangles_overlap(triangle, other)
        for triangle in first["triangles"]
        for other in second["triangles"]
    )


def _island_records(islands, uv):
    records = []
    for island in islands:
        triangles = [triangle for face in island for triangle in _triangles(face, uv)]
        if not triangles:
            continue
        records.append({
            "faces": island,
            "triangles": triangles,
            "box": _bbox(triangles),
            "bottom": min(face.index for face in island),
        })
    count = len(records)
    parent = list(range(count))

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for index in range(count):
        for other in range(index + 1, count):
            if find(index) == find(other):
                continue
            if _overlap(records[index], records[other]):
                parent[find(other)] = find(index)
    groups = {}
    for index, record in enumerate(records):
        groups.setdefault(find(index), []).append(record)
    return [group for group in groups.values() if len(group) > 1]


def _edit_mesh(obj):
    if obj is None or obj.type != "MESH":
        raise UVOverlapError("The active object has to be a mesh")
    if obj.mode != "EDIT":
        raise UVOverlapError("Edit Mode is required")
    bm = bmesh.from_edit_mesh(obj.data)
    bm.faces.ensure_lookup_table()
    uv = bm.loops.layers.uv.active
    if uv is None:
        raise UVOverlapError(f"{obj.name} has no UV map")
    return bm, uv


def _mark_layer(bm, create):
    layer = bm.faces.layers.int.get(_MARK)
    if layer is None and create:
        layer = bm.faces.layers.int.new(_MARK)
    return layer


def _select_faces(bm, uv, faces):
    chosen = set(faces)
    for face in bm.faces:
        selected = face in chosen
        face.select = selected
        if hasattr(face, "uv_select"):
            face.uv_select = selected
        for loop in face.loops:
            if hasattr(loop, "uv_select_edge"):
                loop.uv_select_edge = selected
            if hasattr(loop, "uv_select_vert"):
                loop.uv_select_vert = selected
            point = loop[uv]
            if hasattr(point, "select"):
                point.select = selected
            if hasattr(point, "select_edge"):
                point.select_edge = selected
    if chosen:
        bm.faces.active = next(iter(chosen))
    bm.select_flush_mode()


def _move(faces, uv, offset):
    for face in faces:
        for loop in face.loops:
            point = loop[uv].uv
            loop[uv].uv = (point.x + offset, point.y)


def shift_overlapping_uvs(obj):
    bm, uv = _edit_mesh(obj)
    mark = _mark_layer(bm, False)
    islands = _islands(bm, uv, True, mark)
    stacks = _island_records(islands, uv)
    if not stacks:
        raise UVOverlapError("No UV islands overlap")
    # A new custom layer drops the face references the islands were built from.
    indexed = []
    for stack in stacks:
        stack.sort(key=lambda record: record["bottom"])
        indexed.append([face.index for record in stack[1:] for face in record["faces"]])
    mark = _mark_layer(bm, True)
    bm.faces.ensure_lookup_table()
    moved = []
    for indices in indexed:
        faces = [bm.faces[index] for index in indices]
        _move(faces, uv, -1.0)
        for face in faces:
            face[mark] = 1
            moved.append(face)
    _select_faces(bm, uv, moved)
    bmesh.update_edit_mesh(obj.data)
    return len(moved), len(stacks)


def restore_shifted_uvs(obj):
    bm, uv = _edit_mesh(obj)
    mark = _mark_layer(bm, False)
    if mark is None:
        raise UVOverlapError("No UV islands were shifted")
    faces = [face for face in bm.faces if face[mark]]
    if not faces:
        raise UVOverlapError("No UV islands were shifted")
    _move(faces, uv, 1.0)
    for face in faces:
        face[mark] = 0
    _select_faces(bm, uv, faces)
    bmesh.update_edit_mesh(obj.data)
    return len(faces)


class UV_OT_shift_overlapping_uvs(bpy.types.Operator):
    bl_idname = "uv.shift_work_tools_overlaps"
    bl_label = "Shift Overlaps"
    bl_description = "Move UV islands that sit on top of another island one tile left. The bottom island stays"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == "MESH" and context.mode == "EDIT_MESH"

    def execute(self, context):
        context.tool_settings.mesh_select_mode = (False, False, True)
        try:
            faces, stacks = shift_overlapping_uvs(context.active_object)
        except UVOverlapError as exc:
            self.report({"WARNING"}, str(exc))
            return {"CANCELLED"}
        islands = "stack" if stacks == 1 else "stacks"
        self.report({"INFO"}, f"Shifted {faces} faces on {stacks} {islands}")
        return {"FINISHED"}


class UV_OT_restore_shifted_uvs(bpy.types.Operator):
    bl_idname = "uv.restore_work_tools_overlaps"
    bl_label = "Restore UVs"
    bl_description = "Move the islands shifted for the bake back onto the bottom island"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == "MESH" and context.mode == "EDIT_MESH"

    def execute(self, context):
        context.tool_settings.mesh_select_mode = (False, False, True)
        try:
            faces = restore_shifted_uvs(context.active_object)
        except UVOverlapError as exc:
            self.report({"WARNING"}, str(exc))
            return {"CANCELLED"}
        self.report({"INFO"}, f"Restored {faces} faces")
        return {"FINISHED"}


class VIEW3D_PT_uv_overlaps(bpy.types.Panel):
    bl_label = "UV Overlaps"
    bl_idname = "VIEW3D_PT_work_tools_uv_overlaps"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Work Tools"
    bl_order = 2

    def draw(self, context):
        _draw_uv_overlaps(self.layout, context)


class IMAGE_PT_uv_overlaps(bpy.types.Panel):
    bl_label = "UV Overlaps"
    bl_idname = "IMAGE_PT_work_tools_uv_overlaps"
    bl_space_type = "IMAGE_EDITOR"
    bl_region_type = "UI"
    bl_category = "Work Tools"
    bl_order = 2

    @classmethod
    def poll(cls, context):
        space = context.space_data
        return space is not None and getattr(space, "mode", "") == "UV"

    def draw(self, context):
        _draw_uv_overlaps(self.layout, context)


def _draw_uv_overlaps(layout, context):
    if context.mode != "EDIT_MESH":
        layout.label(text="Edit Mode is required")
        return
    col = layout.column(align=True)
    target = context.active_object
    if target is not None and target.type == "MESH":
        col.label(text=f"Target: {target.name}")
    else:
        col.label(text="Target is the active mesh")
    col.operator(UV_OT_shift_overlapping_uvs.bl_idname, icon="UV")
    col.operator(UV_OT_restore_shifted_uvs.bl_idname, icon="LOOP_BACK")


def draw_object_menu(layout):
    layout.operator(UV_OT_shift_overlapping_uvs.bl_idname, icon="UV")
    layout.operator(UV_OT_restore_shifted_uvs.bl_idname, icon="LOOP_BACK")


def _draw_uv_menu(self, _context):
    self.layout.operator(UV_OT_shift_overlapping_uvs.bl_idname, icon="UV")
    self.layout.operator(UV_OT_restore_shifted_uvs.bl_idname, icon="LOOP_BACK")


_CLASSES = (
    UV_OT_shift_overlapping_uvs,
    UV_OT_restore_shifted_uvs,
    VIEW3D_PT_uv_overlaps,
    IMAGE_PT_uv_overlaps,
)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.IMAGE_MT_uvs.append(_draw_uv_menu)


def unregister():
    bpy.types.IMAGE_MT_uvs.remove(_draw_uv_menu)
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
