"""Write a 0-255 number into the green channel of the selected faces.

Only faces with every vertex selected are filled, and only their corners.
The face across a shared edge keeps its own color, so the border stays sharp.
Red and blue on those corners are cleared. Alpha stays as it is.
The number is the sRGB channel, the same 0-255 count a color picker shows.
Byte colors store that byte directly. Float colors are stored as linear,
so the number is converted, otherwise the exported green would not match.
"""

import bpy
import bmesh
from bpy.props import EnumProperty, IntProperty, PointerProperty, StringProperty

# Green byte for each zone. Body is the base mesh. Outfits is clothing.
# Goggles uses the same value as SpikesLegUpperRight.
# Each catalog is (region id, label, parts).
CATALOGS = (
    ("BODY", "Body", (
        ("BODY_HEAD", "Head", (
            ("Head", 255),
            ("Haircut", 147),
            ("EarRight", 168),
            ("EarLeft", 153),
            ("EyeRight", 180),
            ("EyeLeft", 240),
            ("Nose", 183),
            ("UpperNeck", 186),
            ("LowerNeck", 234),
            ("Tongue", 144),
            ("FacialHair", 150),
            ("Goggles", 225),
        )),
        ("BODY_TORSO", "Torso", (
            ("ShoulderRight", 213),
            ("ShoulderLeft", 210),
            ("Chest", 189),
            ("Stomach", 237),
            ("Pelvis", 165),
        )),
        ("BODY_ARMS", "Arms", (
            ("BicepRight", 243),
            ("BicepLeft", 246),
            ("ElbowRight", 219),
            ("ElbowLeft", 198),
            ("WristRight", 195),
            ("WristLeft", 216),
            ("HandRight", 252),
            ("HandLeft", 249),
            ("SpikesArmUpperRight", 177),
            ("SpikesArmLowerRight", 222),
            ("SpikesArmUpperLeft", 204),
            ("SpikesArmLowerLeft", 162),
        )),
        ("BODY_LEGS", "Legs", (
            ("HipRight", 207),
            ("HipLeft", 228),
            ("ShinRight", 171),
            ("ShinLeft", 156),
            ("FootRight", 231),
            ("FootLeft", 192),
            ("SpikesLegUpperRight", 225),
            ("SpikesLegLowerRight", 174),
            ("SpikesLegUpperLeft", 201),
            ("SpikesLegLowerLeft", 159),
        )),
    )),
    ("OUTFITS", "Outfits", (
        ("OUTFIT_GEAR", "Gear", (
            ("Goggles", 225),
            ("ImplantRight", 1),
            ("ImplantLeft", 81),
            ("Scarf", 78),
            ("AugmenticArmRight", 93),
            ("AugmenticArmLeft", 60),
            ("BeltExtraRight", 3),
            ("BeltExtraLeft", 96),
            ("AugmenticLegRight", 99),
            ("AugmenticLegLeft", 45),
        )),
        ("OUTFIT_SUIT", "Suit", (
            ("Collar", 9),
            ("UpperTorso", 69),
            ("LowerTorso", 21),
            ("UpperArmRight", 42),
            ("UpperArmLeft", 18),
            ("LowerArmRight", 15),
            ("LowerArmLeft", 72),
            ("CuffRight", 48),
            ("CuffLeft", 24),
            ("SpouldersRight", 6),
            ("SpouldersLeft", 54),
            ("UpperGloveRight", 51),
            ("UpperGloveLeft", 84),
            ("LowerGloveRight", 12),
            ("LowerGloveLeft", 30),
            ("Belt", 75),
            ("OutfitExtra", 87),
        )),
        ("OUTFIT_FUR", "Fur", (
            ("FurCollar", 27),
            ("FurExtra", 63),
        )),
        ("OUTFIT_LEGS", "Legs", (
            ("PelvisLeg", 102),
            ("UpperLegRight", 57),
            ("UpperLegLeft", 33),
            ("LowerLegRight", 36),
            ("LowerLegLeft", 90),
            ("BootRight", 66),
            ("BootLeft", 39),
        )),
    )),
)


class VertexColorError(Exception):
    """User-facing vertex color failure. The message is shown in the status bar."""


def _srgb_to_linear(value):
    if value <= 0.04045:
        return value / 12.92
    return ((value + 0.055) / 1.055) ** 2.4


def _green_stored(data_type, green):
    unit = green / 255.0
    if data_type == "FLOAT_COLOR":
        return _srgb_to_linear(unit)
    return unit


def _layer_collection(bm, domain, data_type):
    if domain == "POINT":
        layers = bm.verts.layers
    elif domain == "CORNER":
        layers = bm.loops.layers
    else:
        raise VertexColorError("The color attribute has to be on vertices or face corners")
    if data_type == "FLOAT_COLOR":
        return layers.float_color
    if data_type == "BYTE_COLOR":
        return layers.color
    raise VertexColorError("The attribute is not a color")


def _write_green(item, layer, green):
    alpha = item[layer][3]
    item[layer] = (0.0, green, 0.0, alpha)


def _zone_faces(bm):
    # A face is in the zone only when it is fully selected. Painting a shared
    # vertex on both sides is what blends the color across the border.
    return [
        face
        for face in bm.faces
        if not face.hide and all(vert.select for vert in face.verts)
    ]


def assign_vertex_green(mesh, name, green):
    name = name.strip()
    if not name:
        raise VertexColorError("Name the color attribute")
    bm = bmesh.from_edit_mesh(mesh)
    faces = _zone_faces(bm)
    if not faces:
        raise VertexColorError("Select whole faces. A shared vertex alone paints both sides and fades")

    attribute = mesh.color_attributes.get(name)
    created = attribute is None
    if created:
        try:
            layer = bm.loops.layers.color.new(name)
        except RuntimeError as exc:
            raise VertexColorError(str(exc)) from exc
        data_type = "BYTE_COLOR"
        for face in bm.faces:
            for loop in face.loops:
                loop[layer] = (0.0, 0.0, 0.0, 1.0)
    else:
        data_type = attribute.data_type
        domain = attribute.domain
        if domain != "CORNER":
            raise VertexColorError(f"{name} is stored per vertex, so the color always fades. Use a face corner color")
        layer = _layer_collection(bm, domain, data_type).get(name)
        if layer is None:
            raise VertexColorError(f"Could not read {name}")

    stored = _green_stored(data_type, green)
    for face in faces:
        for loop in face.loops:
            _write_green(loop, layer, stored)

    bmesh.update_edit_mesh(mesh)
    written = mesh.color_attributes.get(name)
    if written is not None:
        mesh.color_attributes.active_color = written
    return len(faces), created


def _color_key(color):
    return tuple(int(round(min(1.0, max(0.0, float(color[channel]))) * 255.0)) for channel in range(3))


def _active_vertex(bm):
    history = [element for element in bm.select_history if isinstance(element, bmesh.types.BMVert)]
    if history:
        return history[-1]
    selected = [vert for vert in bm.verts if vert.select and not vert.hide]
    if len(selected) == 1:
        return selected[0]
    if not selected:
        raise VertexColorError("Select a vertex")
    raise VertexColorError("Select the one vertex whose color to match")


def _sample_key(bm, vert, layer, domain):
    if domain == "POINT":
        return _color_key(vert[layer])
    keys = [_color_key(loop[layer]) for loop in vert.link_loops]
    if not keys:
        raise VertexColorError("The vertex is not part of any face")
    if len(set(keys)) == 1:
        return keys[0]
    active_face = bm.faces.active
    if active_face is not None:
        for loop in vert.link_loops:
            if loop.face == active_face:
                return _color_key(loop[layer])
    raise VertexColorError("This vertex has more than one color. Pick one inside the zone")


def _matches(vert, layer, domain, key):
    if domain == "POINT":
        return _color_key(vert[layer]) == key
    return any(_color_key(loop[layer]) == key for loop in vert.link_loops)


def _color_layer(mesh, bm, name):
    name = name.strip()
    if not name:
        raise VertexColorError("Name the color attribute")
    attribute = mesh.color_attributes.get(name)
    if attribute is None:
        raise VertexColorError(f"{name} was not found")
    layer = _layer_collection(bm, attribute.domain, attribute.data_type).get(name)
    if layer is None:
        raise VertexColorError(f"Could not read {name}")
    return layer, attribute.domain


def _green_byte(color):
    return int(round(min(1.0, max(0.0, float(color[1]))) * 255.0))


def _has_green(vert, layer, domain, green):
    if domain == "POINT":
        return _green_byte(vert[layer]) == green
    return any(_green_byte(loop[layer]) == green for loop in vert.link_loops)


def _replace_selection(bm, chosen, active):
    chosen = set(chosen)
    for face in bm.faces:
        face.select = False
    for edge in bm.edges:
        edge.select = False
    for vert in bm.verts:
        vert.select = vert in chosen
    bm.select_history.clear()
    if active is not None and active in chosen:
        bm.select_history.add(active)
    elif chosen:
        bm.select_history.add(next(iter(chosen)))
    bm.select_flush_mode()


def select_same_vertex_color(mesh, name):
    bm = bmesh.from_edit_mesh(mesh)
    layer, domain = _color_layer(mesh, bm, name)
    source = _active_vertex(bm)
    key = _sample_key(bm, source, layer, domain)
    chosen = [vert for vert in bm.verts if not vert.hide and _matches(vert, layer, domain, key)]
    _replace_selection(bm, chosen, source)
    bmesh.update_edit_mesh(mesh)
    return len(chosen), key[1]


def select_green_value(mesh, name, green):
    bm = bmesh.from_edit_mesh(mesh)
    layer, domain = _color_layer(mesh, bm, name)
    chosen = [vert for vert in bm.verts if not vert.hide and _has_green(vert, layer, domain, green)]
    if not chosen:
        raise VertexColorError(f"No vertex has green {green}")
    _replace_selection(bm, chosen, None)
    bmesh.update_edit_mesh(mesh)
    return len(chosen)


def _regions(set_id):
    for key, _label, regions in CATALOGS:
        if key == set_id:
            return regions
    return CATALOGS[0][2]


def _parts_for(set_id, region_id):
    for key, _label, parts in _regions(set_id):
        if key == region_id:
            return parts
    return _regions(set_id)[0][2]


def _region_items(self, _context):
    return [(key, label, "") for key, label, _parts in _regions(self.set)]


def _part_items(self, _context):
    return [(name, f"{name} ({value})", "") for name, value in _parts_for(self.set, self.region)]


def _on_set(self, _context):
    region_id, _label, parts = _regions(self.set)[0]
    self.region = region_id
    self.part = parts[0][0]
    self.green = parts[0][1]


def _on_region(self, _context):
    parts = _parts_for(self.set, self.region)
    self.part = parts[0][0]
    self.green = parts[0][1]


def _on_part(self, _context):
    for name, value in _parts_for(self.set, self.region):
        if name == self.part:
            self.green = value
            return


class VertexColorSettings(bpy.types.PropertyGroup):
    attribute: StringProperty(
        name="Attribute",
        description="Color attribute to write. Created as a byte color if it does not exist",
        default="Color",
    )
    set: EnumProperty(
        name="Set",
        description="Base body or clothing",
        items=(
            ("BODY", "Body", "Base body"),
            ("OUTFITS", "Outfits", "Clothing"),
        ),
        default="BODY",
        update=_on_set,
    )
    region: EnumProperty(
        name="Region",
        description="Part of the chosen set. The part list shows only this region",
        items=_region_items,
        update=_on_region,
    )
    part: EnumProperty(
        name="Part",
        description="Zone name. Picking one fills the green value. The number can still be edited",
        items=_part_items,
        update=_on_part,
    )
    green: IntProperty(
        name="Green",
        description="Green channel from 0 to 255. Fills selected faces. Red and blue are cleared, alpha stays",
        default=255,
        min=0,
        max=255,
    )


class OBJECT_OT_assign_vertex_green(bpy.types.Operator):
    bl_idname = "object.assign_work_tools_vertex_green"
    bl_label = "Assign"
    bl_description = "Fill the green channel on the selected faces. The border stays sharp. Red and blue are cleared, alpha stays"
    bl_options = {"REGISTER", "UNDO"}

    attribute: StringProperty(name="Attribute", default="Color")
    green: IntProperty(name="Green", default=255, min=0, max=255)

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == "MESH" and context.mode == "EDIT_MESH"

    def invoke(self, context, event):
        settings = context.scene.work_tools_vertex_color
        self.attribute = settings.attribute
        self.green = settings.green
        return self.execute(context)

    def execute(self, context):
        try:
            painted, created = assign_vertex_green(
                context.active_object.data,
                self.attribute,
                self.green,
            )
        except VertexColorError as exc:
            self.report({"WARNING"}, str(exc))
            return {"CANCELLED"}
        noun = "face" if painted == 1 else "faces"
        message = f"Green {self.green} on {painted} {noun}"
        if created:
            message = f"Created {self.attribute.strip()}. {message}"
        self.report({"INFO"}, message)
        return {"FINISHED"}


class OBJECT_OT_select_same_vertex_color(bpy.types.Operator):
    bl_idname = "object.select_work_tools_vertex_color"
    bl_label = "Select Same"
    bl_description = "Select every vertex painted with the same color as the active vertex"
    bl_options = {"REGISTER", "UNDO"}

    attribute: StringProperty(name="Attribute", default="Color")

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == "MESH" and context.mode == "EDIT_MESH"

    def invoke(self, context, event):
        self.attribute = context.scene.work_tools_vertex_color.attribute
        return self.execute(context)

    def execute(self, context):
        context.tool_settings.mesh_select_mode = (True, False, False)
        try:
            count, green = select_same_vertex_color(context.active_object.data, self.attribute)
        except VertexColorError as exc:
            self.report({"WARNING"}, str(exc))
            return {"CANCELLED"}
        noun = "vertex" if count == 1 else "vertices"
        self.report({"INFO"}, f"Selected {count} {noun}, green {green}")
        return {"FINISHED"}


class OBJECT_OT_select_green_value(bpy.types.Operator):
    bl_idname = "object.select_work_tools_green_value"
    bl_label = "Select Value"
    bl_description = "Select every vertex whose green channel is the number above"
    bl_options = {"REGISTER", "UNDO"}

    attribute: StringProperty(name="Attribute", default="Color")
    green: IntProperty(name="Green", default=255, min=0, max=255)

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == "MESH" and context.mode == "EDIT_MESH"

    def invoke(self, context, event):
        settings = context.scene.work_tools_vertex_color
        self.attribute = settings.attribute
        self.green = settings.green
        return self.execute(context)

    def execute(self, context):
        context.tool_settings.mesh_select_mode = (True, False, False)
        try:
            count = select_green_value(context.active_object.data, self.attribute, self.green)
        except VertexColorError as exc:
            self.report({"WARNING"}, str(exc))
            return {"CANCELLED"}
        noun = "vertex" if count == 1 else "vertices"
        self.report({"INFO"}, f"Selected {count} {noun}, green {self.green}")
        return {"FINISHED"}


class VIEW3D_PT_vertex_color(bpy.types.Panel):
    bl_label = "Vertex Color"
    bl_idname = "VIEW3D_PT_work_tools_vertex_color"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Work Tools"
    bl_order = 6

    def draw(self, context):
        layout = self.layout
        settings = context.scene.work_tools_vertex_color
        target = context.active_object
        col = layout.column(align=True)
        if target is not None and target.type == "MESH":
            col.label(text=f"Target: {target.name}")
            if len(target.data.color_attributes):
                col.prop_search(settings, "attribute", target.data, "color_attributes", text="Attribute")
            else:
                col.prop(settings, "attribute", text="Attribute")
        else:
            col.label(text="Target is the active mesh")
            col.prop(settings, "attribute", text="Attribute")
        col.prop(settings, "set")
        col.prop(settings, "region")
        col.prop(settings, "part")
        col.prop(settings, "green")
        if context.mode != "EDIT_MESH":
            col.label(text="Select faces in Edit Mode")
        col.operator(OBJECT_OT_assign_vertex_green.bl_idname, icon="GROUP_VCOL")
        col.operator(OBJECT_OT_select_green_value.bl_idname, icon="VERTEXSEL")
        col.operator(OBJECT_OT_select_same_vertex_color.bl_idname, icon="GROUP_VERTEX")


def draw_object_menu(layout):
    layout.operator(OBJECT_OT_assign_vertex_green.bl_idname, icon="GROUP_VCOL")
    layout.operator(OBJECT_OT_select_green_value.bl_idname, icon="VERTEXSEL")
    layout.operator(OBJECT_OT_select_same_vertex_color.bl_idname, icon="GROUP_VERTEX")


_CLASSES = (
    VertexColorSettings,
    OBJECT_OT_assign_vertex_green,
    OBJECT_OT_select_same_vertex_color,
    OBJECT_OT_select_green_value,
    VIEW3D_PT_vertex_color,
)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.work_tools_vertex_color = PointerProperty(type=VertexColorSettings)


def unregister():
    del bpy.types.Scene.work_tools_vertex_color
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
