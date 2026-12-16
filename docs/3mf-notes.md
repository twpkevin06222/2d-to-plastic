# Bambu 3MF notes

Findings derived from `tests/fixtures/bambu_reference.3mf`: saved by Bambu Studio 02.09.01.70
(printer: Bambu Lab H2S) after importing our `two_part_plain.3mf` (two 10 mm cubes) and putting
one cube on each of two filaments.

## Package structure

```
[Content_Types].xml                  Default rels, model, png, gcode
_rels/.rels                          3dmodel -> /3D/3dmodel.model (+ thumbnail relationships)
3D/3dmodel.model                     the assembly object and the build item
3D/_rels/3dmodel.model.rels          3dmodel -> /3D/Objects/object_3.model
3D/Objects/object_3.model            the part meshes
Metadata/model_settings.config       XML: object/part names, part -> filament ("extruder")
Metadata/project_settings.config     JSON, 636 keys: printer, process and filament settings
Metadata/plate_1.png, plate_1_small.png, plate_no_light_1.png, top_1.png, pick_1.png
Metadata/plate_1.json                bbox and plate summary of the last slice preview
Metadata/slice_info.config           client type and version
Metadata/cut_information.xml         cut tool state
Metadata/filament_sequence.json      per-plate filament order (empty)
```

## `3D/3dmodel.model`

- `<model unit="millimeter" xmlns:p="…/production/2015/06" requiredextensions="p">`, plus
  `<metadata name="Application">BambuStudio-02.09.01.70</metadata>` and
  `<metadata name="BambuStudio:3mfVersion">1</metadata>` (other metadata are empty strings).
- One `<object id="3" type="model">` with `<components>`; each
  `<component p:path="/3D/Objects/object_3.model" objectid="1|2" transform="…"/>` is one part.
  Bambu re-centred each cube on its own origin and moved it with the component transform
  (`… -5 0 5` and `… 5 0 5`).
- `<build><item objectid="3" transform="1 0 0 0 1 0 0 0 1 170 160 0" printable="1"/>`: the
  object sits at the bed centre (H2S `printable_area` is 340 × 320) with its base on z = 0.
- `p:UUID` attributes on objects, components, build and item.

## `3D/Objects/object_3.model`

Same root and namespaces; `<object id="1">` and `<object id="2">` each carry a `<mesh>` (110
triangles each, as written by us: Bambu kept the triangles).

## `Metadata/model_settings.config`: part → filament

```xml
<object id="3">
  <metadata key="name" value="model"/>
  <metadata key="extruder" value="1"/>
  <part id="1" subtype="normal_part">
    <metadata key="name" value="model"/>
    <metadata key="extruder" value="2"/>      <!-- 1-based filament slot -->
  </part>
  <part id="2" subtype="normal_part"> … <metadata key="extruder" value="1"/> </part>
</object>
```

`part id` is the component's `objectid` in the objects file. The reference also has a `matrix`,
`source_*` and `mesh_stat` per part, and `<plate>` and `<assemble>` sections.

## `Metadata/project_settings.config`: filament colours

JSON; every per-filament key is a list with one entry per filament (50 such keys here):

```json
"filament_colour":       ["#161616", "#FFFFFF"],
"filament_multi_colour": ["#161616", "#FFFFFF"],
"filament_settings_id":  ["Bambu PLA Basic @BBL H2S", "Bambu PLA Matte @BBL H2S"],
"from": "project", "name": "project_settings", "version": "02.09.01.70"
```

The import did not take our `basematerials` colours: the filaments were Bambu's black and white.

## What our `bambu_3mf` writes

Kept: the two model files with the production-extension link, `Application` and `3mfVersion`
metadata, UUIDs, the build item at `BED_CENTER_MM` (170, 160), per-part `name` and `extruder`,
and in project settings only `from`, `name`, `version`, `filament_colour`,
`filament_multi_colour` and `filament_settings_id` (`Bambu PLA Basic @BBL H2S` for every slot).

Left out: thumbnails, `plate_1.json`, `slice_info.config`, `cut_information.xml`,
`filament_sequence.json`, the `<plate>` and `<assemble>` sections, part `matrix`/`source_*`/
`mesh_stat`, and the other ~630 project settings. Part meshes keep their print-frame coordinates
with identity component transforms.

**Unverified:** whether Bambu Studio accepts this cut-down project settings file (it might ignore
it, ask about it, or fill missing keys from the current presets). If it does not, fall back to
copying the reference's `project_settings.config` and overwriting the per-filament lists.

## Plain 3MF (standard core spec only)

- Package: `[Content_Types].xml`, `_rels/.rels` (one 3dmodel relationship), `3D/3dmodel.model`.
- `<model unit="millimeter">`; `<basematerials id="1">` holds one `<base displaycolor="#RRGGBBFF">`
  per part.
- Part *i* is `<object id="i+2" type="model" pid="1" pindex="i">` with its own closed mesh.
- One assembly `<object>` lists every part as a `<component>`; the single `<build><item>` points at
  it. Bambu Studio imports it as one object with two parts.
