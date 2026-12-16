# Bambu 3MF notes

Findings derived from `tests/fixtures/bambu_reference.3mf`.

**Status: blocked.** The reference file is not in the repo (and no `.3mf` or Bambu Studio
install exists on the dev machine), so nothing about Bambu's format is recorded yet, and the
`bambu_3mf` export raises `NotImplementedError` rather than guess (CLAUDECODE.md).

## Needed reference

Export from Bambu Studio and commit as `tests/fixtures/bambu_reference.3mf`:

1. New project, add two simple shapes (e.g. a cube and a cylinder), then *Assemble* them
   into one object so they are two parts of one object.
2. Set filament 1 and filament 2 to two clearly different colours, assign one part to each.
3. *File → Save Project As* (an unsliced project `.3mf`, not a sliced plate file).

To be documented from it: package structure, `3D/3dmodel.model` (objects, components, build
items, units), the `Metadata/` files, how a part is linked to a filament/extruder index, and
where filament colours are stored.

## Plain 3MF (written now, standard core spec only)

- Package: `[Content_Types].xml`, `_rels/.rels` (one 3dmodel relationship), `3D/3dmodel.model`.
- `<model unit="millimeter">`; `<basematerials id="1">` holds one `<base displaycolor="#RRGGBBFF">`
  per part.
- Part *i* is `<object id="i+2" type="model" pid="1" pindex="i">` with its own closed mesh.
- One assembly `<object>` lists every part as a `<component>`; the single `<build><item>` points at
  it, so slicers load one object made of N parts.
