# Rendering notes

## The contract with the rest of the pipeline
* Scene coordinates map to pixels by a **single uniform affine transform**. Affine maps preserve
  straight lines and which pairs of segments cross, so the crossing answers computed from
  `spec.positions` are true of the drawn picture. A test asserts this on generated scenes.
* Images are `<images_dir>/<scene_id>.png`; a twin scene's id ends in `-tw`.
* Every node and link gets a bounding box: node id for a node, `"u-v"` for a link
  (`schemas.edge_ref`). The ablation gate paints these out, so a misplaced box is a silently
  invalid item. A test asserts every box lands on drawn ink.
* Twins copy their base scene's positions, so the two images differ only where the link changed.

## Why there is a layout *search*
A force-directed layout optimises edge length, not readability, and will happily park a node on top
of an unrelated link. A reader then sees a junction the graph does not contain, and the item is
unanswerable however good the model is. So candidate placements are scored for
nodes overlapping, links passing through non-incident nodes, number labels colliding, and
shallow crossings; the best is kept, and a short relaxation pass pushes nodes off links they do not
belong to. Measured on 90 generated scenes: easy and medium reach 100% clean, hard about 80%; the
rest are rejected by the legibility gate rather than shipped.

The canvas grows with node count (capped), because a 25-node diagram on a fixed sheet is a thicket
no layout can rescue, and shrinking nodes instead would make labels unreadable. The cap exists
because vision models bill by image area.

## Known limitations
* A link's evidence box is the axis-aligned box around the segment. For a long diagonal that is a
  large rectangle, so ablation removes more than strictly necessary. This makes the ablation test
  conservative (it can only over-remove, never under-remove), and the gate rejects a box covering
  more than 90% of the image.
* Twin scenes inherit their base's layout. A twin that *adds* a link can place that new link across
  a node, which the base layout never had to avoid. The legibility gate catches these and the pair
  is dropped - about 2% of items in a typical medium run.
