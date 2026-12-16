import { app } from '../../scripts/app.js';

// Saved canvases store widget values by position. 0.2.0 added the samplers'
// `shift` between `scheduler` and `cuda_graph`, so a workflow saved with 0.1.x
// loads its cuda_graph flag into shift (and every later value one slot early):
// ComfyUI then rejects shift=false, and batch_size lands on core_loops. Before
// a graph loads, insert the default shift (1.0) where a boolean sits in its
// slot. Index of shift in widgets_values (seed's control widget included):
const SHIFT_SLOT = {
  PixelArtSampler: 7,
  PixelArtGridSampler: 13,
  PixelArtTilesetSampler: 12,
};

app.registerExtension({
  name: 'PixelArt.MigrateShift',
  beforeConfigureGraph(graph) {
    for (const node of graph?.nodes ?? []) {
      const slot = SHIFT_SLOT[node.type];
      const values = node.widgets_values;
      if (slot !== undefined && Array.isArray(values) && typeof values[slot] === 'boolean') {
        values.splice(slot, 0, 1.0);
      }
    }
  },
});

// Pixel Art Head Sampler's palette_snap was an on/off switch before it became a
// choice of clean-ups: a saved true loads as 'merge' (the default), false as
// 'none'. Index of palette_snap in widgets_values (seed's control included):
const HEAD_SNAP = { type: 'PixelArtHeadSampler', slot: 6 };

app.registerExtension({
  name: 'PixelArt.MigrateHeadSnap',
  beforeConfigureGraph(graph) {
    for (const node of graph?.nodes ?? []) {
      const values = node.widgets_values;
      if (node.type === HEAD_SNAP.type && Array.isArray(values) && typeof values[HEAD_SNAP.slot] === 'boolean') {
        values[HEAD_SNAP.slot] = values[HEAD_SNAP.slot] ? 'merge' : 'none';
      }
    }
  },
});
