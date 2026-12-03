import { app } from '../../scripts/app.js';

// The server supplies installed tuples from its model folders. Keep serialized
// widget values as plain strings so the API needs no JavaScript or UI state.
app.registerExtension({
  name: 'PixelArt.ModelPicker',
  beforeRegisterNodeDef(type, data) {
    if (data.name !== 'PixelArtModelPicker') return;
    const rows = data.input.required.family[1].pixel_art_rows;
    const update = node => {
      let available = rows;
      for (const [i, name] of ['family','release','weight','student'].entries()) {
        const widget = node.widgets.find(w => w.name === name);
        const values = [...new Set(available.map(row => row[i]))];
        widget.options.values = values.length ? values : ['not installed'];
        if (!widget.options.values.includes(widget.value)) widget.value = widget.options.values[0];
        available = available.filter(row => row[i] === widget.value);
      }
    };
    const created = type.prototype.onNodeCreated;
    type.prototype.onNodeCreated = function(...args) {
      created?.apply(this,args);
      for (const w of this.widgets) {
        const prior = w.callback;
        w.callback = (...args) => { prior?.apply(w,args); update(this); };
      }
      update(this);
    };
    const configured = type.prototype.onConfigure;
    type.prototype.onConfigure = function(...args) { configured?.apply(this,args); update(this); };
  }
});
