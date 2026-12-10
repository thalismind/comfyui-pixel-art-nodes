import { app } from '../../scripts/app.js';
import { api } from '../../scripts/api.js';

// The server lists every published release tuple with a downloaded flag.
// Menus mark each option ✓ (a matching file is downloaded) or ⬇ (running the
// workflow downloads it). Serialized widget values stay plain strings so the
// API needs no JavaScript or UI state.
const FIELDS = ['family', 'release', 'weight', 'student'];
const nodes = new Set();
let rows = [];

// Display names for the last menu. The saved value (and the API input, named
// `student`) stays the release name, e.g. student-5-step, so workflows and
// file paths are unchanged: a student is shown as a Turbo model, a teacher
// (Nyx: base) as Regular.
function display(value) {
  if (value === 'teacher' || value === 'base') return 'Regular';
  const m = /^(student|guidance)-(\d+)-step$/.exec(value);
  if (m) return `${m[1] === 'student' ? 'Turbo' : 'Guidance'} ${m[2]}-step`;
  return value;
}

const widget = (node, name) => node.widgets.find(w => w.name === name);

// Cascade: each menu narrows to rows matching the menus before it.
function update(node) {
  let available = rows;
  for (const [i, name] of FIELDS.entries()) {
    const w = widget(node, name);
    const options = [...new Set(available.map(row => row[i]))];
    if (options.length) {
      w.options.values = options;
      if (!options.includes(w.value)) w.value = options[0];
    }
    available = available.filter(row => row[i] === w.value);
  }
  node.setDirtyCanvas?.(true, true);
}

function downloaded(node, i, value) {
  const prefix = FIELDS.slice(0, i).map(name => widget(node, name).value);
  return rows.some(row => row[4] && row[i] === value && prefix.every((v, j) => row[j] === v));
}

async function refresh() {
  const response = await api.fetchApi('/pixel_art/models');
  if (!response.ok) return;
  rows = (await response.json()).rows;
  for (const node of nodes) update(node);
}

api.addEventListener('pixel_art.downloaded', refresh);
api.addEventListener('reconnected', refresh);

app.registerExtension({
  name: 'PixelArt.ModelPicker',
  setup: refresh,
  beforeRegisterNodeDef(type, data) {
    if (data.name !== 'PixelArtModelPicker') return;
    if (!rows.length) rows = data.input.required.family[1].pixel_art_rows;

    const created = type.prototype.onNodeCreated;
    type.prototype.onNodeCreated = function (...args) {
      created?.apply(this, args);
      widget(this, 'student').label = 'model type';
      for (const [i, name] of FIELDS.entries()) {
        const w = widget(this, name);
        const prior = w.callback;
        w.callback = (...args) => { prior?.apply(w, args); update(this); };
        w.options.getOptionLabel = value =>
          value == null ? '' : `${downloaded(this, i, value) ? '✓' : '⬇'} ${i === 3 ? display(value) : value}`;
      }
      // A new node starts on a downloaded file when there is one; loaded
      // graphs overwrite this in onConfigure.
      const first = rows.find(row => row[4]);
      if (first) FIELDS.forEach((name, i) => { widget(this, name).value = first[i]; });
      nodes.add(this);
      update(this);
    };
    const configured = type.prototype.onConfigure;
    type.prototype.onConfigure = function (...args) { configured?.apply(this, args); update(this); };
    const removed = type.prototype.onRemoved;
    type.prototype.onRemoved = function (...args) { removed?.apply(this, args); nodes.delete(this); };
  },
});
