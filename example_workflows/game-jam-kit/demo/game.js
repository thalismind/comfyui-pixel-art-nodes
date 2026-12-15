// Game-jam kit demo: one atlas + manifest from Pixel Art Asset Pack Export drives the whole game.
// Hero: the turnaround views (walking) and the idle loop (standing). Enemies: idle loops, tiers 2 and 3 are the
// Enemy Tiers loops. Torches: the flame loop. Pickups: the item set; the inventory bar uses the item slots.
// Map: the 16 corner Wang tiles, chosen per cell from the material at its four corners. HUD: the 9-patch panel and
// frame, sliced at runtime with the manifest's insets. No build step, no external hosts.
"use strict";

const PACKS = [
  { key: "haunted_forest", dir: "assets/haunted-forest" },
  { key: "desert_ruins", dir: "assets/desert-ruins" },
];
const COLS = 12, ROWS = 8, T = 32, HUD = 40;
const W = COLS * T;
const SLOT = 38;
const params = new URLSearchParams(location.search);
const canvas = document.getElementById("game");
const ctx = canvas.getContext("2d");
const keys = new Set();

let game = null;
let packIndex = Math.max(0, PACKS.findIndex((p) => p.key === params.get("theme")));
let auto = params.get("auto") === "1";
let seed = Number(params.get("seed") || 1);

function rng(s) { // mulberry32
  return () => {
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

async function loadPack(i) {
  const { key, dir } = PACKS[i];
  const manifest = (window.ASSET_PACKS || {})[key];
  if (!manifest) throw new Error(`no manifest for ${key}: is ${dir}/manifest.js there?`);
  const img = new Image();
  img.src = `${dir}/${manifest.image}`;
  await img.decode();
  const byName = new Map(manifest.assets.map((a) => [a.name, a]));
  const of = (group, kind) => manifest.assets.filter((a) => a.group === group && a.kind === kind);
  return { manifest, img, byName, of };
}

function frameAt(asset, time) {
  const n = asset.frames.length;
  return asset.frames[n > 1 ? Math.floor(time * (asset.fps || 6)) % n : 0];
}

function blit(pack, f, x, y, alpha = 1) {
  if (alpha !== 1) ctx.globalAlpha = alpha;
  ctx.drawImage(pack.img, f.x, f.y, f.w, f.h, Math.round(x), Math.round(y), f.w, f.h);
  if (alpha !== 1) ctx.globalAlpha = 1;
}

// 9-slice: corners 1:1 (times scale), edges and centre stretched with nearest sampling.
function nine(pack, asset, x, y, w, h, s = 2) {
  const f = asset.frames[0];
  const [l, t, r, b] = asset.insets;
  const sx = [f.x, f.x + l, f.x + f.w - r], sw = [l, f.w - l - r, r];
  const sy = [f.y, f.y + t, f.y + f.h - b], sh = [t, f.h - t - b, b];
  const dx = [x, x + l * s, x + w - r * s], dw = [l * s, w - (l + r) * s, r * s];
  const dy = [y, y + t * s, y + h - b * s], dh = [t * s, h - (t + b) * s, b * s];
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) {
      if (sw[j] > 0 && sh[i] > 0 && dw[j] > 0 && dh[i] > 0) {
        ctx.drawImage(pack.img, sx[j], sy[i], sw[j], sh[i], dx[j], dy[i], dw[j], dh[i]);
      }
    }
  }
}

function text(str, x, y, colour = "#f4ecd8", align = "left") {
  ctx.font = "bold 8px monospace";
  ctx.textAlign = align;
  ctx.textBaseline = "middle";
  ctx.fillStyle = "rgba(0,0,0,0.6)";
  ctx.fillText(str, x + 1, y + 1);
  ctx.fillStyle = colour;
  ctx.fillText(str, x, y);
}

// The map: material at every tile corner (1 = the tileset's first material), a winding path of the second one.
function makeMap(pack, rand) {
  const V = Array.from({ length: ROWS + 1 }, () => new Array(COLS + 1).fill(1));
  let r = 2 + Math.floor(rand() * (ROWS - 4));
  for (let c = 0; c <= COLS; c++) {
    V[r][c] = V[r + 1][c] = 0;
    if (rand() < 0.45) r = Math.min(ROWS - 2, Math.max(1, r + (rand() < 0.5 ? -1 : 1)));
    V[r][c] = V[r + 1][c] = 0;
  }
  for (let k = 0; k < 2; k++) { // a clearing or two
    const cr = 1 + Math.floor(rand() * (ROWS - 2)), cc = 1 + Math.floor(rand() * (COLS - 2));
    V[cr][cc] = V[cr][cc + 1] = V[cr + 1][cc] = V[cr + 1][cc + 1] = 0;
  }
  const tiles = pack.of("tiles", "tileset")[0];
  const layer = document.createElement("canvas");
  layer.width = W;
  layer.height = ROWS * T;
  const lc = layer.getContext("2d");
  for (let y = 0; y < ROWS; y++) {
    for (let x = 0; x < COLS; x++) {
      const i = V[y][x] + 2 * V[y][x + 1] + 4 * V[y + 1][x + 1] + 8 * V[y + 1][x];
      const f = tiles.frames[i];
      lc.drawImage(pack.img, f.x, f.y, f.w, f.h, x * T, y * T, T, T);
    }
  }
  return layer;
}

function newGame(pack) {
  const rand = rng(seed);
  const map = makeMap(pack, rand);
  const items = pack.of("items", "sprites");
  const hero = { x: W / 2, y: HUD + ROWS * T - 20, dir: "front", moving: false, step: 0, hurt: 0 };
  const taken = [[hero.x, hero.y]];
  const free = (pad) => {
    for (let n = 0; n < 200; n++) {
      const x = 24 + rand() * (W - 48), y = HUD + 36 + rand() * (ROWS * T - 56);
      if (taken.every(([a, b]) => Math.hypot(a - x, b - y) > pad)) { taken.push([x, y]); return [x, y]; }
    }
    return [24 + rand() * (W - 48), HUD + 36 + rand() * (ROWS * T - 56)];
  };
  const pickups = items.map((a, i) => { const [x, y] = free(40); return { asset: a, x, y, phase: i, got: false }; });
  const loops = pack.of("enemies", "animation");
  const base = loops.filter((a) => a.name.endsWith("_idle"));
  const tiers = loops.filter((a) => !a.name.endsWith("_idle"));
  const chosen = [...base, ...tiers.sort(() => rand() - 0.5).slice(0, 2)];
  const enemies = chosen.map((a, i) => {
    const [x, y] = free(48);
    return { asset: a, x, y, x0: x, vx: (rand() < 0.5 ? -1 : 1) * (8 + rand() * 10), phase: rand() * 3 };
  });
  const torch = pack.byName.get("torch");
  const torches = [[T * 1.5, HUD + 22], [W - T * 1.5, HUD + 22], [W / 2, HUD + 22]].map(([x, y]) => ({ x, y }));
  const bar = Math.ceil(items.length / Math.floor((W - 4) / SLOT));
  const H = HUD + ROWS * T + bar * SLOT + 8;
  return { pack, map, hero, pickups, enemies, torch, torches, H, time: 0, hits: 0, last: null };
}

function resize() {
  const H = game.H;
  const fit = Math.floor(Math.min((innerWidth - 32) / W, (innerHeight - 90) / H));
  const s = Number(params.get("scale")) || Math.max(1, Math.min(4, fit));
  canvas.width = W * s;
  canvas.height = H * s;
  ctx.setTransform(s, 0, 0, s, 0, 0);
  ctx.imageSmoothingEnabled = false;
}

function update(dt) {
  const g = game, h = g.hero;
  g.time += dt;
  let dx = 0, dy = 0;
  if (keys.has("ArrowLeft") || keys.has("a")) dx -= 1;
  if (keys.has("ArrowRight") || keys.has("d")) dx += 1;
  if (keys.has("ArrowUp") || keys.has("w")) dy -= 1;
  if (keys.has("ArrowDown") || keys.has("s")) dy += 1;
  if (auto && !dx && !dy) { // walk to the nearest pickup left
    const left = g.pickups.filter((p) => !p.got);
    if (left.length) {
      left.sort((a, b) => Math.hypot(a.x - h.x, a.y - h.y) - Math.hypot(b.x - h.x, b.y - h.y));
      const t = left[0];
      if (Math.abs(t.x - h.x) > 2) dx = Math.sign(t.x - h.x); else dy = Math.sign(t.y - h.y);
    }
  }
  h.moving = !!(dx || dy);
  if (h.moving) {
    const len = Math.hypot(dx, dy), speed = 60;
    h.x = Math.min(W - 12, Math.max(12, h.x + (dx / len) * speed * dt));
    h.y = Math.min(HUD + ROWS * T - 4, Math.max(HUD + 26, h.y + (dy / len) * speed * dt));
    h.dir = Math.abs(dx) > Math.abs(dy) ? (dx < 0 ? "left" : "right") : (dy < 0 ? "back" : "front");
    h.step += dt;
  }
  h.hurt = Math.max(0, h.hurt - dt);
  for (const p of g.pickups) {
    if (!p.got && Math.hypot(p.x - h.x, p.y - h.y) < 14) { p.got = true; g.last = p.asset; }
  }
  for (const e of g.enemies) {
    e.x += e.vx * dt;
    if (Math.abs(e.x - e.x0) > 36 || e.x < 16 || e.x > W - 16) e.vx = -e.vx;
    if (!h.hurt && Math.hypot(e.x - h.x, e.y - h.y) < 16) {
      g.hits += 1;
      h.hurt = 1;
      const k = Math.hypot(h.x - e.x, h.y - e.y) || 1;
      h.x = Math.min(W - 12, Math.max(12, h.x + ((h.x - e.x) / k) * 20));
      h.y = Math.min(HUD + ROWS * T - 4, Math.max(HUD + 26, h.y + ((h.y - e.y) / k) * 20));
    }
  }
}

function heroFrame(g) {
  const h = g.hero, pack = g.pack;
  if (!h.moving && h.dir === "front" && pack.byName.has("hero_idle")) return frameAt(pack.byName.get("hero_idle"), g.time);
  const views = pack.byName.get("hero");
  return views.frames.find((f) => f.label === h.dir) || views.frames[0];
}

function shadow(x, y, w) {
  ctx.fillStyle = "rgba(0,0,0,0.28)";
  ctx.beginPath();
  ctx.ellipse(Math.round(x), Math.round(y), w, 3, 0, 0, Math.PI * 2);
  ctx.fill();
}

function draw() {
  const g = game, pack = g.pack, H = g.H;
  ctx.fillStyle = "#14121a";
  ctx.fillRect(0, 0, W, H);
  ctx.drawImage(g.map, 0, HUD);
  const sprites = [];
  for (const t of g.torches) sprites.push({ y: t.y, draw: () => blit(pack, frameAt(g.torch, g.time), t.x - 16, t.y - 30) });
  for (const p of g.pickups) {
    if (p.got) continue;
    const bob = Math.round(Math.sin(g.time * 3 + p.phase) * 1.5);
    sprites.push({ y: p.y, draw: () => { shadow(p.x, p.y, 7); blit(pack, p.asset.frames[0], p.x - 16, p.y - 26 + bob); } });
  }
  for (const e of g.enemies) {
    sprites.push({ y: e.y, draw: () => { shadow(e.x, e.y, 9); blit(pack, frameAt(e.asset, g.time + e.phase), e.x - 16, e.y - 30); } });
  }
  const h = g.hero;
  sprites.push({ y: h.y, draw: () => {
    shadow(h.x, h.y, 9);
    const bob = h.moving && Math.floor(h.step * 8) % 2 ? -1 : 0;
    const flash = h.hurt > 0 && Math.floor(h.hurt * 12) % 2;
    blit(pack, heroFrame(g), h.x - 16, h.y - 30 + bob, flash ? 0.35 : 1);
  } });
  sprites.sort((a, b) => a.y - b.y).forEach((s) => s.draw());

  // HUD: the 9-patch panel with the score, a frame with the last pickup, and a button for the next theme
  const panel = pack.byName.get("panel"), frame = pack.byName.get("frame");
  nine(pack, panel, 2, 2, W - 112, HUD - 4);
  const got = g.pickups.filter((p) => p.got).length;
  text(pack.manifest.name || "asset pack", 12, 13);
  text(`items ${got}/${g.pickups.length}   hits ${g.hits}`, 12, 27, "#ffe27a");
  nine(pack, frame, W - 150, 3, 38, 34, 1); // the last item picked up, in the hollow frame
  if (g.last) blit(pack, g.last.frames[0], W - 147, 4);
  nine(pack, panel, W - 106, 6, 102, HUD - 12, 1); // a button is the panel 9-patch at scale 1
  text("T: next theme", W - 55, HUD / 2, "#f4ecd8", "center");

  // inventory bar: every item's slot, dim until picked up
  const per = Math.floor((W - 4) / SLOT), y0 = HUD + ROWS * T + 4;
  g.pickups.forEach((p, i) => {
    const slot = pack.byName.get(`${p.asset.name}_slot`);
    if (!slot) return;
    const x = 2 + (i % per) * SLOT, y = y0 + Math.floor(i / per) * SLOT;
    blit(pack, slot.frames[0], x, y, p.got ? 1 : 0.3);
  });
  if (got === g.pickups.length) {
    nine(pack, panel, W / 2 - 90, HUD + 96, 180, 48);
    text("all items found!", W / 2, HUD + 112, "#ffe27a", "center");
    text("R: new map", W / 2, HUD + 128, "#f4ecd8", "center");
  }
}

async function start(i) {
  packIndex = i;
  const pack = await loadPack(i);
  game = newGame(pack);
  resize();
  const warp = Number(params.get("warp") || 0); // seconds simulated before the first frame (screenshots)
  for (let t = 0; t < warp; t += 1 / 60) update(1 / 60);
}

let prev = performance.now();
function frame(now) {
  const dt = Math.min(0.05, (now - prev) / 1000);
  prev = now;
  if (game) { update(dt); draw(); }
  requestAnimationFrame(frame);
}

addEventListener("keydown", (e) => {
  const k = e.key.length === 1 ? e.key.toLowerCase() : e.key;
  if (k.startsWith("Arrow")) e.preventDefault();
  if (k === "t") start((packIndex + 1) % PACKS.length);
  else if (k === "r") { seed += 1; game = newGame(game.pack); resize(); }
  else if (k === "p") auto = !auto;
  keys.add(k);
});
addEventListener("keyup", (e) => keys.delete(e.key.length === 1 ? e.key.toLowerCase() : e.key));
addEventListener("resize", () => game && resize());
canvas.addEventListener("click", () => canvas.focus());

start(packIndex).then(() => { canvas.focus(); requestAnimationFrame(frame); }).catch((err) => {
  document.querySelector("main p").textContent = String(err);
});
