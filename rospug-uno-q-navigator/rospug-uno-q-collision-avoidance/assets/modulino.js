// Modulino MCU telemetry. The graph uses recorded sensor timestamps, not browser arrival time.
const modulinoFaces = {
  happy: [
    '............', '..##....##..', '..##....##..', '..##....##..',
    '............', '.#........#.', '..#......#..', '...######...'
  ],
  blink: [
    '............', '............', '.####..####.', '............',
    '............', '.#........#.', '..#......#..', '...######...'
  ],
  sad: [
    '............', '..##....##..', '..##....##..', '..##....##..',
    '............', '...######...', '..#......#..', '.#........#.'
  ]
};
const faceElement = document.getElementById('modulino-face');
const faceDots = Array.from({length: 96}, () => {
  const dot = document.createElement('span');
  dot.setAttribute('aria-hidden', 'true');
  faceElement.appendChild(dot);
  return dot;
});
const accelCanvas = document.getElementById('modulino-acceleration');
const accelHistory = [];
const ACCEL_WINDOW_MS = 20000;
let lastModulinoUptime = null;
let lastSampleTime = null;
let accelOnline = false;
let lastFace = null;

function renderModulinoFace(face) {
  if (face === lastFace) return;
  lastFace = face;
  const pixels = (modulinoFaces[face] || Array(8).fill('............')).join('');
  faceDots.forEach((dot, index) => dot.classList.toggle('lit', pixels[index] === '#'));
  faceElement.classList.toggle('sad', face === 'sad');
  faceElement.setAttribute('aria-label', face === 'offline' ? 'Matrix offline' : `Matrix ${face} face`);
}

function updateModulino(data, uptime) {
  const matrixOnline = data.matrix === true;
  const buzzerOnline = data.buzzer === true;
  accelOnline = data.movement === true;
  const face = matrixOnline && modulinoFaces[data.face] ? data.face : 'offline';
  renderModulinoFace(face);

  document.getElementById('modulino-matrix-status').textContent =
    matrixOnline ? (face === 'sad' ? 'Sad' : face === 'blink' ? 'Blinking' : 'Happy') : 'Offline';
  document.getElementById('modulino-buzzer-status').textContent =
    buzzerOnline ? (data.alarm ? 'Low battery alert' : 'Ready') : 'Offline';
  const buttonsOnline = data.buttons === true;
  const pressed = buttonsOnline && Array.isArray(data.button_pressed) ? data.button_pressed : [];
  document.getElementById('modulino-buttons-status').textContent = buttonsOnline ? 'Ready' : 'Offline';
  ['a', 'b', 'c'].forEach((name, index) => {
    document.getElementById(`modulino-button-${name}`).classList.toggle('pressed', Boolean(pressed[index]));
  });
  const battery = document.getElementById('modulino-battery-badge');
  battery.textContent = data.battery_known ? (data.battery_low ? 'Low battery' : 'Battery OK') : 'Battery unknown';
  battery.className = `badge ${data.battery_low ? 'battery-low' : data.battery_known ? 'armed' : 'locked'}`;

  const movementBadge = document.getElementById('modulino-movement-badge');
  const movementAddress = Number(data.movement_address || 0);
  movementBadge.textContent = accelOnline
    ? `Live · 0x${movementAddress.toString(16).toUpperCase()}`
    : 'Offline';
  movementBadge.className = `badge ${accelOnline ? 'armed' : 'locked'}`;

  if (Number.isFinite(uptime)) {
    // A new MCU boot starts a new recording. Ignore older dashboard snapshots.
    if (lastModulinoUptime !== null && uptime < lastModulinoUptime - 2000) {
      accelHistory.length = 0;
      lastSampleTime = null;
    }
    lastModulinoUptime = Math.max(uptime, lastModulinoUptime || 0);
    if (accelHistory.length === 0 && lastSampleTime === null) lastModulinoUptime = uptime;
  }

  for (const sample of accelOnline && Array.isArray(data.samples) ? data.samples : []) {
    if (!Array.isArray(sample) || sample.length !== 4 || !sample.every(Number.isFinite)) continue;
    if (lastSampleTime !== null && sample[0] <= lastSampleTime) continue;
    lastSampleTime = sample[0];
    accelHistory.push(sample);
  }
  const windowEnd = Math.max(lastModulinoUptime || 0, lastSampleTime || 0);
  while (accelHistory.length && accelHistory[0][0] < windowEnd - ACCEL_WINDOW_MS) {
    accelHistory.shift();
  }
  const latest = accelOnline && accelHistory.length && windowEnd - lastSampleTime < 1000
    ? accelHistory[accelHistory.length - 1] : null;
  ['x', 'y', 'z'].forEach((axis, i) => {
    document.getElementById(`modulino-${axis}`).textContent = latest ? `${latest[i + 1].toFixed(2)} g` : '—';
  });
  document.getElementById('modulino-sample-status').textContent = latest
    ? 'Samples collected on the MCU approximately 20 times per second.'
    : (accelOnline ? 'Movement found; waiting for its first acceleration sample.' : 'Waiting for Modulino Movement samples.');
  drawModulinoAcceleration();
}

function drawModulinoAcceleration() {
  const bounds = accelCanvas.getBoundingClientRect();
  if (!bounds.width || !bounds.height) return;
  const ratio = Math.min(window.devicePixelRatio || 1, 2);
  const width = bounds.width;
  const height = bounds.height;
  accelCanvas.width = Math.round(width * ratio);
  accelCanvas.height = Math.round(height * ratio);
  const ctx = accelCanvas.getContext('2d');
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  const left = 39, right = width - 12, top = 12, bottom = height - 28;
  const end = Math.max(lastModulinoUptime || 0, lastSampleTime || 0);
  const start = end - ACCEL_WINDOW_MS;
  const maxAbs = Math.max(2, ...accelHistory.flatMap(s => s.slice(1).map(Math.abs)));
  const scale = Math.ceil(maxAbs / 2) * 2;
  const toX = t => left + (t - start) / ACCEL_WINDOW_MS * (right - left);
  const toY = v => top + (scale - v) / (2 * scale) * (bottom - top);

  ctx.font = '11px system-ui, sans-serif';
  ctx.fillStyle = '#8fa8a0';
  ctx.textAlign = 'right';
  for (const tick of [-scale, -scale / 2, 0, scale / 2, scale]) {
    const y = toY(tick);
    ctx.strokeStyle = tick === 0 ? '#52685f' : '#253b36';
    ctx.beginPath(); ctx.moveTo(left, y); ctx.lineTo(right, y); ctx.stroke();
    ctx.fillText(`${tick} g`, left - 5, y + 4);
  }
  ctx.textAlign = 'center';
  for (let seconds = -20; seconds <= 0; seconds += 5) {
    const x = toX(end + seconds * 1000);
    ctx.strokeStyle = '#253b36';
    ctx.beginPath(); ctx.moveTo(x, top); ctx.lineTo(x, bottom); ctx.stroke();
    ctx.textAlign = seconds === -20 ? 'left' : seconds === 0 ? 'right' : 'center';
    ctx.fillText(seconds === 0 ? 'Now' : `${seconds}s`, x, height - 8);
  }
  ctx.save();
  ctx.beginPath(); ctx.rect(left, top, right - left, bottom - top); ctx.clip();
  ['#66f2bc', '#68b9fa', '#ffca6a'].forEach((color, axis) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    let previous = null;
    for (const sample of accelHistory) {
      const x = toX(sample[0]), y = toY(sample[axis + 1]);
      if (!previous || sample[0] - previous[0] > 250) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
      previous = sample;
    }
    ctx.stroke();
  });
  ctx.restore();
  if (!accelOnline || !accelHistory.length) {
    ctx.fillStyle = '#8fa8a0';
    ctx.textAlign = 'center';
    ctx.fillText(accelOnline ? 'Waiting for acceleration samples' : 'Modulino Movement is offline', (left + right) / 2, (top + bottom) / 2);
  }
}
window.addEventListener('resize', drawModulinoAcceleration);
updateModulino({});
