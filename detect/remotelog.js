// Ships console output and errors to the dev server's /log endpoint so a phone session
// can be followed live. Active only when served by devserver.py (not on GitHub Pages).
const enabled = !location.hostname.endsWith('github.io');
const queue = [];

function send() {
  if (!queue.length) return;
  const body = JSON.stringify(queue.splice(0));
  fetch('log', { method: 'POST', body, keepalive: true, headers: { 'Content-Type': 'application/json' } }).catch(() => {});
}

const fmt = (a) => (a instanceof Error ? `${a.name}: ${a.message}\n${a.stack}` : typeof a === 'object' ? JSON.stringify(a) : String(a));

export function rlog(level, ...args) {
  if (enabled) queue.push({ level, msg: args.map(fmt).join(' ') });
}

if (enabled) {
  for (const level of ['log', 'info', 'warn', 'error']) {
    const orig = console[level].bind(console);
    console[level] = (...args) => { orig(...args); rlog(level, ...args); };
  }
  addEventListener('error', (e) => rlog('error', `${e.message} @ ${e.filename}:${e.lineno}`));
  addEventListener('unhandledrejection', (e) => rlog('error', 'unhandled rejection:', e.reason));
  addEventListener('pagehide', send);
  setInterval(send, 1000);

  (async () => {
    const adapter = await navigator.gpu?.requestAdapter().catch(() => null);
    rlog('info', 'page load', {
      ua: navigator.userAgent,
      webgpu: !!navigator.gpu,
      adapter: adapter ? `${adapter.info?.vendor} ${adapter.info?.architecture}` : null,
      shaderF16: adapter ? adapter.features.has('shader-f16') : null,
      maxBuffer: adapter?.limits.maxBufferSize,
      screen: `${screen.width}x${screen.height}@${devicePixelRatio}`,
    });
  })();
}
