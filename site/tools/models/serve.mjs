// a small file server for the browser checks: loopback only, and only files inside the given folders
import http from 'node:http'; import fs from 'node:fs'; import path from 'node:path';
const types = { '.js': 'text/javascript', '.json': 'application/json' };

/** page: the HTML at "/". roots: { '/m/': folder, ... }. Returns { url, close }. */
export async function serve(page, roots) {
  const real = Object.entries(roots).map(([k, d]) => [k, fs.realpathSync(d)]);
  const find = url => {
    try {
      const u = decodeURIComponent(url.split('?')[0]), r = real.find(([k]) => u.startsWith(k));
      const f = r && fs.realpathSync(path.join(r[1], u.slice(r[0].length)));
      return f && f.startsWith(r[1] + path.sep) && fs.statSync(f).isFile() ? f : null;
    } catch { return null; }
  };
  const srv = http.createServer((q, a) => {
    if (q.url === '/') { a.setHeader('content-type', 'text/html'); return a.end(page); }
    const f = find(q.url);
    if (!f) { a.statusCode = 404; return a.end(); }
    a.setHeader('content-type', types[path.extname(f)] ?? 'application/octet-stream');
    fs.createReadStream(f).pipe(a);
  });
  await new Promise(r => srv.listen(0, '127.0.0.1', r));
  return { url: `http://127.0.0.1:${srv.address().port}/`, close: () => srv.close() };
}
