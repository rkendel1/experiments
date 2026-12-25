// Minimal WebAssembly host for Node and browsers. `read(offset, length)` returns image bytes; the module imports nothing.
export async function open(wasm, read) {
  const { instance: { exports: x } } = await WebAssembly.instantiate(wasm, {});
  const put = (b) => { const p = x.laya_alloc(b.length) >>> 0; new Uint8Array(x.memory.buffer, p, b.length).set(b); };
  const out = () => new TextDecoder().decode(new Uint8Array(x.memory.buffer, x.laya_out_ptr() >>> 0, x.laya_out_len()));
  const first = await read(0, 16);
  put(await read(0, new DataView(first.buffer, first.byteOffset).getUint32(8, true)));
  if (x.laya_open()) throw new Error(out());
  return {
    memoryBytes: () => x.memory.buffer.byteLength,
    async decide(request) {
      put(new TextEncoder().encode(request));
      if (x.laya_begin()) return out();
      for (let n; (n = x.laya_need());) { const b = read(x.laya_need_offset(), n); put(b instanceof Promise ? await b : b); if (x.laya_feed()) break; }
      return out();
    },
  };
}
