//! One C ABI for WebAssembly hosts and native embedders. The module imports nothing; the host copies in what it asks for:
//!   laya_open(head) -> 0 ok; laya_begin(request) -> 0 ok; while laya_need() != 0 { laya_feed(bytes at laya_need_offset()) };
//!   then read laya_out_ptr/laya_out_len. Buffers come from laya_alloc and are owned by the module once passed in.
//! Natively, state is per thread: each thread that calls has its own engine.
use crate::{render_error, Engine, Session};
use std::cell::RefCell;

#[derive(Default)]
struct State { engine: Option<Engine>, session: Option<Session>, buf: Vec<u8>, out: String }
thread_local!(static S: RefCell<State> = RefCell::default());

/// Reuses one buffer: its address is valid until the next call.
#[no_mangle]
pub extern "C" fn laya_alloc(len: usize) -> *mut u8 { S.with_borrow_mut(|s| { s.buf.resize(len, 0); s.buf.as_mut_ptr() }) }
fn act(f: impl FnOnce(&mut State) -> Result<(), String>) -> i32 { S.with_borrow_mut(|s| match f(s) { Ok(()) => 0, Err(e) => { s.session = None; s.out = render_error(&e); 1 } }) }
#[no_mangle]
pub extern "C" fn laya_open() -> i32 { act(|s| { s.engine = Some(Engine::open(&s.buf)?); s.buf = vec![]; Ok(()) }) }
/// Threads per decision (default 1; WebAssembly stays at 1).
#[no_mangle]
pub extern "C" fn laya_threads(n: usize) { if cfg!(not(target_arch = "wasm32")) { S.with_borrow_mut(|s| if let Some(e) = &mut s.engine { e.threads = n.clamp(1, 64) }) } }
#[no_mangle]
pub extern "C" fn laya_begin() -> i32 { act(|s| { s.session = None; s.session = Some(Session::new(s.engine.as_ref().ok_or("not open")?, &s.buf)?); Ok(()) }) }
fn need() -> (usize, usize) { S.with_borrow(|s| s.engine.as_ref().zip(s.session.as_ref()).and_then(|(e, x)| x.need(e)).map_or((0, 0), |r| (r.start, r.len()))) }
#[no_mangle]
pub extern "C" fn laya_need() -> usize { need().1 }
#[no_mangle]
pub extern "C" fn laya_need_offset() -> usize { need().0 }
#[no_mangle]
pub extern "C" fn laya_feed() -> i32 {
    act(|s| { let (e, x) = s.engine.as_ref().zip(s.session.as_mut()).ok_or("no decision begun")?; x.feed(e, &s.buf)?; if x.need(e).is_none() { s.out = x.result(); s.session = None } Ok(()) })
}
#[no_mangle]
pub extern "C" fn laya_out_ptr() -> *const u8 { S.with_borrow(|s| s.out.as_ptr()) }
#[no_mangle]
pub extern "C" fn laya_out_len() -> usize { S.with_borrow(|s| s.out.len()) }
