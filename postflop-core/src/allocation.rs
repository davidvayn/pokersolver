//! Opt-in adapter diagnostics. The legacy native runtime does not enable this
//! global allocator; counters measure allocator requests, not process RSS/JS heap.
use serde::Serialize;
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AllocationStats {
    pub enabled: bool,
    pub live_bytes: usize,
    pub peak_bytes: usize,
}

#[cfg(feature = "allocation-tracking")]
mod tracked {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
    pub static LIVE: AtomicUsize = AtomicUsize::new(0);
    pub static PEAK: AtomicUsize = AtomicUsize::new(0);
    pub struct Allocator;
    fn add(n: usize) {
        let live = LIVE.fetch_add(n, SeqCst) + n;
        PEAK.fetch_max(live, SeqCst);
    }
    unsafe impl GlobalAlloc for Allocator {
        unsafe fn alloc(&self, l: Layout) -> *mut u8 {
            let p = System.alloc(l);
            if !p.is_null() {
                add(l.size());
            }
            p
        }
        unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
            let p = System.alloc_zeroed(l);
            if !p.is_null() {
                add(l.size());
            }
            p
        }
        unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
            System.dealloc(p, l);
            LIVE.fetch_sub(l.size(), SeqCst);
        }
        unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
            let q = System.realloc(p, l, n);
            if !q.is_null() {
                if n >= l.size() {
                    add(n - l.size());
                } else {
                    LIVE.fetch_sub(l.size() - n, SeqCst);
                }
            }
            q
        }
    }
}
#[cfg(feature = "allocation-tracking")]
#[global_allocator]
static ALLOCATOR: tracked::Allocator = tracked::Allocator;

pub fn stats() -> AllocationStats {
    #[cfg(feature = "allocation-tracking")]
    {
        use std::sync::atomic::Ordering::SeqCst;
        AllocationStats {
            enabled: true,
            live_bytes: tracked::LIVE.load(SeqCst),
            peak_bytes: tracked::PEAK.load(SeqCst),
        }
    }
    #[cfg(not(feature = "allocation-tracking"))]
    {
        AllocationStats {
            enabled: false,
            live_bytes: 0,
            peak_bytes: 0,
        }
    }
}
pub fn reset_peak() {
    #[cfg(feature = "allocation-tracking")]
    {
        use std::sync::atomic::Ordering::SeqCst;
        tracked::PEAK.store(tracked::LIVE.load(SeqCst), SeqCst);
    }
}
