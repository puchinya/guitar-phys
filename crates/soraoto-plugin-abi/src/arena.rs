/// Fixed-capacity bump/LIFO arena for `soraoto_alloc` / `soraoto_free`.
/// Guarantees zero dynamic OS allocations and deterministic pointer reuse
/// for LIFO control queries (such as GET_DESCRIPTOR / CONFIGURE).

const ALLOC_STACK_CAP: usize = 512;

#[repr(C, align(64))]
pub struct FixedArena<const BYTES: usize> {
    buf: [u8; BYTES],
    cursor: usize,
    alloc_ptrs: [usize; ALLOC_STACK_CAP],
    alloc_prev: [usize; ALLOC_STACK_CAP],
    alloc_ends: [usize; ALLOC_STACK_CAP],
    alloc_count: usize,
}

impl<const BYTES: usize> FixedArena<BYTES> {
    pub const fn new() -> Self {
        Self {
            buf: [0u8; BYTES],
            cursor: 0,
            alloc_ptrs: [0; ALLOC_STACK_CAP],
            alloc_prev: [0; ALLOC_STACK_CAP],
            alloc_ends: [0; ALLOC_STACK_CAP],
            alloc_count: 0,
        }
    }

    pub fn reset(&mut self) {
        self.cursor = 0;
        self.alloc_count = 0;
    }

    pub fn alloc(&mut self, size: usize, align: usize) -> *mut u8 {
        if size == 0
            || align < 8
            || align > 64
            || !align.is_power_of_two()
            || self.alloc_count >= ALLOC_STACK_CAP
        {
            return core::ptr::null_mut();
        }
        let base = self.buf.as_mut_ptr() as usize;
        let prev = self.cursor;
        let abs = match base.checked_add(prev) {
            Some(v) => v,
            None => return core::ptr::null_mut(),
        };
        let aligned = (abs + align - 1) & !(align - 1);
        let rel = aligned - base;
        let end = match rel.checked_add(size) {
            Some(v) if v <= BYTES => v,
            _ => return core::ptr::null_mut(),
        };
        let idx = self.alloc_count;
        self.alloc_ptrs[idx] = aligned;
        self.alloc_prev[idx] = prev;
        self.alloc_ends[idx] = end;
        self.alloc_count = idx + 1;
        self.cursor = end;
        aligned as *mut u8
    }

    pub fn free(&mut self, ptr: *mut u8, size: usize, align: usize) {
        if ptr.is_null() || size == 0 || align < 8 || align > 64 || self.alloc_count == 0 {
            return;
        }
        let idx = self.alloc_count - 1;
        let base = self.buf.as_ptr() as usize;
        let p = ptr as usize;
        let rel = match p.checked_sub(base) {
            Some(v) => v,
            None => return,
        };
        let end = match rel.checked_add(size) {
            Some(v) => v,
            None => return,
        };
        if self.alloc_ptrs[idx] == p && self.alloc_ends[idx] == end {
            self.cursor = self.alloc_prev[idx];
            self.alloc_count = idx;
        }
    }

    pub fn cursor(&self) -> usize {
        self.cursor
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lifo_alloc_free_restores_cursor() {
        let mut arena: FixedArena<4096> = FixedArena::new();
        let p1 = arena.alloc(17, 16);
        assert!(!p1.is_null());
        assert_eq!((p1 as usize) % 16, 0);
        let p2 = arena.alloc(64, 32);
        assert!(!p2.is_null());
        assert_eq!((p2 as usize) % 32, 0);
        arena.free(p2, 64, 32);
        arena.free(p1, 17, 16);
        assert_eq!(arena.cursor(), 0);
    }
}
