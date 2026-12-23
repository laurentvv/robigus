//! VRAM in use by every program together, as Windows counts it.
//!
//! The driver's memory budget is what Windows would like to give this process: it stays near the whole card while another
//! program (a Blender render) holds several GiB, and the allocations that rely on it are then refused.

/// Bytes of dedicated memory in use on the adapter `luid` (`VkPhysicalDeviceIDProperties::deviceLUID`), all processes
/// included. `None` when Windows does not say.
#[cfg(windows)]
pub(crate) fn dedicated_in_use(luid: [u8; 8]) -> Option<u64> {
    use std::sync::Mutex;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Item {
        name: *const u16,
        status: u32,
        large: i64,
    }
    #[link(name = "pdh")]
    extern "system" {
        fn PdhOpenQueryW(source: *const u16, user: usize, query: *mut isize) -> u32;
        fn PdhAddEnglishCounterW(query: isize, path: *const u16, user: usize, counter: *mut isize) -> u32;
        fn PdhCollectQueryData(query: isize) -> u32;
        fn PdhGetFormattedCounterArrayW(counter: isize, format: u32, size: *mut u32, count: *mut u32, items: *mut Item) -> u32;
    }
    const PDH_FMT_LARGE: u32 = 0x400;
    const PDH_MORE_DATA: u32 = 0x8000_07D2;

    // The query stays open: opening it is the slow part.
    static QUERY: Mutex<Option<Option<(isize, isize)>>> = Mutex::new(None);
    let mut query = QUERY.lock().unwrap_or_else(|e| e.into_inner());
    let (q, counter) = (*query.get_or_insert_with(|| {
        let path: Vec<u16> = "\\GPU Adapter Memory(*)\\Dedicated Usage\0".encode_utf16().collect();
        let (mut q, mut c) = (0isize, 0isize);
        // SAFETY: valid out pointers and a NUL-terminated path; the handles are only used under the lock.
        let ok = unsafe { PdhOpenQueryW(std::ptr::null(), 0, &mut q) == 0 && PdhAddEnglishCounterW(q, path.as_ptr(), 0, &mut c) == 0 };
        ok.then_some((q, c))
    }))?;
    // Names look like `luid_0x00000000_0x000151B8_phys_0`.
    let low = u32::from_le_bytes(luid[..4].try_into().ok()?);
    let high = u32::from_le_bytes(luid[4..].try_into().ok()?);
    let prefix = format!("luid_0x{high:08x}_0x{low:08x}_");
    // SAFETY: the buffer is 8-byte aligned and as large as PDH asked for; the names it returns point into that buffer
    // and end with a NUL.
    unsafe {
        if PdhCollectQueryData(q) != 0 {
            return None;
        }
        let (mut size, mut count) = (0u32, 0u32);
        if PdhGetFormattedCounterArrayW(counter, PDH_FMT_LARGE, &mut size, &mut count, std::ptr::null_mut()) != PDH_MORE_DATA {
            return None;
        }
        let mut buf = vec![0u64; (size as usize).div_ceil(8)];
        let items = buf.as_mut_ptr().cast::<Item>();
        if PdhGetFormattedCounterArrayW(counter, PDH_FMT_LARGE, &mut size, &mut count, items) != 0 {
            return None;
        }
        let mut used = None;
        for item in std::slice::from_raw_parts(items, count as usize) {
            let len = (0..).take_while(|&i| *item.name.add(i) != 0).count();
            let name = String::from_utf16_lossy(std::slice::from_raw_parts(item.name, len)).to_ascii_lowercase();
            if item.status <= 1 && name.starts_with(&prefix) {
                used = Some(used.unwrap_or(0) + item.large.max(0) as u64);
            }
        }
        used
    }
}

#[cfg(not(windows))]
pub(crate) fn dedicated_in_use(_luid: [u8; 8]) -> Option<u64> {
    None
}

/// Free VRAM from the driver's figure `budget_free` and what all programs use out of `total`.
///
/// The desktop's own memory (about 1 GiB, which Windows moves out when a program needs it) is already taken off the
/// budget: 512 MiB of it are not taken off twice, so an idle PC keeps the driver's figure.
pub(crate) fn free_with_others(budget_free: u64, total: u64, in_use: Option<u64>) -> u64 {
    match in_use {
        Some(used) => budget_free.min(total.saturating_sub(used).saturating_add(512 << 20)),
        None => budget_free,
    }
}

#[cfg(test)]
mod tests {
    use super::free_with_others;

    #[test]
    fn another_program_on_the_gpu_lowers_the_free_vram() {
        const MIB: u64 = 1 << 20;
        // Idle desktop: the driver's figure. Blender with 4.2 GiB: what is really left, not the 13.4 GiB of the driver.
        assert_eq!(free_with_others(15223 * MIB, 16368 * MIB, Some(1450 * MIB)), 15223 * MIB);
        assert_eq!(free_with_others(13430 * MIB, 16368 * MIB, Some(5680 * MIB)), 11200 * MIB);
        assert_eq!(free_with_others(13430 * MIB, 16368 * MIB, None), 13430 * MIB);
        assert_eq!(free_with_others(1000 * MIB, 16368 * MIB, Some(20000 * MIB)), 512 * MIB);
    }
}
