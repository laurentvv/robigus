//! VRAM in use by every program and by the others, as Windows counts it.
//!
//! The driver's memory budget is what Windows would like to give this process: it stays near the whole card while another
//! program (a Blender render) holds several GiB, and the allocations that rely on it are then refused. Once a model
//! fills the card it is the other way round: Windows lowers it by several hundred MiB that nobody uses.

/// Dedicated memory in use on an adapter, in bytes.
#[derive(Clone, Copy)]
pub(crate) struct InUse {
    pub all: u64,
    /// `all` without this process.
    pub others: u64,
}

/// Memory in use on the adapter `luid` (`VkPhysicalDeviceIDProperties::deviceLUID`), `None` when Windows does not say.
#[cfg(windows)]
pub(crate) fn dedicated_in_use(luid: [u8; 8]) -> Option<InUse> {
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

    /// Sum of the counter's instances whose name starts with `prefix`, `None` when there is none.
    ///
    /// # Safety
    /// `counter` belongs to an open query that has been collected.
    unsafe fn sum(counter: isize, prefix: &str) -> Result<Option<u64>, ()> {
        let (mut size, mut count) = (0u32, 0u32);
        if PdhGetFormattedCounterArrayW(counter, PDH_FMT_LARGE, &mut size, &mut count, std::ptr::null_mut()) != PDH_MORE_DATA {
            return Err(());
        }
        // 8-byte aligned and as large as PDH asked for; the names it returns point into the buffer and end with a NUL.
        let mut buf = vec![0u64; (size as usize).div_ceil(8)];
        let items = buf.as_mut_ptr().cast::<Item>();
        if PdhGetFormattedCounterArrayW(counter, PDH_FMT_LARGE, &mut size, &mut count, items) != 0 {
            return Err(());
        }
        let mut used = None;
        for item in std::slice::from_raw_parts(items, count as usize) {
            let len = (0..).take_while(|&i| *item.name.add(i) != 0).count();
            let name = String::from_utf16_lossy(std::slice::from_raw_parts(item.name, len)).to_ascii_lowercase();
            if item.status <= 1 && name.starts_with(prefix) {
                used = Some(used.unwrap_or(0) + item.large.max(0) as u64);
            }
        }
        Ok(used)
    }

    // The query stays open: opening it is the slow part. One query, so that both counters are read at the same moment.
    static QUERY: Mutex<Option<Option<(isize, isize, isize)>>> = Mutex::new(None);
    let mut query = QUERY.lock().unwrap_or_else(|e| e.into_inner());
    let (q, adapter, process) = (*query.get_or_insert_with(|| {
        let wide = |s: &str| s.encode_utf16().chain([0]).collect::<Vec<u16>>();
        let (all, each) = (
            wide("\\GPU Adapter Memory(*)\\Dedicated Usage"),
            wide("\\GPU Process Memory(*)\\Dedicated Usage"),
        );
        let (mut q, mut a, mut p) = (0isize, 0isize, 0isize);
        // SAFETY: valid out pointers and NUL-terminated paths; the handles are only used under the lock.
        let ok = unsafe {
            PdhOpenQueryW(std::ptr::null(), 0, &mut q) == 0
                && PdhAddEnglishCounterW(q, all.as_ptr(), 0, &mut a) == 0
                && PdhAddEnglishCounterW(q, each.as_ptr(), 0, &mut p) == 0
        };
        ok.then_some((q, a, p))
    }))?;
    // Names look like `luid_0x00000000_0x000151B8_phys_0`, with `pid_1234_` in front for a process.
    let low = u32::from_le_bytes(luid[..4].try_into().ok()?);
    let high = u32::from_le_bytes(luid[4..].try_into().ok()?);
    let luid = format!("luid_0x{high:08x}_0x{low:08x}_");
    // SAFETY: the query is open and its counters were added to it.
    unsafe {
        if PdhCollectQueryData(q) != 0 {
            return None;
        }
        let all = sum(adapter, &luid).ok()??;
        // No instance yet: this process holds nothing.
        let own = sum(process, &format!("pid_{}_{luid}", std::process::id())).ok()?.unwrap_or(0);
        Some(InUse {
            all,
            others: all.saturating_sub(own),
        })
    }
}

#[cfg(not(windows))]
pub(crate) fn dedicated_in_use(_luid: [u8; 8]) -> Option<InUse> {
    None
}

/// Free VRAM out of `total`, from the driver's `budget` and `usage` for this process and what Windows says is in use.
///
/// - At most what the other programs leave, the desktop included: Windows does not always move its memory out in time, and
///   the allocations that count on it are then refused.
/// - At least what nobody uses, whatever the budget has become.
pub(crate) fn free_vram(budget: u64, usage: u64, total: u64, in_use: Option<InUse>) -> u64 {
    let Some(InUse { all, others }) = in_use else {
        return budget.saturating_sub(usage);
    };
    let share = budget.min(total.saturating_sub(others));
    share.saturating_sub(usage).max(total.saturating_sub(all))
}

#[cfg(test)]
mod tests {
    use super::{free_vram, InUse};

    #[test]
    fn free_vram_follows_the_other_programs_and_what_is_unused() {
        let free = |budget: u64, usage: u64, in_use: Option<(u64, u64)>| {
            let in_use = in_use.map(|(all, others)| InUse {
                all: all << 20,
                others: others << 20,
            });
            free_vram(budget << 20, usage << 20, 16368 << 20, in_use) >> 20
        };
        // Desktop only: what it leaves, a little less than the driver's figure.
        assert_eq!(free(15326, 0, Some((1243, 1243))), 15125);
        // A model of ours fills the card and Windows has lowered the budget: what is unused stays free.
        assert_eq!(free(14569, 14528, Some((15919, 1276))), 449);
        // Blender with 4.2 GiB: what is really left, not what the driver would like to give.
        assert_eq!(free(13430, 0, Some((5680, 5680))), 10688);
        // Without Windows' figures, and with a full card.
        assert_eq!(free(13430, 1000, None), 12430);
        assert_eq!(free(1000, 1000, Some((20000, 19000))), 0);
    }
}
