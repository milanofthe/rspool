//! System memory measurements for process admission, in bytes.

/// The current and peak resident set of this process, or zero when unknown.
pub fn resident_memory() -> (u64, u64) {
    platform::resident().unwrap_or_default()
}

/// Physical memory available for additional allocations. On Linux the
/// cgroup v2 limit also applies, with inactive file pages reclaimable.
pub fn available_memory() -> Option<u64> {
    platform::available()
}

#[cfg(target_os = "linux")]
mod platform {
    use std::fs::read_to_string;

    fn kib(s: &str, name: &str) -> Option<u64> {
        let value = s.lines().find_map(|line| line.strip_prefix(name))?;
        value
            .split_whitespace()
            .next()?
            .parse::<u64>()
            .ok()?
            .checked_mul(1024)
    }

    pub(super) fn resident() -> Option<(u64, u64)> {
        let s = read_to_string("/proc/self/status").ok()?;
        Some((kib(&s, "VmRSS:")?, kib(&s, "VmHWM:").unwrap_or_default()))
    }

    fn remaining(limit: u64, current: u64, stats: &str) -> u64 {
        let reclaimable = stats
            .lines()
            .find_map(|line| line.strip_prefix("inactive_file ")?.trim().parse().ok())
            .unwrap_or(0);
        limit.saturating_sub(current.saturating_sub(reclaimable))
    }

    fn cgroup_v2_relpath(proc_cgroup: &str) -> Option<&str> {
        proc_cgroup
            .lines()
            .find_map(|line| line.strip_prefix("0::"))
            .map(str::trim)
    }

    fn cgroup_remaining(dir: &std::path::Path) -> Option<u64> {
        let read = |file: &str| read_to_string(dir.join(file)).ok();
        let bytes = |file: &str| read(file)?.trim().parse::<u64>().ok();
        let limit = bytes("memory.max")?;
        let used = bytes("memory.current")?;
        Some(remaining(
            limit,
            used,
            &read("memory.stat").unwrap_or_default(),
        ))
    }

    pub(super) fn available() -> Option<u64> {
        let host = read_to_string("/proc/meminfo")
            .ok()
            .and_then(|s| kib(&s, "MemAvailable:"));
        let root = std::path::Path::new("/sys/fs/cgroup");
        let rel = read_to_string("/proc/self/cgroup")
            .ok()
            .and_then(|s| cgroup_v2_relpath(&s).map(str::to_string));
        let mut dir = match rel.as_deref() {
            Some(p) => root.join(p.trim_start_matches('/')),
            None => root.to_path_buf(),
        };
        let mut group: Option<u64> = None;
        loop {
            if let Some(rem) = cgroup_remaining(&dir) {
                group = Some(group.map_or(rem, |g| g.min(rem)));
            }
            if dir == root || !dir.pop() {
                break;
            }
        }
        host.zip(group).map(|(h, g)| h.min(g)).or(host).or(group)
    }

    #[test]
    fn only_inactive_file_pages_are_reclaimable() {
        assert_eq!(remaining(100, 80, "file 32\ninactive_file 12\n"), 32);
        assert_eq!(remaining(100, 130, ""), 0);
        assert_eq!(
            cgroup_v2_relpath("0::/system.slice/job.scope\n"),
            Some("/system.slice/job.scope")
        );
    }
}

#[cfg(windows)]
mod platform {
    #[repr(C)]
    #[derive(Default)]
    struct Counters {
        size: u32,
        faults: u32,
        peak: usize,
        current: usize,
        pool_and_pagefile: [usize; 6],
    }
    #[repr(C)]
    #[derive(Default)]
    struct Status {
        size: u32,
        load: u32,
        total: u64,
        available: u64,
        pagefile_and_virtual: [u64; 5],
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> isize;
        fn K32GetProcessMemoryInfo(process: isize, data: *mut Counters, size: u32) -> i32;
        fn GlobalMemoryStatusEx(status: *mut Status) -> i32;
    }
    pub(super) fn resident() -> Option<(u64, u64)> {
        let size = std::mem::size_of::<Counters>() as u32;
        let mut counters = Counters {
            size,
            ..Default::default()
        };
        // SAFETY: The pseudo-handle refers to this process and the buffer has the stated size.
        let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, size) };
        (ok != 0).then_some((counters.current as u64, counters.peak as u64))
    }
    pub(super) fn available() -> Option<u64> {
        let mut status = Status {
            size: std::mem::size_of::<Status>() as u32,
            ..Default::default()
        };
        // SAFETY: The initialized MEMORYSTATUSEX buffer includes its byte count.
        let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
        (ok != 0).then_some(status.available)
    }
}

#[cfg(target_os = "macos")]
#[allow(deprecated)]
mod platform {
    extern "C" {
        fn mach_port_deallocate(
            task: libc::mach_port_t,
            name: libc::mach_port_t,
        ) -> libc::kern_return_t;
    }

    pub(super) fn resident() -> Option<(u64, u64)> {
        let mut info = std::mem::MaybeUninit::<libc::mach_task_basic_info>::zeroed();
        let mut count = libc::MACH_TASK_BASIC_INFO_COUNT;
        // SAFETY: The task flavor and count match the output buffer, read only on success.
        unsafe {
            let code = libc::task_info(
                libc::mach_task_self(),
                libc::MACH_TASK_BASIC_INFO,
                info.as_mut_ptr().cast(),
                &mut count,
            );
            if code != libc::KERN_SUCCESS {
                return None;
            }
            let m = info.assume_init();
            Some((m.resident_size, m.resident_size_max))
        }
    }
    pub(super) fn available() -> Option<u64> {
        let mut info = std::mem::MaybeUninit::<libc::vm_statistics64>::zeroed();
        let mut count = (std::mem::size_of_val(&info) / std::mem::size_of::<libc::integer_t>())
            as libc::mach_msg_type_number_t;
        // SAFETY: The buffer is sized in integer units for HOST_VM_INFO64 and the host right is released once.
        unsafe {
            let host = libc::mach_host_self();
            let code = libc::host_statistics64(
                host,
                libc::HOST_VM_INFO64,
                info.as_mut_ptr().cast(),
                &mut count,
            );
            mach_port_deallocate(libc::mach_task_self(), host);
            if code != libc::KERN_SUCCESS {
                return None;
            }
            let m = info.assume_init();
            let page = u64::try_from(libc::sysconf(libc::_SC_PAGESIZE)).ok()?;
            Some((u64::from(m.free_count) + u64::from(m.inactive_count)) * page)
        }
    }
}

#[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
mod platform {
    pub(super) fn resident() -> Option<(u64, u64)> {
        None
    }
    pub(super) fn available() -> Option<u64> {
        None
    }
}
