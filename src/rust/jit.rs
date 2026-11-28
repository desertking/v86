use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::iter::FromIterator;
use std::mem::{self, MaybeUninit};
use std::ops::{Deref, DerefMut};
use std::sync::{Mutex, MutexGuard};

use crate::analysis;
use crate::analysis::AnalysisType;
use crate::codegen;
use crate::control_flow;
use crate::control_flow::WasmStructure;
use crate::cpu::cpu;
use crate::cpu::global_pointers;
use crate::cpu::hypercall;
use crate::cpu::memory;
use crate::cpu_context::CpuContext;
use crate::jit_block_map;
use crate::jit_instructions;
use crate::opstats;
use crate::page::Page;
use crate::profiler;
use crate::profiler::stat;
use crate::state_flags::CachedStateFlags;
use crate::trace_profiler;
use crate::wasmgen::wasm_builder::{Label, PendingFlags, WasmBuilder, WasmLocal, WasmLocalI64};

#[derive(Copy, Clone, Eq, Hash, PartialEq)]
#[repr(transparent)]
pub struct WasmTableIndex(u16);
impl WasmTableIndex {
    pub fn to_u16(self) -> u16 { self.0 }
}

mod unsafe_jit {
    use super::{CachedStateFlags, WasmTableIndex};

    #[link(wasm_import_module = "env")]
    extern "C" {
        pub fn codegen_finalize(
            wasm_table_index: WasmTableIndex,
            phys_addr: u32,
            state_flags: CachedStateFlags,
            ptr: u32,
            len: u32,
        );
        pub fn jit_clear_func(wasm_table_index: WasmTableIndex);
    }
}

fn codegen_finalize(
    wasm_table_index: WasmTableIndex,
    phys_addr: u32,
    state_flags: CachedStateFlags,
    ptr: u32,
    len: u32,
) {
    unsafe { unsafe_jit::codegen_finalize(wasm_table_index, phys_addr, state_flags, ptr, len) }
}

pub fn jit_clear_func(wasm_table_index: WasmTableIndex) {
    unsafe { unsafe_jit::jit_clear_func(wasm_table_index) }
}

static mut JIT_DISABLED: bool = false;

// BottleShip write-buffer CALL intrinsic. The JS thunk dispatcher registers the exact
// guest stub addresses after it patches them to WBUF trampolines. JITed `CALL r/m32`
// sites use the cheap enabled/min/max words below as a miss guard, then call the helper
// only for targets inside the guarded span: the D3D9 hot slots by default, the whole
// registry with set_jit_wbuf_full_range. A hit appends the exact trampoline payload and
// returns the stdcall cleanup byte count; the emitter then resumes at the instruction after
// CALL without entering either the stub or trampoline Wasm module.
//
// With set_jit_wbuf_tail_jmp, a JITed `JMP m32` (the `jmp [IAT]` import thunk reached by a
// direct `call rel32`) does the same against the whole registry: [ESP] is the caller's return
// address and the arguments follow it. The helper validates the return address together with
// the arguments; on a hit the code pops the return address into EIP and adds the cleanup,
// which is what `jmp stub; ...; ret N` would have done. On a miss it is the plain JMP.
//
// Both switches are code-shaping, default off (modules byte-identical to before they
// existed) and folded into jit_codegen_fingerprint only when on.
//
// A hit never executes the stub or the trampoline, so a debugger breakpoint there would
// never fire under the JIT. The helper therefore declines while breakpoints are armed.
//
// This is deliberately runtime-registered rather than baked into the codegen fingerprint:
// thunk addresses and ids belong to each guest process, while generated modules all import
// the same linear memory and therefore see registration updates immediately.
pub(crate) const WBUF_INTRINSIC_CAPACITY: usize = 512;
pub(crate) const WBUF_INTRINSIC_PROBES: usize = 8;
const WBUF_KIND_SCALAR: u32 = 0;
const WBUF_KIND_SHADER_CONSTANT: u32 = 1;
const WBUF_KIND_NO_ARGS: u32 = 2;

#[derive(Clone, Copy)]
#[repr(C)]
struct WbufIntrinsicDesc {
    target: u32,
    func_id: u32,
    meta: u32, // kind:8 | arg_count:8 | stdcall:1
    ctrl_addr: u32,
    data_base: u32,
    capacity: u32,
}

const WBUF_INTRINSIC_EMPTY: WbufIntrinsicDesc = WbufIntrinsicDesc {
    target: 0,
    func_id: 0,
    meta: 0,
    ctrl_addr: 0,
    data_base: 0,
    capacity: 0,
};

static mut WBUF_INTRINSIC_ENABLED: u32 = 0;
static mut WBUF_INTRINSIC_MIN_TARGET: u32 = u32::MAX;
static mut WBUF_INTRINSIC_MAX_TARGET: u32 = 0;
static mut WBUF_INTRINSIC_TABLE: [WbufIntrinsicDesc; WBUF_INTRINSIC_CAPACITY] =
    [WBUF_INTRINSIC_EMPTY; WBUF_INTRINSIC_CAPACITY];
// Direct slots are intentionally distinct: VS constants, PS constants, and the draw
// barrier are independently hot and registering one must not evict another.
const WBUF_INTRINSIC_HOT_CAPACITY: usize = 3;
static mut WBUF_INTRINSIC_HOT: [WbufIntrinsicDesc; WBUF_INTRINSIC_HOT_CAPACITY] =
    [WBUF_INTRINSIC_EMPTY; WBUF_INTRINSIC_HOT_CAPACITY];
static mut WBUF_INTRINSIC_HOT_MIN_TARGET: u32 = u32::MAX;
static mut WBUF_INTRINSIC_HOT_MAX_TARGET: u32 = 0;
static mut WBUF_INTRINSIC_REGISTERED: u32 = 0;
static mut WBUF_INTRINSIC_BITMAP: [u8; 8192] = [0; 8192];
static mut JIT_WBUF_BITMAP: bool = false;
#[no_mangle]
pub fn set_jit_wbuf_bitmap(on: u32) { unsafe { JIT_WBUF_BITMAP = on != 0 } }
#[no_mangle]
pub fn get_jit_wbuf_bitmap() -> u32 { unsafe { JIT_WBUF_BITMAP as u32 } }
pub fn wbuf_bitmap_enabled() -> bool { unsafe { JIT_WBUF_BITMAP } }
static mut JIT_BUDGET0_EXIT: bool = false;
#[no_mangle]
pub fn set_jit_budget0_exit(on: u32) { unsafe { JIT_BUDGET0_EXIT = on != 0 } }
#[no_mangle]
pub fn get_jit_budget0_exit() -> u32 { unsafe { JIT_BUDGET0_EXIT as u32 } }
pub fn budget0_exit_enabled() -> bool { unsafe { JIT_BUDGET0_EXIT } }
pub(crate) fn wbuf_intrinsic_bitmap_ptr() -> u32 {
    std::ptr::addr_of!(WBUF_INTRINSIC_BITMAP) as u32
}
#[inline]
fn wbuf_bitmap_granule(target: u32) -> usize { (target >> 4) as usize & 0xFFFF }
static mut WBUF_INTRINSIC_HITS: u32 = 0;
static mut WBUF_INTRINSIC_FALLBACKS: u32 = 0;
// Targets inside the guarded span that are not registered. Kept apart from FALLBACKS so that
// FALLBACKS keeps meaning "registered but declined" under the wider guards.
static mut WBUF_INTRINSIC_PROBE_MISSES: u32 = 0;
const WBUF_NOT_REGISTERED: i32 = -2;
static mut JIT_WBUF_TAIL_JMP: bool = false;
static mut JIT_WBUF_FULL_RANGE: bool = false;

#[no_mangle]
pub fn set_jit_wbuf_tail_jmp(on: u32) {
    unsafe {
        if JIT_WBUF_TAIL_JMP == (on != 0) {
            return;
        }
        JIT_WBUF_TAIL_JMP = on != 0;
    }
    jit_clear_cache_js();
}
#[no_mangle]
pub fn get_jit_wbuf_tail_jmp() -> u32 { unsafe { JIT_WBUF_TAIL_JMP as u32 } }
pub(crate) fn wbuf_tail_jmp_enabled() -> bool { unsafe { JIT_WBUF_TAIL_JMP } }

#[no_mangle]
pub fn set_jit_wbuf_full_range(on: u32) {
    unsafe {
        if JIT_WBUF_FULL_RANGE == (on != 0) {
            return;
        }
        JIT_WBUF_FULL_RANGE = on != 0;
    }
    jit_clear_cache_js();
}
#[no_mangle]
pub fn get_jit_wbuf_full_range() -> u32 { unsafe { JIT_WBUF_FULL_RANGE as u32 } }
pub(crate) fn wbuf_full_range_enabled() -> bool { unsafe { JIT_WBUF_FULL_RANGE } }
static mut WBUF_INTRINSIC_CODEGEN_CALL32: u32 = 0;
static mut WBUF_INTRINSIC_CODEGEN_SS32: u32 = 0;

pub(crate) fn wbuf_intrinsic_note_call32(ssize_32: bool) {
    if codegen_dry_run() {
        return;
    }
    unsafe {
        WBUF_INTRINSIC_CODEGEN_CALL32 = WBUF_INTRINSIC_CODEGEN_CALL32.wrapping_add(1);
        if ssize_32 {
            WBUF_INTRINSIC_CODEGEN_SS32 = WBUF_INTRINSIC_CODEGEN_SS32.wrapping_add(1);
        }
    }
}

#[inline]
fn wbuf_intrinsic_hash(target: u32) -> usize {
    // Stubs are 16-byte aligned/sequential, so discarding the low nibble avoids the
    // pathological all-zero low bits while retaining locality in the direct probe.
    ((target >> 4) as usize) & (WBUF_INTRINSIC_CAPACITY - 1)
}

pub(crate) fn wbuf_intrinsic_enabled_ptr() -> u32 {
    std::ptr::addr_of!(WBUF_INTRINSIC_ENABLED) as u32
}
pub(crate) fn wbuf_intrinsic_hot_min_target_ptr() -> u32 {
    std::ptr::addr_of!(WBUF_INTRINSIC_HOT_MIN_TARGET) as u32
}
pub(crate) fn wbuf_intrinsic_hot_max_target_ptr() -> u32 {
    std::ptr::addr_of!(WBUF_INTRINSIC_HOT_MAX_TARGET) as u32
}
pub(crate) fn wbuf_intrinsic_min_target_ptr() -> u32 {
    std::ptr::addr_of!(WBUF_INTRINSIC_MIN_TARGET) as u32
}
pub(crate) fn wbuf_intrinsic_max_target_ptr() -> u32 {
    std::ptr::addr_of!(WBUF_INTRINSIC_MAX_TARGET) as u32
}

#[no_mangle]
pub unsafe fn jit_wbuf_intrinsic_set_enabled(enabled: u32) {
    WBUF_INTRINSIC_ENABLED = (enabled != 0) as u32;
}

/// kind: 0 = scalar WBUF (arg_count 1..=8), 1 = D3D shader-constant capture (arg_count 4),
/// 2 = no arguments (arg_count 0): writes `func_id, 0`, the arity-1 entry the zero-argument
/// trampoline writes, with no stack cleanup.
/// Returns 1 on insert/update, 0 for invalid metadata or a saturated probe window.
#[no_mangle]
pub unsafe fn jit_wbuf_intrinsic_register(
    target: u32,
    func_id: u32,
    kind: u32,
    arg_count: u32,
    is_stdcall: u32,
    ctrl_addr: u32,
    data_base: u32,
    capacity: u32,
) -> u32 {
    if target == 0
        || ctrl_addr == 0
        || data_base == 0
        || capacity < 32
        || kind > WBUF_KIND_NO_ARGS
        || kind == WBUF_KIND_SCALAR && !(1..=8).contains(&arg_count)
        || kind == WBUF_KIND_SHADER_CONSTANT && arg_count != 4
        || kind == WBUF_KIND_NO_ARGS && arg_count != 0
    {
        return 0;
    }

    let start = wbuf_intrinsic_hash(target);
    for probe in 0..WBUF_INTRINSIC_PROBES {
        let idx = (start + probe) & (WBUF_INTRINSIC_CAPACITY - 1);
        let slot = &mut WBUF_INTRINSIC_TABLE[idx];
        if slot.target == 0 || slot.target == target {
            let was_empty = slot.target == 0;
            *slot = WbufIntrinsicDesc {
                target,
                func_id,
                meta: kind | arg_count << 8 | ((is_stdcall != 0) as u32) << 16,
                ctrl_addr,
                data_base,
                capacity,
            };
            WBUF_INTRINSIC_MIN_TARGET = WBUF_INTRINSIC_MIN_TARGET.min(target);
            WBUF_INTRINSIC_MAX_TARGET = WBUF_INTRINSIC_MAX_TARGET.max(target);
            let g = wbuf_bitmap_granule(target);
            WBUF_INTRINSIC_BITMAP[g >> 3] |= 1 << (g & 7);
            if was_empty {
                WBUF_INTRINSIC_REGISTERED = WBUF_INTRINSIC_REGISTERED.wrapping_add(1);
            }
            return 1;
        }
    }
    0
}

/// Promote an already-registered descriptor into a direct hot slot.
/// BottleShip assigns slot 0 to VS constants, 1 to PS constants, and 2 to the draw barrier.
#[no_mangle]
pub unsafe fn jit_wbuf_intrinsic_mark_hot(slot: u32, target: u32) -> u32 {
    if slot as usize >= WBUF_INTRINSIC_HOT_CAPACITY || target == 0 {
        return 0;
    }
    let start = wbuf_intrinsic_hash(target);
    for probe in 0..WBUF_INTRINSIC_PROBES {
        let desc = WBUF_INTRINSIC_TABLE[(start + probe) & (WBUF_INTRINSIC_CAPACITY - 1)];
        if desc.target == target {
            WBUF_INTRINSIC_HOT[slot as usize] = desc;
            WBUF_INTRINSIC_HOT_MIN_TARGET = WBUF_INTRINSIC_HOT_MIN_TARGET.min(target);
            WBUF_INTRINSIC_HOT_MAX_TARGET = WBUF_INTRINSIC_HOT_MAX_TARGET.max(target);
            return 1;
        }
        if desc.target == 0 {
            break;
        }
    }
    0
}

#[inline]
unsafe fn wbuf_guest_range_ok(addr: u32, size: u32) -> bool {
    addr.checked_add(size).map_or(false, |end| end <= *global_pointers::memory_size)
}

/// Every 4 KiB page of `[addr, addr + size)` must be present, permitted at the current CPL
/// (writable too when `for_writing`) and identity-mapped — the helper reaches guest bytes by
/// LINEAR address through `mem8`, so a non-identity mapping would touch the wrong page. The
/// walk is non-faulting and sets no accessed/dirty bits, so declining leaves the guest's own
/// CALL to raise the exact #PF at the exact place.
/// The helper stores through `mem8` without the dirty-page bookkeeping of a guest store, so a
/// destination page that holds compiled code must be declined: the guest's own CALL then does
/// the stores and invalidates that code (including, through the SMC bail, the module that is
/// executing the CALL). A valid TLB entry mirrors code presence in TLB_HAS_CODE; without one
/// (the non-faulting walk fills no entry) ask the JIT directly.
#[inline]
unsafe fn wbuf_page_has_code(page: u32) -> bool {
    let entry = cpu::tlb_data[(page >> 12) as usize];
    if entry & cpu::TLB_VALID != 0 {
        entry & cpu::TLB_HAS_CODE != 0
    }
    else {
        jit_page_has_code(Page::page_of(page))
    }
}
static mut WBUF_WALKED: bool = false;

#[inline]
unsafe fn wbuf_range_accessible(addr: u32, size: u32, for_writing: bool) -> bool {
    if !wbuf_guest_range_ok(addr, size) {
        return false;
    }
    if size == 0 {
        return true;
    }
    let paging = *global_pointers::cr & cpu::CR0_PG != 0;
    if !paging && !for_writing {
        return true;
    }
    let last = (addr + size - 1) & !0xFFF;
    let mut page = addr & !0xFFF;
    let need = cpu::TLB_VALID
        | cpu::TLB_IN_MAPPED_RANGE
        | if *global_pointers::cpl == 3 { cpu::TLB_NO_USER } else { 0 }
        | if for_writing { cpu::TLB_READONLY | cpu::TLB_HAS_CODE } else { 0 };
    loop {
        let entry = cpu::tlb_data[(page >> 12) as usize];
        if entry & need == cpu::TLB_VALID
            && ((entry & !0xFFF) as u32 ^ page).wrapping_sub(memory::mem8 as u32) == page
        {
            if page == last {
                return true;
            }
            page += 0x1000;
            continue;
        }
        if paging {
            match cpu::translate_address_no_fault(page as i32, for_writing) {
                Some(phys) if phys == page => WBUF_WALKED = true,
                _ => return false,
            }
        }
        if for_writing && wbuf_page_has_code(page) {
            return false;
        }
        if page == last {
            return true;
        }
        page += 0x1000;
    }
}

#[derive(Clone, Copy)]
struct WbufAccess {
    mem_size: u32,
    paging: bool,
    need_read: i32,
    need_write: i32,
}

#[inline(always)]
unsafe fn wbuf_access() -> WbufAccess {
    let paging = *global_pointers::cr & cpu::CR0_PG != 0;
    let user = if *global_pointers::cpl == 3 { cpu::TLB_NO_USER } else { 0 };
    WbufAccess {
        mem_size: *global_pointers::memory_size,
        paging,
        need_read: cpu::TLB_VALID | cpu::TLB_IN_MAPPED_RANGE | user,
        need_write: cpu::TLB_VALID | cpu::TLB_IN_MAPPED_RANGE | user | cpu::TLB_READONLY | cpu::TLB_HAS_CODE,
    }
}

#[inline(always)]
unsafe fn wbuf_ok(acc: &WbufAccess, addr: u32, size: u32, for_writing: bool) -> bool {
    let end = match addr.checked_add(size) {
        Some(end) if end <= acc.mem_size => end,
        _ => return false,
    };
    if size == 0 || !acc.paging && !for_writing {
        return true;
    }
    let page = addr & !0xFFF;
    if page == (end - 1) & !0xFFF {
        let entry = cpu::tlb_data[(page >> 12) as usize];
        let need = if for_writing { acc.need_write } else { acc.need_read };
        if entry & need == cpu::TLB_VALID
            && ((entry & !0xFFF) as u32 ^ page).wrapping_sub(memory::mem8 as u32) == page
        {
            return true;
        }
    }
    wbuf_range_accessible(addr, size, for_writing)
}

#[inline]
unsafe fn wbuf_range_fill_tlb(addr: u32, size: u32, for_writing: bool) {
    if size == 0 || *global_pointers::cr & cpu::CR0_PG == 0 {
        return;
    }
    let user = *global_pointers::cpl == 3;
    let need = cpu::TLB_VALID
        | if user { cpu::TLB_NO_USER } else { 0 }
        | if for_writing { cpu::TLB_READONLY } else { 0 };
    let last = (addr + size - 1) & !0xFFF;
    let mut page = addr & !0xFFF;
    loop {
        if cpu::tlb_data[(page >> 12) as usize] & need != cpu::TLB_VALID {
            let _ = cpu::translate_address(page as i32, for_writing, user, false, true);
        }
        if page == last {
            return;
        }
        page += 0x1000;
    }
}

#[inline]
fn wbuf_ranges_overlap(a: u32, a_len: u32, b: u32, b_len: u32) -> bool {
    a_len != 0
        && b_len != 0
        && (a as u64) < b as u64 + b_len as u64
        && (b as u64) < a as u64 + a_len as u64
}

#[inline]
unsafe fn wbuf_read_u32(addr: u32) -> u32 {
    std::ptr::read_unaligned(memory::mem8.add(addr as usize) as *const u32)
}

#[inline]
unsafe fn wbuf_write_u32(addr: u32, value: u32) {
    std::ptr::write_unaligned(memory::mem8.add(addr as usize) as *mut u32, value);
}

/// Executes one registered WBUF call from its pre-CALL guest stack.
/// Returns the caller-visible stack cleanup in bytes, or -1 to take the exact old
/// stub/trampoline/OUT path. No ring bytes are changed on a fallback.
#[no_mangle]
pub unsafe fn jit_wbuf_intrinsic_execute(target: u32, esp: u32) -> i32 {
    if WBUF_INTRINSIC_ENABLED == 0 {
        return -1;
    }
    WBUF_WALKED = false;
    let cleanup = wbuf_intrinsic_execute_inner(target, esp, 0);
    if cleanup < 0 {
        WBUF_INTRINSIC_FALLBACKS = WBUF_INTRINSIC_FALLBACKS.wrapping_add(1);
    }
    else {
        WBUF_INTRINSIC_HITS = WBUF_INTRINSIC_HITS.wrapping_add(1);
    }
    cleanup
}

#[no_mangle]
pub unsafe fn jit_wbuf_intrinsic_execute_tail(target: u32, esp: u32) -> i32 {
    if WBUF_INTRINSIC_ENABLED == 0 {
        return -1;
    }
    WBUF_WALKED = false;
    let cleanup = match esp.checked_add(4) {
        Some(args) => wbuf_intrinsic_execute_inner(target, args, 4),
        None => -1,
    };
    if cleanup < 0 {
        WBUF_INTRINSIC_FALLBACKS = WBUF_INTRINSIC_FALLBACKS.wrapping_add(1);
    }
    else {
        WBUF_INTRINSIC_HITS = WBUF_INTRINSIC_HITS.wrapping_add(1);
    }
    cleanup
}

pub const WBUF_CALL_CONDITION: u8 = 0xF0;
pub const FTOL_CALL_CONDITION: u8 = 0xF2;
const FTOL_LEAF: [u8; 9] = [0x83, 0xEC, 0x08, 0xDD, 0x0C, 0x24, 0x58, 0x5A, 0xC3];
static mut FTOL_CALL_FUSION: bool = false;
static mut FTOL_CALL_SITES_COMPILED: u32 = 0;
static mut FTOL_CALL_SITE_HITS: u32 = 0;
static mut FTOL_CALL_SITE_FALLBACKS: u32 = 0;
pub static mut FTOL_CALL_RESULT_LO: i32 = 0;
pub static mut FTOL_CALL_RESULT_HI: i32 = 0;

#[no_mangle]
pub fn set_jit_ftol_call_fusion(on: u32) { unsafe { FTOL_CALL_FUSION = on != 0 } }
#[no_mangle]
pub fn get_jit_ftol_call_fusion() -> u32 { unsafe { FTOL_CALL_FUSION as u32 } }
#[no_mangle]
pub unsafe fn jit_ftol_call_sites_get_compiled() -> u32 { FTOL_CALL_SITES_COMPILED }
#[no_mangle]
pub unsafe fn jit_ftol_call_sites_get_hits() -> u32 { FTOL_CALL_SITE_HITS }
#[no_mangle]
pub unsafe fn jit_ftol_call_sites_get_fallbacks() -> u32 { FTOL_CALL_SITE_FALLBACKS }

pub(crate) unsafe fn ftol_call_site_candidate(call_target: i32) -> bool {
    if !FTOL_CALL_FUSION {
        return false;
    }
    let phys = match cpu::translate_address_read_no_side_effects(call_target) {
        Ok(phys) => phys,
        Err(()) => return false,
    };
    if phys & 0xFFF > 0x1000 - FTOL_LEAF.len() as u32 || memory::in_mapped_range(phys) {
        return false;
    }
    for (i, &b) in FTOL_LEAF.iter().enumerate() {
        if memory::read8(phys + i as u32) as u8 != b {
            return false;
        }
    }
    if !codegen_dry_run() {
        FTOL_CALL_SITES_COMPILED = FTOL_CALL_SITES_COMPILED.wrapping_add(1);
    }
    true
}

#[no_mangle]
pub unsafe fn jit_ftol_call_site(esp: u32) -> i32 {
    if !FTOL_CALL_FUSION {
        return -1;
    }
    let r = ftol_call_site_inner(esp);
    if r < 0 {
        FTOL_CALL_SITE_FALLBACKS = FTOL_CALL_SITE_FALLBACKS.wrapping_add(1);
    }
    else {
        FTOL_CALL_SITE_HITS = FTOL_CALL_SITE_HITS.wrapping_add(1);
    }
    r
}

#[inline(always)]
unsafe fn ftol_st0_truncated() -> i64 {
    let sp = *global_pointers::fpu_stack_ptr;
    if crate::softfloat::is_fpu_relaxed() && 0 == *global_pointers::fpu_stack_empty >> sp & 1 {
        let st0 = *global_pointers::fpu_st.offset(sp as isize);
        if st0.sign_exponent == crate::softfloat::RELAXED_TAG {
            let f = f64::from_bits(st0.mantissa).trunc();
            return if f.is_nan() || f >= 9223372036854775808.0 || f < -9223372036854775808.0 {
                i64::MIN
            }
            else {
                f as i64
            };
        }
    }
    crate::cpu::fpu::fpu_truncate_to_i64(crate::cpu::fpu::fpu_get_st0())
}

#[inline(always)]
unsafe fn ftol_dst_without_code(dst: u32) -> bool {
    let page = dst & !0xFFF;
    if page == (dst + 7) & !0xFFF {
        let entry = cpu::tlb_data[(page >> 12) as usize];
        if entry & (cpu::TLB_VALID | cpu::TLB_HAS_CODE | cpu::TLB_READONLY | cpu::TLB_IN_MAPPED_RANGE)
            == cpu::TLB_VALID
            && ((entry & !0xFFF) as u32 ^ page).wrapping_sub(memory::mem8 as u32) == page
        {
            return true;
        }
    }
    !jit_page_has_code(Page::page_of(dst)) && !jit_page_has_code(Page::page_of(dst + 7))
}

unsafe fn ftol_call_site_inner(esp: u32) -> i32 {
    if *global_pointers::cr & (cpu::CR0_EM | cpu::CR0_TS) != 0 {
        return -1;
    }
    let acc = wbuf_access();
    if !wbuf_ok(&acc, esp, 4, false) {
        return -1;
    }
    let ret = wbuf_read_u32(esp);
    let site = match ret.checked_sub(5) {
        Some(site) => site,
        None => return -1,
    };
    if !wbuf_ok(&acc, site, 5, false) || *memory::mem8.add(site as usize) != 0xE8 {
        return -1;
    }
    let target = ret.wrapping_add(wbuf_read_u32(site + 1));
    if !wbuf_ok(&acc, target, FTOL_LEAF.len() as u32, false) {
        return -1;
    }
    for (i, &b) in FTOL_LEAF.iter().enumerate() {
        if *memory::mem8.add(target as usize + i) != b {
            return -1;
        }
    }
    let dst = match esp.checked_sub(8) {
        Some(dst) => dst,
        None => return -1,
    };
    if !wbuf_ok(&acc, dst, 8, true) || !ftol_dst_without_code(dst) {
        return -1;
    }
    let value = ftol_st0_truncated();
    wbuf_write_u32(dst, value as u32);
    wbuf_write_u32(dst + 4, (value >> 32) as u32);
    crate::cpu::fpu::fpu_pop();
    cpu::mark_fpu_simd_dirty();
    FTOL_CALL_RESULT_LO = value as i32;
    FTOL_CALL_RESULT_HI = (value >> 32) as i32;
    0
}
pub const DELPHI_CALL_CONDITION: u8 = 0xF4;
const DELPHI_TRUNC: [u8; 34] = [
    0x83, 0xEC, 0x0C, 0xD9, 0x3C, 0x24, 0xD9, 0x7C, 0x24, 0x02, 0x9B, 0x66, 0x81, 0x4C, 0x24, 0x02, 0x00,
    0x0F, 0xD9, 0x6C, 0x24, 0x02, 0xDF, 0x7C, 0x24, 0x04, 0x9B, 0xD9, 0x2C, 0x24, 0x59, 0x58, 0x5A, 0xC3,
];
const DELPHI_FRAC: [u8; 45] = [
    0x55, 0x8B, 0xEC, 0xDB, 0x6D, 0x08, 0xD9, 0xC0, 0x83, 0xEC, 0x04, 0xD9, 0x3C, 0x24, 0xD9, 0x7C, 0x24,
    0x02, 0x9B, 0x66, 0x81, 0x4C, 0x24, 0x02, 0x00, 0x0F, 0xD9, 0x6C, 0x24, 0x02, 0xD9, 0xFC, 0x9B, 0xD9,
    0x2C, 0x24, 0x83, 0xC4, 0x04, 0xDE, 0xE9, 0x5D, 0xC2, 0x0C, 0x00,
];
const DELPHI_FLOOR: [u8; 50] = [
    0x55, 0x8B, 0xEC, 0x53, 0xDB, 0x6D, 0x08, 0xE8, 0, 0, 0, 0, 0x8B, 0xD8, 0x0F, 0xB7, 0x45, 0x10, 0x50,
    0xFF, 0x75, 0x0C, 0xFF, 0x75, 0x08, 0xE8, 0, 0, 0, 0, 0xD8, 0x1D, 0, 0, 0, 0, 0x9B, 0xDF, 0xE0, 0x9E,
    0x73, 0x01, 0x4B, 0x8B, 0xC3, 0x5B, 0x5D, 0xC2, 0x0C, 0x00,
];
const DELPHI_FLOOR_WILD: [(usize, usize); 3] = [(8, 12), (26, 30), (32, 36)];
const DELPHI_TRUNC_KIND: i32 = 0;
const DELPHI_FRAC_KIND: i32 = 1;
const DELPHI_FLOOR_KIND: i32 = 2;
static mut DELPHI_CALL_FUSION: bool = false;
static mut DELPHI_CALL_SITES_COMPILED: u32 = 0;
static mut DELPHI_CALL_SITE_HITS: u32 = 0;
static mut DELPHI_CALL_SITE_FALLBACKS: u32 = 0;
static mut DELPHI_FALLBACK_REASONS: [u32; 8] = [0; 8];
static mut DELPHI_LAST_MISS_TARGET: u32 = 0;
static mut DELPHI_LEAN_HITS: u32 = 0;
#[no_mangle]
pub unsafe fn jit_delphi_call_lean_hits() -> u32 { DELPHI_LEAN_HITS }
pub static mut DELPHI_CALL_EAX: i32 = 0;
pub static mut DELPHI_CALL_ECX: i32 = 0;
pub static mut DELPHI_CALL_EDX: i32 = 0;
pub static mut DELPHI_CALL_ESP: i32 = 0;

#[no_mangle]
pub fn set_jit_delphi_call_fusion(on: u32) { unsafe { DELPHI_CALL_FUSION = on != 0 } }
#[no_mangle]
pub fn get_jit_delphi_call_fusion() -> u32 { unsafe { DELPHI_CALL_FUSION as u32 } }
#[no_mangle]
pub unsafe fn jit_delphi_call_sites_get_compiled() -> u32 { DELPHI_CALL_SITES_COMPILED }
#[no_mangle]
pub unsafe fn jit_delphi_call_sites_get_hits() -> u32 { DELPHI_CALL_SITE_HITS }
#[no_mangle]
pub unsafe fn jit_delphi_call_sites_get_fallbacks() -> u32 { DELPHI_CALL_SITE_FALLBACKS }
#[no_mangle]
pub unsafe fn jit_delphi_call_fallback_reason(i: u32) -> u32 { DELPHI_FALLBACK_REASONS[(i & 7) as usize] }
#[no_mangle]
pub unsafe fn jit_delphi_call_last_miss_target() -> u32 { DELPHI_LAST_MISS_TARGET }

static mut DELPHI_RTL_FUSION: bool = false;
static mut DELPHI_RTL_HITS: u32 = 0;
static mut DELPHI_RTL_FALLBACKS: u32 = 0;
static mut DELPHI_RTL_FALLBACK_KIND: [u32; 16] = [0; 16];
static mut DELPHI_RTL_SKIPPED: u32 = 0;
static mut DELPHI_RTL_LAST_FAIL_KIND: i32 = -1;
#[no_mangle]
pub unsafe fn jit_delphi_rtl_fallback_kind(i: u32) -> u32 { DELPHI_RTL_FALLBACK_KIND[(i & 15) as usize] }
#[no_mangle]
pub unsafe fn jit_delphi_rtl_skipped() -> u32 { DELPHI_RTL_SKIPPED }
#[no_mangle]
pub fn set_jit_delphi_rtl_fusion(on: u32) { unsafe { DELPHI_RTL_FUSION = on != 0 } }
#[no_mangle]
pub fn get_jit_delphi_rtl_fusion() -> u32 { unsafe { DELPHI_RTL_FUSION as u32 } }
#[no_mangle]
pub unsafe fn jit_delphi_rtl_hits() -> u32 { DELPHI_RTL_HITS }
#[no_mangle]
pub unsafe fn jit_delphi_rtl_fallbacks() -> u32 { DELPHI_RTL_FALLBACKS }

const RTL_INIT_RECORD_KIND: i32 = 4;
const RTL_INIT_ARRAY_KIND: i32 = 5;
const RTL_FIN_RECORD_KIND: i32 = 6;
const RTL_FIN_ARRAY_KIND: i32 = 7;
const RTL_DYN_SETLEN_KIND: i32 = 8;
const RTL_DYN_SETLEN: [u8; 11] = [0x54, 0x83, 0x04, 0x24, 0x04, 0xe8, 0x6a, 0xfe, 0xff, 0xff, 0xc3];
const RTL_DYN_SETLEN_INNER_DELTA: u32 = 0x194;
const RTL_DYN_SETLEN_INNER: [u8; 138] = [
    0xe8, 0x9b, 0x01, 0x00, 0x00, 0xc3, 0x8b, 0xc0, 0x55, 0x8b, 0xec, 0x83, 0xc4, 0xe0, 0x53, 0x56, 0x57, 0x89, 0x4d, 0xf8,
    0x8b, 0xf2, 0x89, 0x45, 0xfc, 0x8b, 0x5d, 0xfc, 0x8b, 0x1b, 0x8b, 0x45, 0x08, 0x8b, 0x38, 0x85, 0xff, 0x7f, 0x1a, 0x85,
    0xff, 0x7d, 0x07, 0xb0, 0x04, 0xe8, 0x2a, 0xc1, 0xff, 0xff, 0x8b, 0x45, 0xfc, 0x8b, 0xd6, 0xe8, 0xc4, 0xff, 0xff, 0xff,
    0xe9, 0x49, 0x01, 0x00, 0x00, 0x33, 0xc0, 0x89, 0x45, 0xf0, 0x85, 0xdb, 0x74, 0x0b, 0x83, 0xeb, 0x04, 0x8b, 0x03, 0x89,
    0x45, 0xf0, 0x83, 0xeb, 0x04, 0x0f, 0xb6, 0x46, 0x01, 0x01, 0xc6, 0x8b, 0xc6, 0x8b, 0x50, 0x02, 0x89, 0x55, 0xe8, 0x8b,
    0x50, 0x06, 0x85, 0xd2, 0x74, 0x04, 0x8b, 0x32, 0xeb, 0x02, 0x33, 0xf6, 0x8b, 0xc7, 0xf7, 0x6d, 0xe8, 0x89, 0x45, 0xe4,
    0x8b, 0x45, 0xe4, 0x99, 0xf7, 0xff, 0x3b, 0x45, 0xe8, 0x74, 0x07, 0xb0, 0x04, 0xe8, 0xd2, 0xc0, 0xff, 0xff,
];
const RTL_DYN_SETLEN_INNER_WILD: [(usize, usize); 2] = [(46, 50), (134, 138)];

unsafe fn rtl_dyn_setlen_ok(acc: &WbufAccess, target: u32) -> bool {
    let inner = target.wrapping_sub(RTL_DYN_SETLEN_INNER_DELTA);
    rtl_bytes_match(acc, target, &RTL_DYN_SETLEN, &[])
        && rtl_bytes_match(acc, inner, &RTL_DYN_SETLEN_INNER, &RTL_DYN_SETLEN_INNER_WILD)
        && rtl_bytes_match(acc, rtl_call_target(inner), &RTL_DYNCLEAR, &RTL_DYNCLEAR_WILD)
}

const RTL_INIT_RECORD: [u8; 47] = [
    0x31, 0xc9, 0x53, 0x8a, 0x4a, 0x01, 0x56, 0x57, 0x89, 0xc3, 0x8d, 0x74, 0x11, 0x0a, 0x8b, 0x7c, 0x11, 0x06, 0x8b, 0x16,
    0x8b, 0x46, 0x04, 0x01, 0xd8, 0x8b, 0x12, 0xb9, 0x01, 0x00, 0x00, 0x00, 0xe8, 0x0b, 0x00, 0x00, 0x00, 0x83, 0xc6, 0x08,
    0x4f, 0x7f, 0xe7, 0x5f, 0x5e, 0x5b, 0xc3,
];
const RTL_INIT_ARRAY: [u8; 159] = [
    0x85, 0xc9, 0x0f, 0x84, 0x8a, 0x00, 0x00, 0x00, 0x53, 0x56, 0x57, 0x89, 0xc3, 0x89, 0xd6, 0x89, 0xcf, 0x31, 0xd2, 0x8a,
    0x06, 0x8a, 0x56, 0x01, 0x31, 0xc9, 0x3c, 0x0a, 0x74, 0x22, 0x3c, 0x0b, 0x74, 0x1e, 0x3c, 0x0c, 0x74, 0x24, 0x3c, 0x0d,
    0x74, 0x33, 0x3c, 0x0e, 0x74, 0x4d, 0x3c, 0x0f, 0x74, 0x0e, 0x3c, 0x11, 0x74, 0x0a, 0xb0, 0x02, 0x5f, 0x5e, 0x5b, 0xe9,
    0x60, 0xca, 0xff, 0xff, 0x89, 0x0b, 0x83, 0xc3, 0x04, 0x4f, 0x7f, 0xf8, 0xeb, 0x45, 0x89, 0x0b, 0x89, 0x4b, 0x04, 0x89,
    0x4b, 0x08, 0x89, 0x4b, 0x0c, 0x83, 0xc3, 0x10, 0x4f, 0x7f, 0xef, 0xeb, 0x32, 0x55, 0x89, 0xd5, 0x8b, 0x54, 0x2e, 0x0a,
    0x89, 0xd8, 0x03, 0x5c, 0x2e, 0x02, 0x8b, 0x4c, 0x2e, 0x06, 0x8b, 0x12, 0xe8, 0x8b, 0xff, 0xff, 0xff, 0x4f, 0x7f, 0xe8,
    0x5d, 0xeb, 0x14, 0x55, 0x89, 0xd5, 0x89, 0xd8, 0x03, 0x5c, 0x2e, 0x02, 0x89, 0xf2, 0xe8, 0x45, 0xff, 0xff, 0xff, 0x4f,
    0x7f, 0xf0, 0x5d, 0x5f, 0x5e, 0x5b, 0xc3, 0x90, 0xb9, 0x01, 0x00, 0x00, 0x00, 0xe9, 0x62, 0xff, 0xff, 0xff, 0xc3,
];
const RTL_INIT_ARRAY_WILD: [(usize, usize); 1] = [(60, 64)];
const RTL_FIN_RECORD: [u8; 49] = [
    0x31, 0xc9, 0x53, 0x8a, 0x4a, 0x01, 0x56, 0x57, 0x89, 0xc3, 0x8d, 0x74, 0x11, 0x0a, 0x8b, 0x7c, 0x11, 0x06, 0x8b, 0x16,
    0x8b, 0x46, 0x04, 0x01, 0xd8, 0x8b, 0x12, 0xb9, 0x01, 0x00, 0x00, 0x00, 0xe8, 0x27, 0x00, 0x00, 0x00, 0x83, 0xc6, 0x08,
    0x4f, 0x7f, 0xe7, 0x89, 0xd8, 0x5f, 0x5e, 0x5b, 0xc3,
];
const RTL_FIN_ARRAY: [u8; 234] = [
    0x83, 0xf9, 0x00, 0x0f, 0x84, 0xe0, 0x00, 0x00, 0x00, 0x50, 0x53, 0x56, 0x57, 0x89, 0xc3, 0x89, 0xd6, 0x89, 0xcf, 0x31,
    0xd2, 0x8a, 0x06, 0x8a, 0x56, 0x01, 0x3c, 0x0a, 0x74, 0x25, 0x3c, 0x0b, 0x74, 0x3e, 0x3c, 0x0c, 0x74, 0x51, 0x3c, 0x0d,
    0x74, 0x5c, 0x3c, 0x0e, 0x74, 0x76, 0x3c, 0x0f, 0x0f, 0x84, 0x84, 0x00, 0x00, 0x00, 0x3c, 0x11, 0x0f, 0x84, 0x8b, 0x00,
    0x00, 0x00, 0xe9, 0x97, 0x00, 0x00, 0x00, 0x83, 0xf9, 0x01, 0x89, 0xd8, 0x7f, 0x0a, 0xe8, 0xb1, 0xf3, 0xff, 0xff, 0xe9,
    0x91, 0x00, 0x00, 0x00, 0x89, 0xca, 0xe8, 0xc9, 0xf3, 0xff, 0xff, 0xe9, 0x85, 0x00, 0x00, 0x00, 0x83, 0xf9, 0x01, 0x89,
    0xd8, 0x7f, 0x07, 0xe8, 0xc8, 0xfb, 0xff, 0xff, 0xeb, 0x77, 0x89, 0xca, 0xe8, 0xd7, 0xfb, 0xff, 0xff, 0xeb, 0x6e, 0x89,
    0xd8, 0x83, 0xc3, 0x10, 0xe8, 0x67, 0xff, 0xff, 0xff, 0x4f, 0x7f, 0xf3, 0xeb, 0x5f, 0x55, 0x89, 0xd5, 0x8b, 0x54, 0x2e,
    0x0a, 0x89, 0xd8, 0x03, 0x5c, 0x2e, 0x02, 0x8b, 0x4c, 0x2e, 0x06, 0x8b, 0x12, 0xe8, 0x62, 0xff, 0xff, 0xff, 0x4f, 0x7f,
    0xe8, 0x5d, 0xeb, 0x41, 0x55, 0x89, 0xd5, 0x89, 0xd8, 0x03, 0x5c, 0x2e, 0x02, 0x89, 0xf2, 0xe8, 0x00, 0xff, 0xff, 0xff,
    0x4f, 0x7f, 0xf0, 0x5d, 0xeb, 0x2b, 0x89, 0xd8, 0x83, 0xc3, 0x04, 0xe8, 0x18, 0x10, 0x00, 0x00, 0x4f, 0x7f, 0xf3, 0xeb,
    0x1c, 0x89, 0xd8, 0x89, 0xf2, 0x83, 0xc3, 0x04, 0xe8, 0x23, 0x09, 0x00, 0x00, 0x4f, 0x7f, 0xf1, 0xeb, 0x0b, 0x5f, 0x5e,
    0x5b, 0x58, 0xb0, 0x02, 0xe9, 0xcf, 0xc8, 0xff, 0xff, 0x5f, 0x5e, 0x5b, 0x58, 0xc3,
];
const RTL_FIN_ARRAY_WILD: [(usize, usize); 1] = [(225, 229)];
const RTL_FIN_ARRAY_LSTRCLR_OFFSET: u32 = 0x4b;
const RTL_FIN_ARRAY_DYNCLEAR_OFFSET: u32 = 0xd1;
const RTL_LSTRCLR: [u8; 35] = [
    0x8b, 0x10, 0x85, 0xd2, 0x74, 0x1c, 0xc7, 0x00, 0x00, 0x00, 0x00, 0x00, 0x8b, 0x4a, 0xf8, 0x49, 0x7c, 0x10, 0xf0, 0xff,
    0x4a, 0xf8, 0x75, 0x0a, 0x50, 0x8d, 0x42, 0xf8, 0xe8, 0x5f, 0xd4, 0xff, 0xff, 0x58, 0xc3,
];
const RTL_LSTRCLR_WILD: [(usize, usize); 1] = [(29, 33)];
const RTL_DYNCLEAR: [u8; 58] = [
    0x8b, 0x08, 0x85, 0xc9, 0x74, 0x33, 0xc7, 0x00, 0x00, 0x00, 0x00, 0x00, 0xf0, 0xff, 0x49, 0xf8, 0x75, 0x27, 0x50, 0x89,
    0xc8, 0x31, 0xc9, 0x8a, 0x4a, 0x01, 0x8b, 0x54, 0x11, 0x06, 0x85, 0xd2, 0x74, 0x0e, 0x8b, 0x48, 0xfc, 0x85, 0xc9, 0x74,
    0x07, 0x8b, 0x12, 0xe8, 0xd8, 0xf5, 0xff, 0xff, 0x83, 0xe8, 0x08, 0xe8, 0x50, 0xbe, 0xff, 0xff, 0x58, 0xc3,
];
const RTL_DYNCLEAR_WILD: [(usize, usize); 2] = [(44, 48), (52, 56)];

unsafe fn rtl_bytes_match(acc: &WbufAccess, addr: u32, bytes: &[u8], wild: &[(usize, usize)]) -> bool {
    if !wbuf_ok(acc, addr, bytes.len() as u32, false) || memory::in_mapped_range(addr) {
        return false;
    }
    let base = memory::mem8.add(addr as usize);
    for (i, &b) in bytes.iter().enumerate() {
        if wild.iter().any(|&(s, e)| i >= s && i < e) {
            continue;
        }
        if *base.add(i) != b {
            return false;
        }
    }
    true
}

unsafe fn rtl_call_target(addr: u32) -> u32 { addr.wrapping_add(5).wrapping_add(wbuf_read_u32(addr + 1)) }

unsafe fn rtl_fin_array_ok(acc: &WbufAccess, fin: u32) -> bool {
    rtl_bytes_match(acc, fin, &RTL_FIN_ARRAY, &RTL_FIN_ARRAY_WILD)
        && rtl_bytes_match(acc, rtl_call_target(fin + RTL_FIN_ARRAY_LSTRCLR_OFFSET - 1), &RTL_LSTRCLR, &RTL_LSTRCLR_WILD)
        && rtl_bytes_match(acc, rtl_call_target(fin + RTL_FIN_ARRAY_DYNCLEAR_OFFSET - 1), &RTL_DYNCLEAR, &RTL_DYNCLEAR_WILD)
}

unsafe fn delphi_rtl_kind(acc: &WbufAccess, target: u32) -> i32 {
    if !DELPHI_RTL_FUSION {
        return -1;
    }
    let first = match wbuf_ok(acc, target, 4, false) {
        true => wbuf_read_u32(target),
        false => return -1,
    };
    match first & 0xFFFF {
        0xc931 => {
            if rtl_bytes_match(acc, target, &RTL_INIT_RECORD, &[])
                && rtl_bytes_match(acc, target + 0x30, &RTL_INIT_ARRAY, &RTL_INIT_ARRAY_WILD)
            {
                return RTL_INIT_RECORD_KIND;
            }
            if rtl_bytes_match(acc, target, &RTL_FIN_RECORD, &[]) && rtl_fin_array_ok(acc, target + 0x4c) {
                return RTL_FIN_RECORD_KIND;
            }
            -1
        },
        0xc985 => {
            if rtl_bytes_match(acc, target, &RTL_INIT_ARRAY, &RTL_INIT_ARRAY_WILD)
                && rtl_bytes_match(acc, target.wrapping_sub(0x30), &RTL_INIT_RECORD, &[])
            {
                RTL_INIT_ARRAY_KIND
            }
            else {
                -1
            }
        },
        0x8354 => {
            if rtl_dyn_setlen_ok(acc, target) { RTL_DYN_SETLEN_KIND } else { -1 }
        },
        0xf983 => {
            if rtl_fin_array_ok(acc, target) && rtl_bytes_match(acc, target.wrapping_sub(0x4c), &RTL_FIN_RECORD, &[]) {
                RTL_FIN_ARRAY_KIND
            }
            else {
                -1
            }
        },
        _ => -1,
    }
}

const RTL_MAX_DEPTH: u32 = 12;
const RTL_MAX_SLOTS: u32 = 1 << 16;

unsafe fn rtl_field_table(acc: &WbufAccess, ti: u32) -> Option<(u32, u32, u32)> {
    if !wbuf_ok(acc, ti, 2, false) {
        return None;
    }
    let name = *memory::mem8.add(ti as usize + 1) as u32;
    let head = ti.wrapping_add(name);
    if !wbuf_ok(acc, head + 2, 8, false) {
        return None;
    }
    Some((wbuf_read_u32(head + 2), wbuf_read_u32(head + 6), head + 10))
}

unsafe fn rtl_init_array(acc: &WbufAccess, p: u32, ti: u32, count: u32, depth: u32, budget: &mut u32) -> bool {
    if count == 0 {
        return true;
    }
    if depth > RTL_MAX_DEPTH || count > *budget || !wbuf_ok(acc, ti, 2, false) {
        return false;
    }
    *budget -= count;
    let kind = *memory::mem8.add(ti as usize);
    match kind {
        0x0a | 0x0b | 0x0f | 0x11 | 0x0c => {
            let stride = if kind == 0x0c { 16 } else { 4 };
            let bytes = match count.checked_mul(stride) {
                Some(b) => b,
                None => return false,
            };
            if !wbuf_ok(acc, p, bytes, true) {
                return false;
            }
            std::ptr::write_bytes(memory::mem8.add(p as usize), 0, bytes as usize);
            true
        },
        0x0d => {
            let (size, elems, fields) = match rtl_field_table(acc, ti) {
                Some(t) => t,
                None => return false,
            };
            if !wbuf_ok(acc, fields, 4, false) {
                return false;
            }
            let pp = wbuf_read_u32(fields);
            if !wbuf_ok(acc, pp, 4, false) {
                return false;
            }
            let inner = wbuf_read_u32(pp);
            let mut q = p;
            for _ in 0..count {
                if !rtl_init_array(acc, q, inner, elems, depth + 1, budget) {
                    return false;
                }
                q = q.wrapping_add(size);
            }
            true
        },
        0x0e => {
            let (size, _, _) = match rtl_field_table(acc, ti) {
                Some(t) => t,
                None => return false,
            };
            let mut q = p;
            for _ in 0..count {
                if !rtl_init_record(acc, q, ti, depth + 1, budget) {
                    return false;
                }
                q = q.wrapping_add(size);
            }
            true
        },
        _ => false,
    }
}

unsafe fn rtl_init_record(acc: &WbufAccess, p: u32, ti: u32, depth: u32, budget: &mut u32) -> bool {
    let (_, n, fields) = match rtl_field_table(acc, ti) {
        Some(t) => t,
        None => return false,
    };
    if n == 0 {
        return true;
    }
    if n > *budget || !wbuf_ok(acc, fields, n.wrapping_mul(8), false) {
        return false;
    }
    for i in 0..n {
        let pp = wbuf_read_u32(fields + i * 8);
        let off = wbuf_read_u32(fields + i * 8 + 4);
        if !wbuf_ok(acc, pp, 4, false) {
            return false;
        }
        if !rtl_init_array(acc, p.wrapping_add(off), wbuf_read_u32(pp), 1, depth + 1, budget) {
            return false;
        }
    }
    true
}

struct RtlRelease {
    slots: Vec<u32>,
    refs: Vec<(u32, u32)>,
}

impl RtlRelease {
    fn take(&mut self, ptr: u32) -> u32 {
        for e in self.refs.iter_mut() {
            if e.0 == ptr {
                e.1 += 1;
                return e.1;
            }
        }
        self.refs.push((ptr, 1));
        1
    }
}

unsafe fn rtl_fin_plan(acc: &WbufAccess, p: u32, ti: u32, count: u32, depth: u32, plan: &mut RtlRelease) -> bool {
    if count == 0 {
        return true;
    }
    if depth > RTL_MAX_DEPTH || plan.slots.len() as u32 + count > RTL_MAX_SLOTS || !wbuf_ok(acc, ti, 2, false) {
        return false;
    }
    let kind = *memory::mem8.add(ti as usize);
    match kind {
        0x0a | 0x11 => {
            let bytes = match count.checked_mul(4) {
                Some(b) => b,
                None => return false,
            };
            if !wbuf_ok(acc, p, bytes, true) {
                return false;
            }
            for i in 0..count {
                let slot = p + i * 4;
                let s = wbuf_read_u32(slot);
                if s == 0 {
                    continue;
                }
                let hdr = match s.checked_sub(8) {
                    Some(h) => h,
                    None => return false,
                };
                if !wbuf_ok(acc, hdr, 4, true) {
                    return false;
                }
                let rc = wbuf_read_u32(hdr) as i32;
                if kind == 0x0a && rc <= 0 {
                    plan.slots.push(slot);
                    continue;
                }
                let taken = plan.take(s) as i32;
                if rc <= 0 || rc - taken < 1 {
                    return false;
                }
                plan.slots.push(slot);
            }
            true
        },
        0x0b | 0x0f => {
            let bytes = match count.checked_mul(4) {
                Some(b) => b,
                None => return false,
            };
            if !wbuf_ok(acc, p, bytes, false) {
                return false;
            }
            (0..count).all(|i| wbuf_read_u32(p + i * 4) == 0)
        },
        0x0c => {
            let bytes = match count.checked_mul(16) {
                Some(b) => b,
                None => return false,
            };
            if !wbuf_ok(acc, p, bytes, false) {
                return false;
            }
            (0..count).all(|i| (wbuf_read_u32(p + i * 16) & 0xFFFF) == 0)
        },
        0x0d => {
            let (size, elems, fields) = match rtl_field_table(acc, ti) {
                Some(t) => t,
                None => return false,
            };
            if !wbuf_ok(acc, fields, 4, false) {
                return false;
            }
            let pp = wbuf_read_u32(fields);
            if !wbuf_ok(acc, pp, 4, false) {
                return false;
            }
            let inner = wbuf_read_u32(pp);
            let mut q = p;
            for _ in 0..count {
                if !rtl_fin_plan(acc, q, inner, elems, depth + 1, plan) {
                    return false;
                }
                q = q.wrapping_add(size);
            }
            true
        },
        0x0e => {
            let (size, n, fields) = match rtl_field_table(acc, ti) {
                Some(t) => t,
                None => return false,
            };
            if n > 0 && !wbuf_ok(acc, fields, n.wrapping_mul(8), false) {
                return false;
            }
            let mut q = p;
            for _ in 0..count {
                for f in 0..n {
                    let pp = wbuf_read_u32(fields + f * 8);
                    let off = wbuf_read_u32(fields + f * 8 + 4);
                    if !wbuf_ok(acc, pp, 4, false) {
                        return false;
                    }
                    if !rtl_fin_plan(acc, q.wrapping_add(off), wbuf_read_u32(pp), 1, depth + 1, plan) {
                        return false;
                    }
                }
                q = q.wrapping_add(size);
            }
            true
        },
        _ => false,
    }
}

unsafe fn rtl_fin_apply(plan: &RtlRelease) {
    for &slot in plan.slots.iter() {
        let s = wbuf_read_u32(slot);
        wbuf_write_u32(slot, 0);
        let rc = wbuf_read_u32(s - 8) as i32;
        if rc > 0 {
            wbuf_write_u32(s - 8, (rc - 1) as u32);
        }
    }
}

unsafe fn rtl_dyn_setlen(acc: &WbufAccess, esp: u32, var: u32, ti: u32, dims: u32) -> bool {
    if dims != 1 || !wbuf_ok(acc, esp + 4, 4, false) || !wbuf_ok(acc, var, 4, true) || !wbuf_ok(acc, ti, 2, false) {
        return false;
    }
    let len = wbuf_read_u32(esp + 4) as i32;
    let a = wbuf_read_u32(var);
    if len < 0 {
        return false;
    }
    if a == 0 {
        return len == 0;
    }
    let hdr = match a.checked_sub(8) {
        Some(h) => h,
        None => return false,
    };
    if !wbuf_ok(acc, hdr, 8, true) {
        return false;
    }
    let rc = wbuf_read_u32(hdr) as i32;
    let old = wbuf_read_u32(hdr + 4) as i32;
    if len == 0 {
        if rc <= 1 {
            return false;
        }
        wbuf_write_u32(var, 0);
        wbuf_write_u32(hdr, (rc - 1) as u32);
        return true;
    }
    rc == 1 && old == len
}

unsafe fn delphi_rtl_call(acc: &WbufAccess, esp: u32, kind: i32) -> i32 {
    let p = DELPHI_IN_EAX as u32;
    let ti = DELPHI_IN_EDX as u32;
    let count = DELPHI_IN_ECX as u32;
    let ok = match kind {
        RTL_INIT_RECORD_KIND => rtl_init_record(acc, p, ti, 0, &mut RTL_MAX_SLOTS.clone()),
        RTL_INIT_ARRAY_KIND => rtl_init_array(acc, p, ti, count, 0, &mut RTL_MAX_SLOTS.clone()),
        RTL_DYN_SETLEN_KIND => rtl_dyn_setlen(acc, esp, p, ti, count),
        RTL_FIN_RECORD_KIND | RTL_FIN_ARRAY_KIND => {
            let mut plan = RtlRelease { slots: Vec::new(), refs: Vec::new() };
            let planned = if kind == RTL_FIN_RECORD_KIND {
                wbuf_ok(acc, ti, 1, false) && *memory::mem8.add(ti as usize) == 0x0e && rtl_fin_plan(acc, p, ti, 1, 0, &mut plan)
            }
            else {
                rtl_fin_plan(acc, p, ti, count, 0, &mut plan)
            };
            if planned {
                rtl_fin_apply(&plan);
            }
            planned
        },
        _ => false,
    };
    if !ok {
        DELPHI_RTL_FALLBACKS = DELPHI_RTL_FALLBACKS.wrapping_add(1);
        DELPHI_RTL_FALLBACK_KIND[(kind & 15) as usize] = DELPHI_RTL_FALLBACK_KIND[(kind & 15) as usize].wrapping_add(1);
        DELPHI_RTL_LAST_FAIL_KIND = kind;
        return delphi_miss(6);
    }
    DELPHI_RTL_HITS = DELPHI_RTL_HITS.wrapping_add(1);
    DELPHI_CALL_EAX = p as i32;
    DELPHI_CALL_ECX = count as i32;
    DELPHI_CALL_EDX = ti as i32;
    DELPHI_CALL_ESP = (esp + 4) as i32;
    kind
}

static mut GM8_VERTEX_HLE: bool = false;
static mut GM8_VERTEX_HITS: u32 = 0;
static mut GM8_VERTEX_FALLBACKS: u32 = 0;
#[no_mangle]
pub fn set_jit_gm8_vertex_hle(on: u32) { unsafe { GM8_VERTEX_HLE = on != 0 } }
#[no_mangle]
pub fn get_jit_gm8_vertex_hle() -> u32 { unsafe { GM8_VERTEX_HLE as u32 } }
#[no_mangle]
pub unsafe fn jit_gm8_vertex_hits() -> u32 { GM8_VERTEX_HITS }
#[no_mangle]
pub unsafe fn jit_gm8_vertex_fallbacks() -> u32 { GM8_VERTEX_FALLBACKS }

const GM8_VERTEX_KIND: i32 = 16;
const GM8_VERTEX_COUNT: u32 = 0x58d36c;
const GM8_VERTEX_ARRAY: u32 = 0x5ade18;
const GM8_VERTEX_COLOUR: u32 = 0x58d344;
const GM8_VERTEX_LIMIT: i32 = 0x7d00;
const GM8_ROUND_FROM_ACOL: i64 = -627456;

const GM8_V0: [u8; 152] = [
    0x55, 0x8b, 0xec, 0x83, 0xc4, 0xf4, 0x53, 0x81, 0x3d, 0x6c, 0xd3, 0x58, 0x00, 0x00, 0x7d, 0x00, 0x00, 0x7f, 0x7e, 0xa1,
    0x6c, 0xd3, 0x58, 0x00, 0x8d, 0x04, 0xc0, 0x8d, 0x1c, 0x85, 0x18, 0xde, 0x5a, 0x00, 0xdd, 0x45, 0x18, 0x83, 0xc4, 0xfc,
    0xd9, 0x1c, 0x24, 0x9b, 0xdd, 0x45, 0x10, 0x83, 0xc4, 0xfc, 0xd9, 0x1c, 0x24, 0x9b, 0xdd, 0x45, 0x08, 0x83, 0xc4, 0xfc,
    0xd9, 0x1c, 0x24, 0x9b, 0x8d, 0x45, 0xf4, 0xe8, 0xbc, 0xaf, 0xff, 0xff, 0x8b, 0x45, 0xf4, 0x89, 0x03, 0x8b, 0x45, 0xf8,
    0x89, 0x43, 0x04, 0x8b, 0x45, 0xfc, 0x89, 0x43, 0x08, 0x6a, 0x00, 0x6a, 0x00, 0x6a, 0x00, 0x8d, 0x45, 0xf4, 0xe8, 0x9d,
    0xaf, 0xff, 0xff, 0x8b, 0x45, 0xf4, 0x89, 0x43, 0x0c, 0x8b, 0x45, 0xf8, 0x89, 0x43, 0x10, 0x8b, 0x45, 0xfc, 0x89, 0x43,
    0x14, 0xe8, 0xf6, 0xd4, 0xff, 0xff, 0x89, 0x43, 0x18, 0x33, 0xc0, 0x89, 0x43, 0x1c, 0x33, 0xc0, 0x89, 0x43, 0x20, 0xff,
    0x05, 0x6c, 0xd3, 0x58, 0x00, 0x5b, 0x8b, 0xe5, 0x5d, 0xc2, 0x18, 0x00,
];
const GM8_V1: [u8; 168] = [
    0x55, 0x8b, 0xec, 0x83, 0xc4, 0xf4, 0x53, 0x56, 0x8b, 0xf0, 0x81, 0x3d, 0x6c, 0xd3, 0x58, 0x00, 0x00, 0x7d, 0x00, 0x00,
    0x0f, 0x8f, 0x86, 0x00, 0x00, 0x00, 0xa1, 0x6c, 0xd3, 0x58, 0x00, 0x8d, 0x04, 0xc0, 0x8d, 0x1c, 0x85, 0x18, 0xde, 0x5a,
    0x00, 0xdd, 0x45, 0x20, 0x83, 0xc4, 0xfc, 0xd9, 0x1c, 0x24, 0x9b, 0xdd, 0x45, 0x18, 0x83, 0xc4, 0xfc, 0xd9, 0x1c, 0x24,
    0x9b, 0xdd, 0x45, 0x10, 0x83, 0xc4, 0xfc, 0xd9, 0x1c, 0x24, 0x9b, 0x8d, 0x45, 0xf4, 0xe8, 0x1d, 0xaf, 0xff, 0xff, 0x8b,
    0x45, 0xf4, 0x89, 0x03, 0x8b, 0x45, 0xf8, 0x89, 0x43, 0x04, 0x8b, 0x45, 0xfc, 0x89, 0x43, 0x08, 0x6a, 0x00, 0x6a, 0x00,
    0x6a, 0x00, 0x8d, 0x45, 0xf4, 0xe8, 0xfe, 0xae, 0xff, 0xff, 0x8b, 0x45, 0xf4, 0x89, 0x43, 0x0c, 0x8b, 0x45, 0xf8, 0x89,
    0x43, 0x10, 0x8b, 0x45, 0xfc, 0x89, 0x43, 0x14, 0xff, 0x75, 0x0c, 0xff, 0x75, 0x08, 0x8b, 0xc6, 0xe8, 0x47, 0xd1, 0xff,
    0xff, 0x89, 0x43, 0x18, 0x33, 0xc0, 0x89, 0x43, 0x1c, 0x33, 0xc0, 0x89, 0x43, 0x20, 0xff, 0x05, 0x6c, 0xd3, 0x58, 0x00,
    0x5e, 0x5b, 0x8b, 0xe5, 0x5d, 0xc2, 0x20, 0x00,
];
const GM8_V2: [u8; 160] = [
    0x55, 0x8b, 0xec, 0x83, 0xc4, 0xf4, 0x53, 0x81, 0x3d, 0x6c, 0xd3, 0x58, 0x00, 0x00, 0x7d, 0x00, 0x00, 0x0f, 0x8f, 0x82,
    0x00, 0x00, 0x00, 0xa1, 0x6c, 0xd3, 0x58, 0x00, 0x8d, 0x04, 0xc0, 0x8d, 0x1c, 0x85, 0x18, 0xde, 0x5a, 0x00, 0xdd, 0x45,
    0x28, 0x83, 0xc4, 0xfc, 0xd9, 0x1c, 0x24, 0x9b, 0xdd, 0x45, 0x20, 0x83, 0xc4, 0xfc, 0xd9, 0x1c, 0x24, 0x9b, 0xdd, 0x45,
    0x18, 0x83, 0xc4, 0xfc, 0xd9, 0x1c, 0x24, 0x9b, 0x8d, 0x45, 0xf4, 0xe8, 0x78, 0xae, 0xff, 0xff, 0x8b, 0x45, 0xf4, 0x89,
    0x03, 0x8b, 0x45, 0xf8, 0x89, 0x43, 0x04, 0x8b, 0x45, 0xfc, 0x89, 0x43, 0x08, 0x6a, 0x00, 0x6a, 0x00, 0x6a, 0x00, 0x8d,
    0x45, 0xf4, 0xe8, 0x59, 0xae, 0xff, 0xff, 0x8b, 0x45, 0xf4, 0x89, 0x43, 0x0c, 0x8b, 0x45, 0xf8, 0x89, 0x43, 0x10, 0x8b,
    0x45, 0xfc, 0x89, 0x43, 0x14, 0xe8, 0xb2, 0xd3, 0xff, 0xff, 0x89, 0x43, 0x18, 0xdd, 0x45, 0x10, 0xd9, 0x5b, 0x1c, 0x9b,
    0xdd, 0x45, 0x08, 0xd9, 0x5b, 0x20, 0x9b, 0xff, 0x05, 0x6c, 0xd3, 0x58, 0x00, 0x5b, 0x8b, 0xe5, 0x5d, 0xc2, 0x28, 0x00,
];
const GM8_V3: [u8; 172] = [
    0x55, 0x8b, 0xec, 0x83, 0xc4, 0xf4, 0x53, 0x56, 0x8b, 0xf0, 0x81, 0x3d, 0x6c, 0xd3, 0x58, 0x00, 0x00, 0x7d, 0x00, 0x00,
    0x0f, 0x8f, 0x8a, 0x00, 0x00, 0x00, 0xa1, 0x6c, 0xd3, 0x58, 0x00, 0x8d, 0x04, 0xc0, 0x8d, 0x1c, 0x85, 0x18, 0xde, 0x5a,
    0x00, 0xdd, 0x45, 0x30, 0x83, 0xc4, 0xfc, 0xd9, 0x1c, 0x24, 0x9b, 0xdd, 0x45, 0x28, 0x83, 0xc4, 0xfc, 0xd9, 0x1c, 0x24,
    0x9b, 0xdd, 0x45, 0x20, 0x83, 0xc4, 0xfc, 0xd9, 0x1c, 0x24, 0x9b, 0x8d, 0x45, 0xf4, 0xe8, 0xd5, 0xad, 0xff, 0xff, 0x8b,
    0x45, 0xf4, 0x89, 0x03, 0x8b, 0x45, 0xf8, 0x89, 0x43, 0x04, 0x8b, 0x45, 0xfc, 0x89, 0x43, 0x08, 0x6a, 0x00, 0x6a, 0x00,
    0x6a, 0x00, 0x8d, 0x45, 0xf4, 0xe8, 0xb6, 0xad, 0xff, 0xff, 0x8b, 0x45, 0xf4, 0x89, 0x43, 0x0c, 0x8b, 0x45, 0xf8, 0x89,
    0x43, 0x10, 0x8b, 0x45, 0xfc, 0x89, 0x43, 0x14, 0xff, 0x75, 0x0c, 0xff, 0x75, 0x08, 0x8b, 0xc6, 0xe8, 0xff, 0xcf, 0xff,
    0xff, 0x89, 0x43, 0x18, 0xdd, 0x45, 0x18, 0xd9, 0x5b, 0x1c, 0x9b, 0xdd, 0x45, 0x10, 0xd9, 0x5b, 0x20, 0x9b, 0xff, 0x05,
    0x6c, 0xd3, 0x58, 0x00, 0x5e, 0x5b, 0x8b, 0xe5, 0x5d, 0xc2, 0x30, 0x00,
];
const GM8_V4: [u8; 180] = [
    0x55, 0x8b, 0xec, 0x83, 0xc4, 0xf4, 0x53, 0x81, 0x3d, 0x6c, 0xd3, 0x58, 0x00, 0x00, 0x7d, 0x00, 0x00, 0x0f, 0x8f, 0x96,
    0x00, 0x00, 0x00, 0xa1, 0x6c, 0xd3, 0x58, 0x00, 0x8d, 0x04, 0xc0, 0x8d, 0x1c, 0x85, 0x18, 0xde, 0x5a, 0x00, 0xdd, 0x45,
    0x30, 0x83, 0xc4, 0xfc, 0xd9, 0x1c, 0x24, 0x9b, 0xdd, 0x45, 0x28, 0x83, 0xc4, 0xfc, 0xd9, 0x1c, 0x24, 0x9b, 0xdd, 0x45,
    0x20, 0x83, 0xc4, 0xfc, 0xd9, 0x1c, 0x24, 0x9b, 0x8d, 0x45, 0xf4, 0xe8, 0x2c, 0xad, 0xff, 0xff, 0x8b, 0x45, 0xf4, 0x89,
    0x03, 0x8b, 0x45, 0xf8, 0x89, 0x43, 0x04, 0x8b, 0x45, 0xfc, 0x89, 0x43, 0x08, 0xdd, 0x45, 0x18, 0x83, 0xc4, 0xfc, 0xd9,
    0x1c, 0x24, 0x9b, 0xdd, 0x45, 0x10, 0x83, 0xc4, 0xfc, 0xd9, 0x1c, 0x24, 0x9b, 0xdd, 0x45, 0x08, 0x83, 0xc4, 0xfc, 0xd9,
    0x1c, 0x24, 0x9b, 0x8d, 0x45, 0xf4, 0xe8, 0xf5, 0xac, 0xff, 0xff, 0x8b, 0x45, 0xf4, 0x89, 0x43, 0x0c, 0x8b, 0x45, 0xf8,
    0x89, 0x43, 0x10, 0x8b, 0x45, 0xfc, 0x89, 0x43, 0x14, 0xe8, 0x4e, 0xd2, 0xff, 0xff, 0x89, 0x43, 0x18, 0x33, 0xc0, 0x89,
    0x43, 0x1c, 0x33, 0xc0, 0x89, 0x43, 0x20, 0xff, 0x05, 0x6c, 0xd3, 0x58, 0x00, 0x5b, 0x8b, 0xe5, 0x5d, 0xc2, 0x30, 0x00,
];
const GM8_V5: [u8; 192] = [
    0x55, 0x8b, 0xec, 0x83, 0xc4, 0xf4, 0x53, 0x56, 0x8b, 0xf0, 0x81, 0x3d, 0x6c, 0xd3, 0x58, 0x00, 0x00, 0x7d, 0x00, 0x00,
    0x0f, 0x8f, 0x9e, 0x00, 0x00, 0x00, 0xa1, 0x6c, 0xd3, 0x58, 0x00, 0x8d, 0x04, 0xc0, 0x8d, 0x1c, 0x85, 0x18, 0xde, 0x5a,
    0x00, 0xdd, 0x45, 0x38, 0x83, 0xc4, 0xfc, 0xd9, 0x1c, 0x24, 0x9b, 0xdd, 0x45, 0x30, 0x83, 0xc4, 0xfc, 0xd9, 0x1c, 0x24,
    0x9b, 0xdd, 0x45, 0x28, 0x83, 0xc4, 0xfc, 0xd9, 0x1c, 0x24, 0x9b, 0x8d, 0x45, 0xf4, 0xe8, 0x75, 0xac, 0xff, 0xff, 0x8b,
    0x45, 0xf4, 0x89, 0x03, 0x8b, 0x45, 0xf8, 0x89, 0x43, 0x04, 0x8b, 0x45, 0xfc, 0x89, 0x43, 0x08, 0xdd, 0x45, 0x20, 0x83,
    0xc4, 0xfc, 0xd9, 0x1c, 0x24, 0x9b, 0xdd, 0x45, 0x18, 0x83, 0xc4, 0xfc, 0xd9, 0x1c, 0x24, 0x9b, 0xdd, 0x45, 0x10, 0x83,
    0xc4, 0xfc, 0xd9, 0x1c, 0x24, 0x9b, 0x8d, 0x45, 0xf4, 0xe8, 0x3e, 0xac, 0xff, 0xff, 0x8b, 0x45, 0xf4, 0x89, 0x43, 0x0c,
    0x8b, 0x45, 0xf8, 0x89, 0x43, 0x10, 0x8b, 0x45, 0xfc, 0x89, 0x43, 0x14, 0xff, 0x75, 0x0c, 0xff, 0x75, 0x08, 0x8b, 0xc6,
    0xe8, 0x87, 0xce, 0xff, 0xff, 0x89, 0x43, 0x18, 0x33, 0xc0, 0x89, 0x43, 0x1c, 0x33, 0xc0, 0x89, 0x43, 0x20, 0xff, 0x05,
    0x6c, 0xd3, 0x58, 0x00, 0x5e, 0x5b, 0x8b, 0xe5, 0x5d, 0xc2, 0x38, 0x00,
];
const GM8_V6: [u8; 184] = [
    0x55, 0x8b, 0xec, 0x83, 0xc4, 0xf4, 0x53, 0x81, 0x3d, 0x6c, 0xd3, 0x58, 0x00, 0x00, 0x7d, 0x00, 0x00, 0x0f, 0x8f, 0x9a,
    0x00, 0x00, 0x00, 0xa1, 0x6c, 0xd3, 0x58, 0x00, 0x8d, 0x04, 0xc0, 0x8d, 0x1c, 0x85, 0x18, 0xde, 0x5a, 0x00, 0xdd, 0x45,
    0x40, 0x83, 0xc4, 0xfc, 0xd9, 0x1c, 0x24, 0x9b, 0xdd, 0x45, 0x38, 0x83, 0xc4, 0xfc, 0xd9, 0x1c, 0x24, 0x9b, 0xdd, 0x45,
    0x30, 0x83, 0xc4, 0xfc, 0xd9, 0x1c, 0x24, 0x9b, 0x8d, 0x45, 0xf4, 0xe8, 0xb8, 0xab, 0xff, 0xff, 0x8b, 0x45, 0xf4, 0x89,
    0x03, 0x8b, 0x45, 0xf8, 0x89, 0x43, 0x04, 0x8b, 0x45, 0xfc, 0x89, 0x43, 0x08, 0xdd, 0x45, 0x28, 0x83, 0xc4, 0xfc, 0xd9,
    0x1c, 0x24, 0x9b, 0xdd, 0x45, 0x20, 0x83, 0xc4, 0xfc, 0xd9, 0x1c, 0x24, 0x9b, 0xdd, 0x45, 0x18, 0x83, 0xc4, 0xfc, 0xd9,
    0x1c, 0x24, 0x9b, 0x8d, 0x45, 0xf4, 0xe8, 0x81, 0xab, 0xff, 0xff, 0x8b, 0x45, 0xf4, 0x89, 0x43, 0x0c, 0x8b, 0x45, 0xf8,
    0x89, 0x43, 0x10, 0x8b, 0x45, 0xfc, 0x89, 0x43, 0x14, 0xe8, 0xda, 0xd0, 0xff, 0xff, 0x89, 0x43, 0x18, 0xdd, 0x45, 0x10,
    0xd9, 0x5b, 0x1c, 0x9b, 0xdd, 0x45, 0x08, 0xd9, 0x5b, 0x20, 0x9b, 0xff, 0x05, 0x6c, 0xd3, 0x58, 0x00, 0x5b, 0x8b, 0xe5,
    0x5d, 0xc2, 0x40, 0x00,
];
const GM8_V7: [u8; 196] = [
    0x55, 0x8b, 0xec, 0x83, 0xc4, 0xf4, 0x53, 0x56, 0x8b, 0xf0, 0x81, 0x3d, 0x6c, 0xd3, 0x58, 0x00, 0x00, 0x7d, 0x00, 0x00,
    0x0f, 0x8f, 0xa2, 0x00, 0x00, 0x00, 0xa1, 0x6c, 0xd3, 0x58, 0x00, 0x8d, 0x04, 0xc0, 0x8d, 0x1c, 0x85, 0x18, 0xde, 0x5a,
    0x00, 0xdd, 0x45, 0x48, 0x83, 0xc4, 0xfc, 0xd9, 0x1c, 0x24, 0x9b, 0xdd, 0x45, 0x40, 0x83, 0xc4, 0xfc, 0xd9, 0x1c, 0x24,
    0x9b, 0xdd, 0x45, 0x38, 0x83, 0xc4, 0xfc, 0xd9, 0x1c, 0x24, 0x9b, 0x8d, 0x45, 0xf4, 0xe8, 0xfd, 0xaa, 0xff, 0xff, 0x8b,
    0x45, 0xf4, 0x89, 0x03, 0x8b, 0x45, 0xf8, 0x89, 0x43, 0x04, 0x8b, 0x45, 0xfc, 0x89, 0x43, 0x08, 0xdd, 0x45, 0x30, 0x83,
    0xc4, 0xfc, 0xd9, 0x1c, 0x24, 0x9b, 0xdd, 0x45, 0x28, 0x83, 0xc4, 0xfc, 0xd9, 0x1c, 0x24, 0x9b, 0xdd, 0x45, 0x20, 0x83,
    0xc4, 0xfc, 0xd9, 0x1c, 0x24, 0x9b, 0x8d, 0x45, 0xf4, 0xe8, 0xc6, 0xaa, 0xff, 0xff, 0x8b, 0x45, 0xf4, 0x89, 0x43, 0x0c,
    0x8b, 0x45, 0xf8, 0x89, 0x43, 0x10, 0x8b, 0x45, 0xfc, 0x89, 0x43, 0x14, 0xff, 0x75, 0x0c, 0xff, 0x75, 0x08, 0x8b, 0xc6,
    0xe8, 0x0f, 0xcd, 0xff, 0xff, 0x89, 0x43, 0x18, 0xdd, 0x45, 0x18, 0xd9, 0x5b, 0x1c, 0x9b, 0xdd, 0x45, 0x10, 0xd9, 0x5b,
    0x20, 0x9b, 0xff, 0x05, 0x6c, 0xd3, 0x58, 0x00, 0x5e, 0x5b, 0x8b, 0xe5, 0x5d, 0xc2, 0x48, 0x00,
];
const GM8_VEC: [u8; 24] = [
    0x55, 0x8b, 0xec, 0x8b, 0x55, 0x10, 0x89, 0x10, 0x8b, 0x55, 0x0c, 0x89, 0x50, 0x04, 0x8b, 0x55, 0x08, 0x89, 0x50, 0x08,
    0x5d, 0xc2, 0x0c, 0x00,
];
const GM8_GCOL: [u8; 6] = [
    0xa1, 0x44, 0xd3, 0x58, 0x00, 0xc3,
];
const GM8_ACOL: [u8; 172] = [
    0x55, 0x8b, 0xec, 0x83, 0xc4, 0xe0, 0x53, 0x8b, 0xd8, 0xd9, 0x05, 0x3c, 0xc8, 0x49, 0x00, 0xdc, 0x4d, 0x08, 0xd8, 0x1d,
    0x40, 0xc8, 0x49, 0x00, 0x9b, 0xdf, 0xe0, 0x9e, 0x73, 0x0e, 0x33, 0xc0, 0x89, 0x45, 0xf0, 0x89, 0x45, 0xf4, 0x66, 0x89,
    0x45, 0xf8, 0xeb, 0x0d, 0xd9, 0x05, 0x3c, 0xc8, 0x49, 0x00, 0xdc, 0x4d, 0x08, 0xdb, 0x7d, 0xf0, 0x9b, 0xdb, 0x6d, 0xf0,
    0xd8, 0x1d, 0x3c, 0xc8, 0x49, 0x00, 0x9b, 0xdf, 0xe0, 0x9e, 0x76, 0x14, 0x33, 0xc0, 0x89, 0x45, 0xe0, 0xc7, 0x45, 0xe4,
    0x00, 0x00, 0x00, 0xff, 0x66, 0xc7, 0x45, 0xe8, 0x06, 0x40, 0xeb, 0x14, 0x8b, 0x45, 0xf0, 0x89, 0x45, 0xe0, 0x8b, 0x45,
    0xf4, 0x89, 0x45, 0xe4, 0x66, 0x8b, 0x45, 0xf8, 0x66, 0x89, 0x45, 0xe8, 0xdb, 0x6d, 0xe0, 0xe8, 0x88, 0x6c, 0xf6, 0xff,
    0xc1, 0xe0, 0x18, 0x8b, 0xd3, 0x81, 0xe2, 0xff, 0x00, 0x00, 0x00, 0xc1, 0xe2, 0x10, 0x0b, 0xc2, 0x8b, 0xd3, 0x81, 0xe2,
    0x00, 0xff, 0x00, 0x00, 0x0b, 0xc2, 0xc1, 0xeb, 0x10, 0x81, 0xe3, 0xff, 0x00, 0x00, 0x00, 0x0b, 0xc3, 0x5b, 0x8b, 0xe5,
    0x5d, 0xc2, 0x08, 0x00, 0x00, 0x00, 0x7f, 0x43, 0x00, 0x00, 0x00, 0x00,
];
const GM8_ROUND: [u8; 10] = [
    0x83, 0xec, 0x08, 0xdf, 0x3c, 0x24, 0x9b, 0x58, 0x5a, 0xc3,
];

struct Gm8VertexDesc {
    bytes: &'static [u8],
    pos: [u8; 3],
    normal: [u8; 3],
    uv: [u8; 2],
    alpha: u8,
    ret: u16,
    helper: i64,
    vec: i64,
}

static GM8_VERTEX_DESCS: [Gm8VertexDesc; 8] = [
    Gm8VertexDesc { bytes: &GM8_V0, pos: [24, 16, 8], normal: [0, 0, 0], uv: [0, 0], alpha: 0, ret: 24, helper: -10892 , vec: -20476 },
    Gm8VertexDesc { bytes: &GM8_V1, pos: [32, 24, 16], normal: [0, 0, 0], uv: [0, 0], alpha: 8, ret: 32, helper: -11820 , vec: -20628 },
    Gm8VertexDesc { bytes: &GM8_V2, pos: [40, 32, 24], normal: [0, 0, 0], uv: [16, 8], alpha: 0, ret: 40, helper: -11212 , vec: -20796 },
    Gm8VertexDesc { bytes: &GM8_V3, pos: [48, 40, 32], normal: [0, 0, 0], uv: [24, 16], alpha: 8, ret: 48, helper: -12148 , vec: -20956 },
    Gm8VertexDesc { bytes: &GM8_V4, pos: [48, 40, 32], normal: [24, 16, 8], uv: [0, 0], alpha: 0, ret: 48, helper: -11544 , vec: -21128 },
    Gm8VertexDesc { bytes: &GM8_V5, pos: [56, 48, 40], normal: [32, 24, 16], uv: [0, 0], alpha: 8, ret: 56, helper: -12500 , vec: -21308 },
    Gm8VertexDesc { bytes: &GM8_V6, pos: [64, 56, 48], normal: [40, 32, 24], uv: [16, 8], alpha: 0, ret: 64, helper: -11916 , vec: -21500 },
    Gm8VertexDesc { bytes: &GM8_V7, pos: [72, 64, 56], normal: [48, 40, 32], uv: [24, 16], alpha: 8, ret: 72, helper: -12876 , vec: -21684 },
];

unsafe fn gm8_vertex_kind(acc: &WbufAccess, target: u32) -> i32 {
    if !GM8_VERTEX_HLE {
        return -1;
    }
    for (i, d) in GM8_VERTEX_DESCS.iter().enumerate() {
        if !rtl_bytes_match(acc, target, d.bytes, &[]) {
            continue;
        }
        let vec = (target as i64 + d.vec) as u32;
        let helper = (target as i64 + d.helper) as u32;
        if !rtl_bytes_match(acc, vec, &GM8_VEC, &[]) {
            return -1;
        }
        if d.alpha != 0 {
            if !rtl_bytes_match(acc, helper, &GM8_ACOL, &[])
                || !rtl_bytes_match(acc, (helper as i64 + GM8_ROUND_FROM_ACOL) as u32, &GM8_ROUND, &[])
            {
                return -1;
            }
        }
        else if !rtl_bytes_match(acc, helper, &GM8_GCOL, &[]) {
            return -1;
        }
        return GM8_VERTEX_KIND + i as i32;
    }
    -1
}

#[inline(always)]
unsafe fn gm8_arg_f64(esp: u32, off: u8) -> f64 {
    f64::from_bits(std::ptr::read_unaligned(memory::mem8.add((esp + off as u32 - 4) as usize) as *const u64))
}

unsafe fn gm8_f32(v: f64) -> Option<u32> {
    let f = v as f32;
    if !v.is_finite() || !f.is_finite() {
        return None;
    }
    Some(f.to_bits())
}

struct Gm8Vertex {
    pos: [f64; 3],
    normal: Option<[f64; 3]>,
    uv: Option<[f64; 2]>,
    alpha: Option<(u32, f64)>,
}

struct Gm8Emitted {
    eax: u32,
    edx: u32,
    skipped: bool,
}

unsafe fn gm8_emit(acc: &WbufAccess, v: &Gm8Vertex, edx_in: u32) -> Result<Gm8Emitted, ()> {
    if !crate::softfloat::is_fpu_relaxed() || *global_pointers::fpu_control_word & 0xC00 != 0
        || !wbuf_ok(acc, GM8_VERTEX_COUNT, 4, true)
    {
        return Err(());
    }
    let count = wbuf_read_u32(GM8_VERTEX_COUNT) as i32;
    if count > GM8_VERTEX_LIMIT {
        crate::cpu::arith::cmp32(count, GM8_VERTEX_LIMIT);
        return Ok(Gm8Emitted { eax: 0, edx: edx_in, skipped: true });
    }
    let entry = GM8_VERTEX_ARRAY.wrapping_add((count as u32).wrapping_mul(36));
    if !wbuf_ok(acc, entry, 36, true) {
        return Err(());
    }
    let mut out = [0u32; 9];
    for k in 0..3 {
        out[k] = gm8_f32(v.pos[k]).ok_or(())?;
        if let Some(n) = v.normal {
            out[3 + k] = gm8_f32(n[k]).ok_or(())?;
        }
    }
    let mut sw = *global_pointers::fpu_status_word;
    let colour;
    let mut edx = out[5];
    if let Some((col, alpha)) = v.alpha {
        let a = 255.0f64 * alpha;
        if a.is_nan() {
            return Err(());
        }
        let (r, cc): (f64, u16) = if !(a >= 0.0) {
            (0.0, 0x0100)
        } else if a > 255.0 {
            (255.0, 0)
        } else {
            (a, if a < 255.0 { 0x0100 } else { 0x4000 })
        };
        sw = sw & !0x4700 | cc;
        let q = r.round_ties_even() as i64 as u32;
        colour = q << 24 | (col & 0xff) << 16 | col & 0xff00 | col >> 16 & 0xff;
        edx = col & 0xff00;
    }
    else {
        if !wbuf_ok(acc, GM8_VERTEX_COLOUR, 4, false) {
            return Err(());
        }
        colour = wbuf_read_u32(GM8_VERTEX_COLOUR);
    }
    out[6] = colour;
    if let Some(uv) = v.uv {
        for k in 0..2 {
            out[7 + k] = gm8_f32(uv[k]).ok_or(())?;
        }
    }
    for (k, w) in out.iter().enumerate() {
        wbuf_write_u32(entry + 4 * k as u32, *w);
    }
    *global_pointers::fpu_status_word = sw;
    *global_pointers::flags = *global_pointers::flags & !1 | (v.uv.is_some() && v.alpha.is_none()) as i32;
    *global_pointers::flags_changed &= !1;
    wbuf_write_u32(GM8_VERTEX_COUNT, crate::cpu::arith::inc32(count) as u32);
    Ok(Gm8Emitted { eax: if v.uv.is_some() { colour } else { 0 }, edx, skipped: false })
}

unsafe fn gm8_vertex_call(acc: &WbufAccess, esp: u32, kind: i32) -> i32 {
    let d = &GM8_VERTEX_DESCS[(kind - GM8_VERTEX_KIND) as usize];
    if !wbuf_ok(acc, esp, d.ret as u32 + 4, false) {
        GM8_VERTEX_FALLBACKS = GM8_VERTEX_FALLBACKS.wrapping_add(1);
        return delphi_miss(7);
    }
    let v = Gm8Vertex {
        pos: [gm8_arg_f64(esp, d.pos[0]), gm8_arg_f64(esp, d.pos[1]), gm8_arg_f64(esp, d.pos[2])],
        normal: if d.normal[0] != 0 {
            Some([gm8_arg_f64(esp, d.normal[0]), gm8_arg_f64(esp, d.normal[1]), gm8_arg_f64(esp, d.normal[2])])
        } else {
            None
        },
        uv: if d.uv[0] != 0 { Some([gm8_arg_f64(esp, d.uv[0]), gm8_arg_f64(esp, d.uv[1])]) } else { None },
        alpha: if d.alpha != 0 { Some((DELPHI_IN_EAX as u32, gm8_arg_f64(esp, d.alpha))) } else { None },
    };
    match gm8_emit(acc, &v, DELPHI_IN_EDX as u32) {
        Ok(e) => {
            GM8_VERTEX_HITS = GM8_VERTEX_HITS.wrapping_add(1);
            DELPHI_CALL_EAX = if e.skipped { DELPHI_IN_EAX } else { e.eax as i32 };
            DELPHI_CALL_ECX = DELPHI_IN_ECX;
            DELPHI_CALL_EDX = e.edx as i32;
            DELPHI_CALL_ESP = (esp + 4 + d.ret as u32) as i32;
            kind
        },
        Err(()) => {
            GM8_VERTEX_FALLBACKS = GM8_VERTEX_FALLBACKS.wrapping_add(1);
            delphi_miss(7)
        },
    }
}

static mut GM8_MODEL_RUN: bool = false;
static mut GM8_MODEL_RUN_VERTICES: u32 = 0;
#[no_mangle]
pub fn set_jit_gm8_model_run(on: u32) { unsafe { GM8_MODEL_RUN = on != 0 } }
#[no_mangle]
pub unsafe fn jit_gm8_model_run_vertices() -> u32 { GM8_MODEL_RUN_VERTICES }

const GM8_MODEL_LOOP_HEAD: u32 = 0x21;
const GM8_MODEL_LOOP: [u8; 726] = [
    0x55, 0x8b, 0xec, 0x83, 0xc4, 0xf8, 0x53, 0x56, 0x57, 0x89, 0x55, 0xf8, 0x89, 0x45, 0xfc, 0x8b, 0x45, 0xfc, 0x8b, 0x70,
    0x04, 0x4e, 0x85, 0xf6, 0x0f, 0x8c, 0x60, 0x05, 0x00, 0x00, 0x46, 0x33, 0xff, 0x6b, 0xc7, 0x0b, 0x8b, 0x55, 0xfc, 0x8b,
    0x52, 0x08, 0x8d, 0x1c, 0xc2, 0x8b, 0x03, 0x83, 0xf8, 0x0f, 0x0f, 0x87, 0x3e, 0x05, 0x00, 0x00, 0xff, 0x24, 0x85, 0x87,
    0x01, 0x58, 0x00, 0xc7, 0x01, 0x58, 0x00, 0xdc, 0x01, 0x58, 0x00, 0xe6, 0x01, 0x58, 0x00, 0x17, 0x02, 0x58, 0x00, 0x56,
    0x02, 0x58, 0x00, 0x93, 0x02, 0x58, 0x00, 0xde, 0x02, 0x58, 0x00, 0x21, 0x03, 0x58, 0x00, 0x72, 0x03, 0x58, 0x00, 0xc1,
    0x03, 0x58, 0x00, 0x1e, 0x04, 0x58, 0x00, 0x85, 0x04, 0x58, 0x00, 0x06, 0x05, 0x58, 0x00, 0x87, 0x05, 0x58, 0x00, 0xf8,
    0x05, 0x58, 0x00, 0x5c, 0x06, 0x58, 0x00, 0xdd, 0x43, 0x08, 0xe8, 0xc9, 0x32, 0xe8, 0xff, 0x8b, 0x55, 0xf8, 0xe8, 0x41,
    0xf3, 0xf1, 0xff, 0xe9, 0xe2, 0x04, 0x00, 0x00, 0xe8, 0xc7, 0xf8, 0xf1, 0xff, 0xe9, 0xd8, 0x04, 0x00, 0x00, 0xdd, 0x45,
    0x18, 0xdc, 0x43, 0x08, 0x83, 0xc4, 0xf8, 0xdd, 0x1c, 0x24, 0x9b, 0xdd, 0x45, 0x10, 0xdc, 0x43, 0x10, 0x83, 0xc4, 0xf8,
    0xdd, 0x1c, 0x24, 0x9b, 0xdd, 0x45, 0x08, 0xdc, 0x43, 0x18, 0x83, 0xc4, 0xf8, 0xdd, 0x1c, 0x24, 0x9b, 0xe8, 0x1a, 0xf3,
    0xf1, 0xff, 0xe9, 0xa7, 0x04, 0x00, 0x00, 0xdd, 0x45, 0x18, 0xdc, 0x43, 0x08, 0x83, 0xc4, 0xf8, 0xdd, 0x1c, 0x24, 0x9b,
    0xdd, 0x45, 0x10, 0xdc, 0x43, 0x10, 0x83, 0xc4, 0xf8, 0xdd, 0x1c, 0x24, 0x9b, 0xdd, 0x45, 0x08, 0xdc, 0x43, 0x18, 0x83,
    0xc4, 0xf8, 0xdd, 0x1c, 0x24, 0x9b, 0xff, 0x73, 0x2c, 0xff, 0x73, 0x28, 0xdd, 0x43, 0x20, 0xe8, 0x4c, 0x32, 0xe8, 0xff,
    0xe8, 0x73, 0xf3, 0xf1, 0xff, 0xe9, 0x68, 0x04, 0x00, 0x00, 0xdd, 0x45, 0x18, 0xdc, 0x43, 0x08, 0x83, 0xc4, 0xf8, 0xdd,
    0x1c, 0x24, 0x9b, 0xdd, 0x45, 0x10, 0xdc, 0x43, 0x10, 0x83, 0xc4, 0xf8, 0xdd, 0x1c, 0x24, 0x9b, 0xdd, 0x45, 0x08, 0xdc,
    0x43, 0x18, 0x83, 0xc4, 0xf8, 0xdd, 0x1c, 0x24, 0x9b, 0xff, 0x73, 0x24, 0xff, 0x73, 0x20, 0xff, 0x73, 0x2c, 0xff, 0x73,
    0x28, 0xe8, 0xde, 0xf3, 0xf1, 0xff, 0xe9, 0x2b, 0x04, 0x00, 0x00, 0xdd, 0x45, 0x18, 0xdc, 0x43, 0x08, 0x83, 0xc4, 0xf8,
    0xdd, 0x1c, 0x24, 0x9b, 0xdd, 0x45, 0x10, 0xdc, 0x43, 0x10, 0x83, 0xc4, 0xf8, 0xdd, 0x1c, 0x24, 0x9b, 0xdd, 0x45, 0x08,
    0xdc, 0x43, 0x18, 0x83, 0xc4, 0xf8, 0xdd, 0x1c, 0x24, 0x9b, 0xff, 0x73, 0x24, 0xff, 0x73, 0x20, 0xff, 0x73, 0x2c, 0xff,
    0x73, 0x28, 0xff, 0x73, 0x3c, 0xff, 0x73, 0x38, 0xdd, 0x43, 0x30, 0xe8, 0xc4, 0x31, 0xe8, 0xff, 0xe8, 0x33, 0xf4, 0xf1,
    0xff, 0xe9, 0xe0, 0x03, 0x00, 0x00, 0xdd, 0x45, 0x18, 0xdc, 0x43, 0x08, 0x83, 0xc4, 0xf8, 0xdd, 0x1c, 0x24, 0x9b, 0xdd,
    0x45, 0x10, 0xdc, 0x43, 0x10, 0x83, 0xc4, 0xf8, 0xdd, 0x1c, 0x24, 0x9b, 0xdd, 0x45, 0x08, 0xdc, 0x43, 0x18, 0x83, 0xc4,
    0xf8, 0xdd, 0x1c, 0x24, 0x9b, 0xff, 0x73, 0x24, 0xff, 0x73, 0x20, 0xff, 0x73, 0x2c, 0xff, 0x73, 0x28, 0xff, 0x73, 0x34,
    0xff, 0x73, 0x30, 0xe8, 0x9c, 0xf4, 0xf1, 0xff, 0xe9, 0x9d, 0x03, 0x00, 0x00, 0xdd, 0x45, 0x18, 0xdc, 0x43, 0x08, 0x83,
    0xc4, 0xf8, 0xdd, 0x1c, 0x24, 0x9b, 0xdd, 0x45, 0x10, 0xdc, 0x43, 0x10, 0x83, 0xc4, 0xf8, 0xdd, 0x1c, 0x24, 0x9b, 0xdd,
    0x45, 0x08, 0xdc, 0x43, 0x18, 0x83, 0xc4, 0xf8, 0xdd, 0x1c, 0x24, 0x9b, 0xff, 0x73, 0x24, 0xff, 0x73, 0x20, 0xff, 0x73,
    0x2c, 0xff, 0x73, 0x28, 0xff, 0x73, 0x34, 0xff, 0x73, 0x30, 0xff, 0x73, 0x44, 0xff, 0x73, 0x40, 0xdd, 0x43, 0x38, 0xe8,
    0x30, 0x31, 0xe8, 0xff, 0xe8, 0xff, 0xf4, 0xf1, 0xff, 0xe9, 0x4c, 0x03, 0x00, 0x00, 0xdd, 0x45, 0x18, 0xdc, 0x43, 0x08,
    0x83, 0xc4, 0xf8, 0xdd, 0x1c, 0x24, 0x9b, 0xdd, 0x45, 0x10, 0xdc, 0x43, 0x10, 0x83, 0xc4, 0xf8, 0xdd, 0x1c, 0x24, 0x9b,
    0xdd, 0x45, 0x08, 0xdc, 0x43, 0x18, 0x83, 0xc4, 0xf8, 0xdd, 0x1c, 0x24, 0x9b, 0xff, 0x73, 0x24, 0xff, 0x73, 0x20, 0xff,
    0x73, 0x2c, 0xff, 0x73, 0x28, 0xff, 0x73, 0x34, 0xff, 0x73, 0x30, 0xff, 0x73, 0x3c, 0xff, 0x73, 0x38, 0xff, 0x73, 0x44,
    0xff, 0x73, 0x40, 0xe8, 0x70, 0xf5, 0xf1, 0xff, 0xe9, 0xfd, 0x02, 0x00, 0x00, 0xdd, 0x45, 0x18, 0xdc, 0x43, 0x08, 0x83,
    0xc4, 0xf8, 0xdd, 0x1c, 0x24, 0x9b, 0xdd, 0x45, 0x10, 0xdc, 0x43, 0x10, 0x83, 0xc4, 0xf8, 0xdd, 0x1c, 0x24, 0x9b, 0xdd,
    0x45, 0x08, 0xdc, 0x43, 0x18, 0x83, 0xc4, 0xf8, 0xdd, 0x1c, 0x24, 0x9b, 0xff, 0x73, 0x24, 0xff, 0x73, 0x20, 0xff, 0x73,
    0x2c, 0xff, 0x73, 0x28, 0xff, 0x73, 0x34, 0xff, 0x73, 0x30, 0xff, 0x73, 0x3c, 0xff, 0x73, 0x38, 0xff, 0x73, 0x44, 0xff,
    0x73, 0x40, 0xff, 0x73, 0x54, 0xff, 0x73, 0x50, 0xdd, 0x43, 0x48, 0xe8, 0x84, 0x30, 0xe8, 0xff, 0xe8, 0xcb, 0xf5, 0xf1,
    0xff, 0xe9, 0xa0, 0x02, 0x00, 0x00,
];
const GM8_MODEL_LOOP_TAIL: [u8; 8] = [0x47, 0x4e, 0x0f, 0x85, 0xa3, 0xfa, 0xff, 0xff];

pub(crate) unsafe fn gm8_model_loop_head(phys: u32) -> bool {
    if !GM8_MODEL_RUN {
        return false;
    }
    let acc = WbufAccess { mem_size: *global_pointers::memory_size, paging: false, need_read: 0, need_write: 0 };
    let start = match phys.checked_sub(GM8_MODEL_LOOP_HEAD) {
        Some(s) => s,
        None => return false,
    };
    rtl_bytes_match(&acc, start, &GM8_MODEL_LOOP, &[])
        && rtl_bytes_match(&acc, start + 0x576, &GM8_MODEL_LOOP_TAIL, &[])
        && GM8_VERTEX_DESCS.iter().enumerate().all(|(i, d)| {
            let call = start + [0xc5u32, 0x104, 0x141, 0x18c, 0x1cf, 0x220, 0x26f, 0x2cc][i];
            rtl_bytes_match(&acc, rtl_call_target(call), d.bytes, &[])
        })
}

#[no_mangle]
pub unsafe fn jit_gm8_model_run(ebp: u32, edi: u32, esi: u32) -> i32 {
    if !GM8_MODEL_RUN || !GM8_VERTEX_HLE || (esi as i32) < 2 {
        return 0;
    }
    let acc = wbuf_access();
    if !wbuf_ok(&acc, ebp.wrapping_sub(4), 4, false) || !wbuf_ok(&acc, ebp + 8, 24, false) {
        return 0;
    }
    let model = wbuf_read_u32(ebp - 4);
    if !wbuf_ok(&acc, model + 8, 4, false) {
        return 0;
    }
    let entries = wbuf_read_u32(model + 8);
    let base = [f64::from_bits(std::ptr::read_unaligned(memory::mem8.add(ebp as usize + 0x18) as *const u64)),
        f64::from_bits(std::ptr::read_unaligned(memory::mem8.add(ebp as usize + 0x10) as *const u64)),
        f64::from_bits(std::ptr::read_unaligned(memory::mem8.add(ebp as usize + 0x8) as *const u64))];
    let mut k = 0u32;
    while k + 1 < esi {
        let e = entries.wrapping_add((edi + k).wrapping_mul(88));
        if !wbuf_ok(&acc, e, 88, false) {
            break;
        }
        let ty = wbuf_read_u32(e);
        if !(2..=9).contains(&ty) {
            break;
        }
        let f = |o: u32| f64::from_bits(std::ptr::read_unaligned(memory::mem8.add((e + o) as usize) as *const u64));
        let pos = [base[0] + f(8), base[1] + f(0x10), base[2] + f(0x18)];
        let normal = if ty >= 6 { Some([f(0x20), f(0x28), f(0x30)]) } else { None };
        let uv = match ty {
            4 | 5 => Some([f(0x20), f(0x28)]),
            8 | 9 => Some([f(0x38), f(0x40)]),
            _ => None,
        };
        let colour_at = match ty {
            3 => Some((0x20, 0x28)),
            5 => Some((0x30, 0x38)),
            7 => Some((0x38, 0x40)),
            9 => Some((0x48, 0x50)),
            _ => None,
        };
        let alpha = match colour_at {
            Some((c, a)) => {
                let cv = f(c);
                if !(cv.abs() < 9.2e18) {
                    break;
                }
                Some((cv.round_ties_even() as i64 as u32, f(a)))
            },
            None => None,
        };
        let v = Gm8Vertex { pos, normal, uv, alpha };
        if gm8_emit(&acc, &v, 0).is_err() {
            break;
        }
        k += 1;
    }
    GM8_MODEL_RUN_VERTICES = GM8_MODEL_RUN_VERTICES.wrapping_add(k);
    k as i32
}

static mut GM8_LOOKUP_LOOPS: bool = false;
static mut GM8_LOOKUP_LOOP_SKIPPED: u32 = 0;
#[no_mangle]
pub fn set_jit_gm8_lookup_loops(on: u32) { unsafe { GM8_LOOKUP_LOOPS = on != 0 } }
#[no_mangle]
pub unsafe fn jit_gm8_lookup_loop_skipped() -> u32 { GM8_LOOKUP_LOOP_SKIPPED }
#[no_mangle]
pub static mut GM8_LOOP_EBX: i32 = 0;
#[no_mangle]
pub static mut GM8_LOOP_ESI: i32 = 0;
#[no_mangle]
pub static mut GM8_LOOP_EDI: i32 = 0;
#[no_mangle]
pub static mut GM8_LOOP_EBP: i32 = 0;

const GM8_LOOP_SHORT_TABLE: [u8; 45] = [0x8d, 0x45, 0xf4, 0x8b, 0xd3, 0x03, 0xd2, 0x8d, 0x14, 0x92, 0x8b, 0x0d, 0x48, 0xf1, 0x58, 0x00, 0x8d, 0x14, 0xd1, 0xe8, 0x45, 0xc6, 0xed, 0xff, 0x8b, 0x45, 0xf4, 0x8b, 0x55, 0xfc, 0xe8, 0xe6, 0xc7, 0xed, 0xff, 0x75, 0x04, 0x89, 0x1f, 0xeb, 0x08, 0x43, 0x4e, 0x75, 0xd3];
const GM8_LOOP_SHORT_TABLE_WILD: [(usize, usize); 2] = [(20, 24), (31, 35)];
const GM8_LOOP_SHORT_STRIDE: [u8; 35] = [0x8d, 0x45, 0xf4, 0x8b, 0xd3, 0xe8, 0x59, 0xfe, 0xed, 0xff, 0x8b, 0x45, 0xf4, 0x8b, 0x55, 0xfc, 0xe8, 0xfa, 0xff, 0xed, 0xff, 0x75, 0x05, 0x89, 0x7d, 0xf8, 0xeb, 0x07, 0x47, 0x83, 0xc3, 0x50, 0x4e, 0x75, 0xdd];
const GM8_LOOP_SHORT_STRIDE_WILD: [(usize, usize); 2] = [(6, 10), (17, 21)];
const GM8_LOOP_ANSI_REVERSE: [u8; 51] = [0xa1, 0xac, 0x8d, 0x6c, 0x00, 0x8b, 0x04, 0xb0, 0x8b, 0x55, 0xfc, 0xe8, 0xc4, 0x90, 0xee, 0xff, 0x75, 0x1b, 0x8b, 0xc7, 0x8d, 0x14, 0x76, 0x8b, 0x0d, 0xb0, 0x8d, 0x6c, 0x00, 0x8d, 0x14, 0xd1, 0x8b, 0x0d, 0xf0, 0x36, 0x54, 0x00, 0xe8, 0xb1, 0x9a, 0xee, 0xff, 0xeb, 0x08, 0x4e, 0x83, 0xfe, 0xff, 0x75, 0xcd];
const GM8_LOOP_ANSI_REVERSE_WILD: [(usize, usize); 2] = [(12, 16), (38, 42)];
const GM8_LOOP_ANSI_ARRAY: [u8; 27] = [0x8b, 0x07, 0x8b, 0x04, 0x98, 0x8b, 0x55, 0xfc, 0xe8, 0x48, 0xfa, 0xed, 0xff, 0x75, 0x08, 0x81, 0xc3, 0xa0, 0x86, 0x01, 0x00, 0xeb, 0x58, 0x43, 0x4e, 0x75, 0xe5];
const GM8_LOOP_ANSI_ARRAY_WILD: [(usize, usize); 1] = [(9, 13)];
const GM8_LSTR_FROM_SHORT: [u8; 5] = [0x31, 0xc9, 0x8a, 0x0a, 0x42];

pub(crate) unsafe fn gm8_lookup_loop_kind(phys: u32) -> i32 {
    if !GM8_LOOKUP_LOOPS {
        return 0;
    }
    let acc = WbufAccess { mem_size: *global_pointers::memory_size, paging: false, need_read: 0, need_write: 0 };
    let cmp_ok = |call: u32| rtl_bytes_match(&acc, rtl_call_target(call), &GM8_LSTRCMP, &[]);
    let short_ok = |call: u32| rtl_bytes_match(&acc, rtl_call_target(call), &GM8_LSTR_FROM_SHORT, &[]);
    if rtl_bytes_match(&acc, phys, &GM8_LOOP_SHORT_TABLE, &GM8_LOOP_SHORT_TABLE_WILD) && short_ok(phys + 19) && cmp_ok(phys + 30) {
        return 1;
    }
    if rtl_bytes_match(&acc, phys, &GM8_LOOP_SHORT_STRIDE, &GM8_LOOP_SHORT_STRIDE_WILD) && short_ok(phys + 5) && cmp_ok(phys + 16) {
        return 2;
    }
    if rtl_bytes_match(&acc, phys, &GM8_LOOP_ANSI_REVERSE, &GM8_LOOP_ANSI_REVERSE_WILD) && cmp_ok(phys + 11) {
        return 3;
    }
    if rtl_bytes_match(&acc, phys, &GM8_LOOP_ANSI_ARRAY, &GM8_LOOP_ANSI_ARRAY_WILD) && cmp_ok(phys + 8) {
        return 4;
    }
    0
}

unsafe fn gm8_short_equal(acc: &WbufAccess, short: u32, s: u32) -> Option<bool> {
    if !wbuf_ok(acc, short, 1, false) {
        return None;
    }
    let n = *memory::mem8.add(short as usize) as u32;
    if n == 0 || s == 0 {
        return Some(n == 0 && s == 0);
    }
    if !wbuf_ok(acc, s - 4, 4, false) || !wbuf_ok(acc, short + 1, n, false) {
        return None;
    }
    if wbuf_read_u32(s - 4) != n {
        return Some(false);
    }
    if !wbuf_ok(acc, s, n, false) {
        return None;
    }
    let a = std::slice::from_raw_parts(memory::mem8.add(short as usize + 1), n as usize);
    let b = std::slice::from_raw_parts(memory::mem8.add(s as usize), n as usize);
    Some(a == b)
}

#[no_mangle]
pub unsafe fn jit_gm8_lookup_loop(kind: i32, head: u32) -> i32 {
    if !GM8_LOOKUP_LOOPS {
        return 0;
    }
    let acc = wbuf_access();
    let ebp = GM8_LOOP_EBP as u32;
    if !wbuf_ok(&acc, ebp.wrapping_sub(4), 4, false) || !wbuf_ok(&acc, head, 64, false) {
        return 0;
    }
    let s = wbuf_read_u32(ebp - 4);
    let ebx = GM8_LOOP_EBX as u32;
    let esi = GM8_LOOP_ESI;
    let mut k: i32 = 0;
    match kind {
        1 | 2 | 4 => {
            let base = match kind {
                1 => {
                    let at = wbuf_read_u32(head + 12);
                    if !wbuf_ok(&acc, at, 4, false) { return 0; }
                    wbuf_read_u32(at)
                },
                4 => {
                    let edi = GM8_LOOP_EDI as u32;
                    if !wbuf_ok(&acc, edi, 4, false) { return 0; }
                    wbuf_read_u32(edi)
                },
                _ => 0,
            };
            while esi - k > 1 {
                let i = ebx.wrapping_add(k as u32);
                let eq = match kind {
                    1 => gm8_short_equal(&acc, base.wrapping_add(i.wrapping_mul(80)), s),
                    2 => gm8_short_equal(&acc, ebx.wrapping_add((k as u32).wrapping_mul(0x50)), s),
                    _ => {
                        let at = base.wrapping_add(i.wrapping_mul(4));
                        if !wbuf_ok(&acc, at, 4, false) { None } else { gm8_lstr_equal(&acc, wbuf_read_u32(at), s) }
                    },
                };
                match eq {
                    Some(false) => k += 1,
                    _ => break,
                }
            }
        },
        3 => {
            let at = wbuf_read_u32(head + 1);
            if !wbuf_ok(&acc, at, 4, false) { return 0; }
            let base = wbuf_read_u32(at);
            while esi - k > 0 {
                let e = base.wrapping_add(((esi - k) as u32).wrapping_mul(4));
                if !wbuf_ok(&acc, e, 4, false) { break; }
                match gm8_lstr_equal(&acc, wbuf_read_u32(e), s) {
                    Some(false) => k += 1,
                    _ => break,
                }
            }
        },
        _ => {},
    }
    GM8_LOOKUP_LOOP_SKIPPED = GM8_LOOKUP_LOOP_SKIPPED.wrapping_add(k as u32);
    k
}

static mut GM8_NAME_LOOKUP: bool = false;
static mut GM8_NAME_LOOKUP_HITS: u32 = 0;
#[no_mangle]
pub fn set_jit_gm8_name_lookup(on: u32) { unsafe { GM8_NAME_LOOKUP = on != 0 } }
#[no_mangle]
pub unsafe fn jit_gm8_name_lookup_hits() -> u32 { GM8_NAME_LOOKUP_HITS }

const GM8_FIND_KIND: i32 = 24;
const GM8_FIND_WILD: [(usize, usize); 10] = [(14, 18), (22, 26), (37, 41), (50, 54), (61, 65), (72, 76), (95, 99), (103, 107), (109, 113), (0, 0)];
const GM8_FIND: [u8; 123] = [
    0x55, 0x8b, 0xec, 0x51, 0x53, 0x56, 0x57, 0x89, 0x45, 0xfc, 0x8b, 0x45, 0xfc, 0xe8, 0xa2, 0x60, 0xf5, 0xff, 0x33, 0xc0,
    0x55, 0x68, 0xa0, 0xfd, 0x4a, 0x00, 0x64, 0xff, 0x30, 0x64, 0x89, 0x20, 0x83, 0xcf, 0xff, 0x8b, 0x35, 0xc8, 0xd4, 0x58,
    0x00, 0x4e, 0x85, 0xf6, 0x7c, 0x28, 0x46, 0x33, 0xdb, 0xa1, 0xc0, 0xd4, 0x58, 0x00, 0x83, 0x3c, 0x98, 0x00, 0x74, 0x16,
    0xa1, 0xc4, 0xd4, 0x58, 0x00, 0x8b, 0x04, 0x98, 0x8b, 0x55, 0xfc, 0xe8, 0xc4, 0x5f, 0xf5, 0xff, 0x75, 0x04, 0x8b, 0xfb,
    0xeb, 0x04, 0x43, 0x4e, 0x75, 0xdb, 0x33, 0xc0, 0x5a, 0x59, 0x59, 0x64, 0x89, 0x10, 0x68, 0xa7, 0xfd, 0x4a, 0x00, 0x8d,
    0x45, 0xfc, 0xe8, 0x95, 0x5b, 0xf5, 0xff, 0xc3, 0xe9, 0x1f, 0x54, 0xf5, 0xff, 0xeb, 0xf0, 0x8b, 0xc7, 0x5f, 0x5e, 0x5b,
    0x59, 0x5d, 0xc3,
];
const GM8_LSTRCMP: [u8; 162] = [
    0x53, 0x56, 0x57, 0x89, 0xc6, 0x89, 0xd7, 0x39, 0xd0, 0x0f, 0x84, 0x8f, 0x00, 0x00, 0x00, 0x85, 0xf6, 0x74, 0x68, 0x85,
    0xff, 0x74, 0x6b, 0x8b, 0x46, 0xfc, 0x8b, 0x57, 0xfc, 0x29, 0xd0, 0x77, 0x02, 0x01, 0xc2, 0x52, 0xc1, 0xea, 0x02, 0x74,
    0x26, 0x8b, 0x0e, 0x8b, 0x1f, 0x39, 0xd9, 0x75, 0x58, 0x4a, 0x74, 0x15, 0x8b, 0x4e, 0x04, 0x8b, 0x5f, 0x04, 0x39, 0xd9,
    0x75, 0x4b, 0x83, 0xc6, 0x08, 0x83, 0xc7, 0x08, 0x4a, 0x75, 0xe2, 0xeb, 0x06, 0x83, 0xc6, 0x04, 0x83, 0xc7, 0x04, 0x5a,
    0x83, 0xe2, 0x03, 0x74, 0x22, 0x8b, 0x0e, 0x8b, 0x1f, 0x38, 0xd9, 0x75, 0x41, 0x4a, 0x74, 0x17, 0x38, 0xfd, 0x75, 0x3a,
    0x4a, 0x74, 0x10, 0x81, 0xe3, 0x00, 0x00, 0xff, 0x00, 0x81, 0xe1, 0x00, 0x00, 0xff, 0x00, 0x39, 0xd9, 0x75, 0x27, 0x01,
    0xc0, 0xeb, 0x23, 0x8b, 0x57, 0xfc, 0x29, 0xd0, 0xeb, 0x1c, 0x8b, 0x46, 0xfc, 0x29, 0xd0, 0xeb, 0x15, 0x5a, 0x38, 0xd9,
    0x75, 0x10, 0x38, 0xfd, 0x75, 0x0c, 0xc1, 0xe9, 0x10, 0xc1, 0xeb, 0x10, 0x38, 0xd9, 0x75, 0x02, 0x38, 0xfd, 0x5f, 0x5e,
    0x5b, 0xc3,
];
const GM8_LSTRADDREF: [u8; 15] = [
    0x85, 0xc0, 0x74, 0x0a, 0x8b, 0x50, 0xf8, 0x42, 0x7e, 0x04, 0xf0, 0xff, 0x40, 0xf8, 0xc3,
];

unsafe fn gm8_find_kind(acc: &WbufAccess, target: u32) -> i32 {
    if !GM8_NAME_LOOKUP || !rtl_bytes_match(acc, target, &GM8_FIND, &GM8_FIND_WILD) {
        return -1;
    }
    if wbuf_read_u32(target + 22) != target.wrapping_add(0x6c) || wbuf_read_u32(target + 95) != target.wrapping_add(0x73) {
        return -1;
    }
    let addref = rtl_call_target(target + 0x0d);
    let cmp = rtl_call_target(target + 0x47);
    let clr = rtl_call_target(target + 0x66);
    if rtl_bytes_match(acc, addref, &GM8_LSTRADDREF, &[]) && rtl_bytes_match(acc, cmp, &GM8_LSTRCMP, &[])
        && rtl_bytes_match(acc, clr, &RTL_LSTRCLR, &RTL_LSTRCLR_WILD)
    {
        GM8_FIND_KIND
    }
    else {
        -1
    }
}

unsafe fn gm8_lstr_equal(acc: &WbufAccess, a: u32, b: u32) -> Option<bool> {
    if a == b {
        return Some(true);
    }
    if a == 0 || b == 0 {
        return Some(false);
    }
    if !wbuf_ok(acc, a - 4, 4, false) || !wbuf_ok(acc, b - 4, 4, false) {
        return None;
    }
    let la = wbuf_read_u32(a - 4);
    let lb = wbuf_read_u32(b - 4);
    if la != lb {
        return Some(false);
    }
    if la > 1 << 20 || !wbuf_ok(acc, a, la, false) || !wbuf_ok(acc, b, la, false) {
        return None;
    }
    let sa = std::slice::from_raw_parts(memory::mem8.add(a as usize), la as usize);
    let sb = std::slice::from_raw_parts(memory::mem8.add(b as usize), la as usize);
    Some(sa == sb)
}

unsafe fn gm8_find_call(acc: &WbufAccess, esp: u32, target: u32) -> i32 {
    let s = DELPHI_IN_EAX as u32;
    if !wbuf_ok(acc, target, GM8_FIND.len() as u32, false) {
        return delphi_miss(7);
    }
    let count_at = wbuf_read_u32(target + 37);
    let flags_at = wbuf_read_u32(target + 50);
    let names_at = wbuf_read_u32(target + 61);
    if !wbuf_ok(acc, count_at, 4, false) || !wbuf_ok(acc, flags_at, 4, false) || !wbuf_ok(acc, names_at, 4, false) {
        return delphi_miss(7);
    }
    let rc = if s != 0 {
        if !wbuf_ok(acc, s - 8, 8, false) {
            return delphi_miss(7);
        }
        wbuf_read_u32(s - 8) as i32
    } else {
        0
    };
    if s != 0 && rc == 0 {
        return delphi_miss(7);
    }
    let count = wbuf_read_u32(count_at) as i32;
    let flags = wbuf_read_u32(flags_at);
    let names = wbuf_read_u32(names_at);
    let mut idx: i32 = -1;
    if count > 0 {
        let n = count as u32;
        if !wbuf_ok(acc, flags, n.wrapping_mul(4), false) || !wbuf_ok(acc, names, n.wrapping_mul(4), false) {
            return delphi_miss(7);
        }
        for i in 0..n {
            if wbuf_read_u32(flags + 4 * i) == 0 {
                continue;
            }
            match gm8_lstr_equal(acc, wbuf_read_u32(names + 4 * i), s) {
                Some(true) => {
                    idx = i as i32;
                    break;
                },
                Some(false) => {},
                None => return delphi_miss(7),
            }
        }
    }
    *global_pointers::flags &= !1;
    *global_pointers::flags_changed &= !1;
    if s == 0 {
        crate::cpu::arith::and32(0, 0);
    }
    else {
        let now = if rc >= 0 { rc + 1 } else { rc };
        crate::cpu::arith::dec32(now);
    }
    GM8_NAME_LOOKUP_HITS = GM8_NAME_LOOKUP_HITS.wrapping_add(1);
    DELPHI_CALL_EAX = idx;
    DELPHI_CALL_ECX = 0;
    DELPHI_CALL_EDX = s as i32;
    DELPHI_CALL_ESP = (esp + 4) as i32;
    GM8_FIND_KIND
}

static mut DELPHI_MOVE_FUSION: bool = false;
static mut DELPHI_MOVE_HITS: u32 = 0;
#[no_mangle]
pub fn set_jit_delphi_move_fusion(on: u32) { unsafe { DELPHI_MOVE_FUSION = on != 0 } }
#[no_mangle]
pub unsafe fn jit_delphi_move_hits() -> u32 { DELPHI_MOVE_HITS }

const DELPHI_MOVE_KIND: i32 = 26;
const DELPHI_MOVE: [u8; 253] = [
    0x39, 0xd0, 0x74, 0x31, 0x83, 0xf9, 0x20, 0x77, 0x7c, 0x83, 0xe9, 0x08, 0x7f, 0x07, 0xff, 0x24, 0x8d, 0x00, 0x31, 0x40,
    0x00, 0xdf, 0x2c, 0x01, 0xdf, 0x28, 0x83, 0xf9, 0x08, 0x7e, 0x11, 0xdf, 0x68, 0x08, 0x83, 0xf9, 0x10, 0x7e, 0x06, 0xdf,
    0x68, 0x10, 0xdf, 0x7a, 0x10, 0xdf, 0x7a, 0x08, 0xdf, 0x3a, 0xdf, 0x3c, 0x11, 0xc3, 0x90, 0x90, 0xdd, 0x30, 0x40, 0x00,
    0x5e, 0x31, 0x40, 0x00, 0x64, 0x31, 0x40, 0x00, 0x6b, 0x31, 0x40, 0x00, 0x78, 0x31, 0x40, 0x00, 0x7d, 0x31, 0x40, 0x00,
    0x88, 0x31, 0x40, 0x00, 0x95, 0x31, 0x40, 0x00, 0xa0, 0x31, 0x40, 0x00, 0x52, 0xdf, 0x28, 0x8d, 0x44, 0x01, 0xf8, 0x8d,
    0x4c, 0x0a, 0xf8, 0xdf, 0x28, 0x51, 0xf7, 0xd9, 0x83, 0xe2, 0xf8, 0x8d, 0x4c, 0x0a, 0x08, 0x5a, 0xdf, 0x2c, 0x01, 0xdf,
    0x3c, 0x11, 0x83, 0xc1, 0x08, 0x7c, 0xf5, 0xdf, 0x3a, 0x5a, 0xdf, 0x3a, 0xc3, 0x7e, 0x2e, 0x39, 0xd0, 0x77, 0xd1, 0x29,
    0xca, 0x39, 0xd0, 0x8d, 0x14, 0x11, 0x76, 0xc8, 0x83, 0xe9, 0x08, 0x51, 0xdf, 0x2c, 0x01, 0xdf, 0x28, 0x01, 0xd1, 0x83,
    0xe1, 0xf8, 0x29, 0xd1, 0xdf, 0x2c, 0x01, 0xdf, 0x3c, 0x11, 0x83, 0xe9, 0x08, 0x7f, 0xf5, 0x59, 0xdf, 0x3a, 0xdf, 0x3c,
    0x11, 0xc3, 0x0f, 0xb6, 0x08, 0x88, 0x0a, 0xc3, 0x0f, 0xb7, 0x08, 0x66, 0x89, 0x0a, 0xc3, 0x66, 0x8b, 0x08, 0x8a, 0x40,
    0x02, 0x66, 0x89, 0x0a, 0x88, 0x42, 0x02, 0xc3, 0x8b, 0x08, 0x89, 0x0a, 0xc3, 0x8b, 0x08, 0x8a, 0x40, 0x04, 0x89, 0x0a,
    0x88, 0x42, 0x04, 0xc3, 0x8b, 0x08, 0x66, 0x8b, 0x40, 0x04, 0x89, 0x0a, 0x66, 0x89, 0x42, 0x04, 0xc3, 0x8b, 0x08, 0x8b,
    0x40, 0x03, 0x89, 0x0a, 0x89, 0x42, 0x03, 0xc3, 0xdf, 0x28, 0xdf, 0x3a, 0xc3,
];

unsafe fn delphi_move_kind(acc: &WbufAccess, target: u32) -> i32 {
    if DELPHI_MOVE_FUSION && rtl_bytes_match(acc, target, &DELPHI_MOVE, &[]) { DELPHI_MOVE_KIND } else { -1 }
}

unsafe fn delphi_move_call(acc: &WbufAccess, esp: u32) -> i32 {
    let src = DELPHI_IN_EAX as u32;
    let dst = DELPHI_IN_EDX as u32;
    let n = DELPHI_IN_ECX;
    if src != dst && n > 0 {
        let n = n as u32;
        if n > 1 << 24 || !wbuf_ok(acc, src, n, false) || !wbuf_ok(acc, dst, n, true) {
            return delphi_miss(7);
        }
        std::ptr::copy(memory::mem8.add(src as usize), memory::mem8.add(dst as usize), n as usize);
    }
    DELPHI_MOVE_HITS = DELPHI_MOVE_HITS.wrapping_add(1);
    DELPHI_CALL_EAX = src as i32;
    DELPHI_CALL_ECX = n;
    DELPHI_CALL_EDX = dst as i32;
    DELPHI_CALL_ESP = (esp + 4) as i32;
    DELPHI_MOVE_KIND
}

#[derive(Clone, Copy)]
struct DelphiSiteEntry {
    ret: u32,
    target: u32,
    kind: i32,
    epoch: u32,
    misses: u16,
    skip: u16,
}

const DELPHI_SITE_SLOTS: usize = 512;
const DELPHI_SITE_MISS_STREAK: u16 = 8;
const DELPHI_SITE_SKIP_CALLS: u16 = 256;
static mut DELPHI_SITE_CACHE: [DelphiSiteEntry; DELPHI_SITE_SLOTS] =
    [DelphiSiteEntry { ret: 0, target: 0, kind: -1, epoch: 0, misses: 0, skip: 0 }; DELPHI_SITE_SLOTS];
static mut DELPHI_SITE_CACHE_ON: bool = false;
pub static mut DELPHI_CODE_EPOCH: u32 = 1;
static mut DELPHI_SITE_CACHE_HITS: u32 = 0;
static mut DELPHI_SITE_CACHE_FILLS: u32 = 0;

#[no_mangle]
pub unsafe fn set_jit_delphi_site_cache(on: u32) {
    DELPHI_SITE_CACHE_ON = on != 0;
    delphi_code_changed();
}
#[no_mangle]
pub unsafe fn get_jit_delphi_site_cache() -> u32 { DELPHI_SITE_CACHE_ON as u32 }
#[no_mangle]
pub unsafe fn jit_delphi_site_cache_hits() -> u32 { DELPHI_SITE_CACHE_HITS }
#[no_mangle]
pub unsafe fn jit_delphi_site_cache_fills() -> u32 { DELPHI_SITE_CACHE_FILLS }

#[inline(always)]
pub fn delphi_code_changed() {
    unsafe {
        DELPHI_CODE_EPOCH = DELPHI_CODE_EPOCH.wrapping_add(1);
    }
}

#[inline(always)]
unsafe fn delphi_site_slot(ret: u32) -> usize { ((ret ^ (ret >> 9)) as usize) & (DELPHI_SITE_SLOTS - 1) }

unsafe fn delphi_pages_tracked(pages: &[u32]) -> bool {
    let guard = match JIT_STATE.try_lock() {
        Ok(guard) => guard,
        Err(_) => return false,
    };
    let ctx = guard.assume_init_ref();
    pages.iter().all(|&addr| {
        let page = Page::page_of(addr);
        ctx.pages.contains_key(&page) || ctx.entry_points.contains_key(&page)
    })
}

unsafe fn delphi_site_remember(ret: u32, target: u32, kind: i32, epoch: u32) {
    let mut pages = [target, target.wrapping_add(55), target, target];
    if kind == DELPHI_MOVE_KIND {
        pages[1] = target.wrapping_add(0xfc);
    }
    else if kind == GM8_FIND_KIND {
        pages[1] = rtl_call_target(target + 0x47);
        pages[2] = rtl_call_target(target + 0x0d);
        pages[3] = rtl_call_target(target + 0x66);
    }
    else if kind >= GM8_VERTEX_KIND {
        pages[1] = target.wrapping_add(0xc4);
        pages[2] = target.wrapping_sub(0x5000);
        pages[3] = target.wrapping_sub(0x3000);
    }
    else if kind >= RTL_INIT_RECORD_KIND {
        let fin = match kind {
            RTL_FIN_RECORD_KIND => target.wrapping_add(0x4c),
            RTL_FIN_ARRAY_KIND => target,
            _ => 0,
        };
        pages[1] = if kind == RTL_DYN_SETLEN_KIND { target.wrapping_sub(RTL_DYN_SETLEN_INNER_DELTA) } else { target.wrapping_add(0x130) };
        if fin != 0 {
            pages[2] = rtl_call_target(fin + RTL_FIN_ARRAY_LSTRCLR_OFFSET - 1);
            pages[3] = rtl_call_target(fin + RTL_FIN_ARRAY_DYNCLEAR_OFFSET - 1);
        }
    }
    else if kind == DELPHI_FLOOR_KIND {
        pages[2] = target.wrapping_add(12).wrapping_add(wbuf_read_u32(target + 8));
        pages[3] = target.wrapping_add(30).wrapping_add(wbuf_read_u32(target + 26));
    }
    if epoch != DELPHI_CODE_EPOCH || !delphi_pages_tracked(&pages) {
        return;
    }
    DELPHI_SITE_CACHE[delphi_site_slot(ret)] = DelphiSiteEntry { ret, target, kind, epoch, misses: 0, skip: 0 };
    DELPHI_SITE_CACHE_FILLS = DELPHI_SITE_CACHE_FILLS.wrapping_add(1);
}

#[inline(always)]
unsafe fn delphi_miss(reason: usize) -> i32 {
    DELPHI_FALLBACK_REASONS[reason] = DELPHI_FALLBACK_REASONS[reason].wrapping_add(1);
    -1
}

struct DelphiPattern {
    words: [u64; 7],
    masks: [u64; 7],
    len: u32,
}

const fn delphi_pattern(bytes: &[u8], wild: &[(usize, usize)]) -> DelphiPattern {
    let mut words = [0u64; 7];
    let mut masks = [0u64; 7];
    let mut i = 0;
    while i < bytes.len() {
        let mut skip = false;
        let mut w = 0;
        while w < wild.len() {
            if i >= wild[w].0 && i < wild[w].1 {
                skip = true;
            }
            w += 1;
        }
        if !skip {
            words[i / 8] |= (bytes[i] as u64) << (8 * (i % 8));
            masks[i / 8] |= 0xFFu64 << (8 * (i % 8));
        }
        i += 1;
    }
    DelphiPattern { words, masks, len: bytes.len() as u32 }
}

static DELPHI_PATTERNS: [DelphiPattern; 3] = [
    delphi_pattern(&DELPHI_TRUNC, &[]),
    delphi_pattern(&DELPHI_FRAC, &[]),
    delphi_pattern(&DELPHI_FLOOR, &DELPHI_FLOOR_WILD),
];

#[inline(always)]
unsafe fn delphi_pattern_match(phys: u32, pattern: &DelphiPattern) -> bool {
    if phys & 0xFFF > 0x1000 - ((pattern.len + 7) & !7) {
        return false;
    }
    let base = memory::mem8.add(phys as usize) as *const u64;
    let mut i = 0;
    while i < 7 {
        if pattern.masks[i] != 0 && std::ptr::read_unaligned(base.add(i)) & pattern.masks[i] != pattern.words[i] {
            return false;
        }
        i += 1;
    }
    true
}

unsafe fn delphi_leaf_kind_phys(phys: u32) -> i32 {
    if memory::in_mapped_range(phys) {
        return -1;
    }
    let first = *memory::mem8.add(phys as usize);
    let kind = match first {
        0x83 => DELPHI_TRUNC_KIND,
        0x55 => match *memory::mem8.add(phys as usize + 3) {
            0xDB => DELPHI_FRAC_KIND,
            0x53 => DELPHI_FLOOR_KIND,
            _ => return -1,
        },
        _ => return -1,
    };
    if delphi_pattern_match(phys, &DELPHI_PATTERNS[kind as usize]) { kind } else { -1 }
}

pub(crate) unsafe fn delphi_call_site_candidate(call_target: i32) -> bool {
    if !DELPHI_CALL_FUSION && !GM8_COLLISION_HLE && !DELPHI_RTL_FUSION && !GM8_VERTEX_HLE && !GM8_NAME_LOOKUP && !DELPHI_MOVE_FUSION {
        return false;
    }
    let phys = match cpu::translate_address_read_no_side_effects(call_target) {
        Ok(phys) => phys,
        Err(()) => return false,
    };
    if phys.saturating_add(0x500) > *global_pointers::memory_size {
        return false;
    }
    let leaf = DELPHI_CALL_FUSION && delphi_leaf_kind_phys(phys) >= 0;
    let phys_acc = WbufAccess { mem_size: *global_pointers::memory_size, paging: false, need_read: 0, need_write: 0 };
    let rtl = DELPHI_RTL_FUSION && !leaf && delphi_rtl_kind(&phys_acc, phys) >= 0;
    let vertex = GM8_VERTEX_HLE && !leaf && !rtl && gm8_vertex_kind(&phys_acc, phys) >= 0;
    let find = GM8_NAME_LOOKUP && gm8_find_kind(&phys_acc, phys) >= 0;
    let mv = DELPHI_MOVE_FUSION && delphi_move_kind(&phys_acc, phys) >= 0;
    if !leaf && !rtl && !vertex && !find && !mv && !(GM8_COLLISION_HLE && gm8_collision_match_phys(phys)) {
        return false;
    }
    if !codegen_dry_run() {
        DELPHI_CALL_SITES_COMPILED = DELPHI_CALL_SITES_COMPILED.wrapping_add(1);
    }
    true
}

#[inline(always)]
unsafe fn delphi_write16(addr: u32, value: u16) {
    std::ptr::write_unaligned(memory::mem8.add(addr as usize) as *mut u16, value);
}

unsafe fn delphi_leaf_kind_virt(acc: &WbufAccess, target: u32) -> i32 {
    if target & 0xFFF > 0x1000 - 56 || !wbuf_ok(acc, target, 56, false) {
        return -1;
    }
    delphi_leaf_kind_phys(target)
}

unsafe fn delphi_value_safe(v: crate::softfloat::F80, register: bool) -> bool {
    if register && crate::softfloat::is_fpu_relaxed() && v.sign_exponent == crate::softfloat::RELAXED_TAG {
        let a = f64::from_bits(v.mantissa).abs();
        return a < 9223372036854775808.0 && (a == 0.0 || a >= f64::MIN_POSITIVE);
    }
    let e = v.sign_exponent & 0x7FFF;
    if e == 0 {
        return v.mantissa == 0;
    }
    e < 0x3FFF + 63 && v.mantissa >> 63 == 1
}

unsafe fn delphi_exceptions_impossible(acc: &WbufAccess, kind: i32, esp: u32) -> bool {
    let cw = *global_pointers::fpu_control_word;
    let unmasked = !cw & 0x3F;
    if *global_pointers::fpu_status_word & unmasked != 0 {
        return false;
    }
    if unmasked == 0 {
        return true;
    }
    let sp = *global_pointers::fpu_stack_ptr as u32;
    let empty = *global_pointers::fpu_stack_empty as u32;
    if kind == DELPHI_TRUNC_KIND {
        return empty >> sp & 1 == 0 && delphi_value_safe(crate::cpu::fpu::fpu_get_st0(), true);
    }
    if empty >> (sp.wrapping_sub(1) & 7) & 1 == 0 || empty >> (sp.wrapping_sub(2) & 7) & 1 == 0 {
        return false;
    }
    if !wbuf_ok(acc, esp + 4, 10, false) {
        return false;
    }
    let mantissa = std::ptr::read_unaligned(memory::mem8.add(esp as usize + 4) as *const u64);
    let sign_exponent = std::ptr::read_unaligned(memory::mem8.add(esp as usize + 12) as *const u16);
    delphi_value_safe(crate::softfloat::F80 { mantissa, sign_exponent }, false)
}

unsafe fn delphi_trunc(base: u32) -> (i32, i32, i32) {
    let cw = *global_pointers::fpu_control_word;
    delphi_write16(base, cw);
    delphi_write16(base + 2, cw);
    let chop = crate::cpu::arith::or16(cw as i32, 0x0F00) as u16;
    delphi_write16(base + 2, chop);
    crate::cpu::fpu::set_control_word(chop);
    let value = crate::cpu::fpu::fpu_convert_to_i64(crate::cpu::fpu::fpu_get_st0());
    wbuf_write_u32(base + 4, value as u32);
    wbuf_write_u32(base + 8, (value >> 32) as u32);
    crate::cpu::fpu::fpu_pop();
    crate::cpu::fpu::set_control_word(cw);
    (wbuf_read_u32(base) as i32, value as i32, (value >> 32) as i32)
}

unsafe fn delphi_frac(entry: u32, ebp: u32) {
    wbuf_write_u32(entry - 4, ebp);
    crate::cpu::fpu::fpu_fldm80_without_fault((entry + 4) as i32);
    crate::cpu::instructions::instr16_D9_0_reg(0);
    let base = crate::cpu::arith::sub32((entry - 4) as i32, 4) as u32;
    let cw = *global_pointers::fpu_control_word;
    delphi_write16(base, cw);
    delphi_write16(base + 2, cw);
    let chop = crate::cpu::arith::or16(cw as i32, 0x0F00) as u16;
    delphi_write16(base + 2, chop);
    crate::cpu::fpu::set_control_word(chop);
    crate::cpu::fpu::fpu_frndint();
    crate::cpu::fpu::set_control_word(cw);
    crate::cpu::arith::add32(base as i32, 4);
    crate::cpu::instructions::instr_DE_5_reg(1);
}

#[inline(always)]
unsafe fn delphi_lean_image(acc: &WbufAccess, addr: u32) -> Option<f64> {
    if !wbuf_ok(acc, addr, 10, false) {
        return None;
    }
    let mantissa = std::ptr::read_unaligned(memory::mem8.add(addr as usize) as *const u64);
    let se = std::ptr::read_unaligned(memory::mem8.add(addr as usize + 8) as *const u16);
    let exp = (se & 0x7FFF) as i32;
    let x = if exp == 0 && mantissa == 0 {
        if se & 0x8000 != 0 { -0.0 } else { 0.0 }
    }
    else {
        if mantissa >> 63 != 1 || mantissa & 0x7FF != 0 || exp < 16383 - 1022 || exp >= 16383 + 63 {
            return None;
        }
        let bits = ((se as u64 & 0x8000) << 48) | (((exp - 16383 + 1023) as u64) << 52) | ((mantissa << 1) >> 12);
        f64::from_bits(bits)
    };
    Some(x)
}

#[inline(always)]
unsafe fn delphi_lean_slot_free(top: u32, n: u32) -> bool {
    let empty = *global_pointers::fpu_stack_empty as u32;
    let mut i = 1;
    while i <= n {
        if empty >> (top.wrapping_sub(i) & 7) & 1 == 0 {
            return false;
        }
        i += 1;
    }
    true
}

#[inline(always)]
unsafe fn delphi_lean_set_slot(slot: u32, value: f64) {
    *global_pointers::fpu_st.add((slot & 7) as usize) =
        crate::softfloat::F80 { mantissa: value.to_bits(), sign_exponent: crate::softfloat::RELAXED_TAG };
}

#[inline(always)]
unsafe fn delphi_lean_cw_words(cw: u16) -> u32 { cw as u32 | ((cw | 0x0F00) as u32) << 16 }

unsafe fn delphi_lean(acc: &WbufAccess, kind: i32, esp: u32, ebp: u32, ebx: u32, target: u32, verified: bool) -> i32 {
    let cw = *global_pointers::fpu_control_word;
    let sw = *global_pointers::fpu_status_word;
    if sw & !cw & 0x3F != 0 || cw & 0x300 == 0 || cw & 0x20 == 0 {
        return -1;
    }
    let top = *global_pointers::fpu_stack_ptr as u32;
    match kind {
        DELPHI_TRUNC_KIND => {
            if *global_pointers::fpu_stack_empty as u32 >> top & 1 != 0 {
                return -1;
            }
            let st0 = *global_pointers::fpu_st.add(top as usize);
            if st0.sign_exponent != crate::softfloat::RELAXED_TAG {
                return -1;
            }
            let x = f64::from_bits(st0.mantissa);
            if !(x.abs() < 9223372036854775808.0) {
                return -1;
            }
            let base = match esp.checked_sub(12) {
                Some(base) => base,
                None => return -1,
            };
            if !wbuf_ok(acc, base, 12, true) {
                return -1;
            }
            let t = x.trunc() as i64;
            let words = delphi_lean_cw_words(cw);
            wbuf_write_u32(base, words);
            wbuf_write_u32(base + 4, t as u32);
            wbuf_write_u32(base + 8, (t >> 32) as u32);
            crate::cpu::arith::or16(cw as i32, 0x0F00);
            *global_pointers::fpu_stack_empty |= 1 << top;
            *global_pointers::fpu_stack_ptr = (top + 1 & 7) as u8;
            DELPHI_CALL_ECX = words as i32;
            DELPHI_CALL_EAX = t as i32;
            DELPHI_CALL_EDX = (t >> 32) as i32;
            DELPHI_CALL_ESP = (esp + 4) as i32;
        },
        DELPHI_FRAC_KIND => {
            if !delphi_lean_slot_free(top, 2) {
                return -1;
            }
            let low = match esp.checked_sub(8) {
                Some(low) => low,
                None => return -1,
            };
            if !wbuf_ok(acc, low, 8, true) {
                return -1;
            }
            let x = match delphi_lean_image(acc, esp + 4) {
                Some(x) => x,
                None => return -1,
            };
            let t = x.trunc();
            wbuf_write_u32(esp - 4, ebp);
            wbuf_write_u32(esp - 8, delphi_lean_cw_words(cw));
            crate::cpu::arith::add32((esp - 8) as i32, 4);
            delphi_lean_set_slot(top.wrapping_sub(2), t);
            delphi_lean_set_slot(top.wrapping_sub(1), x - t);
            *global_pointers::fpu_stack_empty &= !(1u8 << (top.wrapping_sub(1) & 7));
            *global_pointers::fpu_stack_ptr = (top.wrapping_sub(1) & 7) as u8;
            DELPHI_CALL_ESP = (esp + 16) as i32;
        },
        _ => {
            if !delphi_lean_slot_free(top, 2) {
                return -1;
            }
            let low = match esp.checked_sub(32) {
                Some(low) => low,
                None => return -1,
            };
            if !wbuf_ok(acc, low, 32, true) {
                return -1;
            }
            let zero_addr = wbuf_read_u32(target + 32);
            if !wbuf_ok(acc, zero_addr, 4, false) || wbuf_read_u32(zero_addr) != 0 {
                return -1;
            }
            let trunc_target = target.wrapping_add(12).wrapping_add(wbuf_read_u32(target + 8));
            let frac_target = target.wrapping_add(30).wrapping_add(wbuf_read_u32(target + 26));
            if !verified && (delphi_leaf_kind_virt(acc, trunc_target) != DELPHI_TRUNC_KIND
                || delphi_leaf_kind_virt(acc, frac_target) != DELPHI_FRAC_KIND)
            {
                return -1;
            }
            let x = match delphi_lean_image(acc, esp + 4) {
                Some(x) if x.abs() < 9223372036854775808.0 => x,
                _ => return -1,
            };
            let t = x.trunc();
            let ti = t as i64;
            let frac = x - t;
            let words = delphi_lean_cw_words(cw);
            wbuf_write_u32(esp - 4, ebp);
            wbuf_write_u32(esp - 8, ebx);
            wbuf_write_u32(esp - 12, wbuf_read_u32(esp + 12) & 0xFFFF);
            wbuf_write_u32(esp - 16, wbuf_read_u32(esp + 8));
            wbuf_write_u32(esp - 20, wbuf_read_u32(esp + 4));
            wbuf_write_u32(esp - 24, target + 30);
            wbuf_write_u32(esp - 28, esp - 4);
            wbuf_write_u32(esp - 32, words);
            delphi_lean_set_slot(top.wrapping_sub(2), t);
            delphi_lean_set_slot(top.wrapping_sub(1), frac);
            let cc: u16 = if frac < 0.0 { 0x0100 } else if frac == 0.0 { 0x4000 } else { 0 };
            let sw = sw & !0x4700 | cc;
            *global_pointers::fpu_status_word = sw;
            crate::cpu::arith::add32((esp - 32) as i32, 4);
            let ah = (crate::cpu::fpu::fpu_load_status_word() >> 8) as i32;
            *global_pointers::flags = *global_pointers::flags & !255 | ah;
            *global_pointers::flags = *global_pointers::flags & crate::cpu::cpu::FLAGS_MASK | crate::cpu::cpu::FLAGS_DEFAULT;
            *global_pointers::flags_changed &= !255;
            let mut floor = ti as i32;
            if ah & 1 != 0 {
                floor = crate::cpu::arith::dec32(floor);
            }
            DELPHI_CALL_ECX = words as i32;
            DELPHI_CALL_EAX = floor;
            DELPHI_CALL_EDX = (ti >> 32) as i32;
            DELPHI_CALL_ESP = (esp + 16) as i32;
        },
    }
    cpu::mark_fpu_simd_dirty();
    DELPHI_LEAN_HITS = DELPHI_LEAN_HITS.wrapping_add(1);
    kind
}

const GM8_COLLISION_LEN: u32 = 1260;
static GM8_COLLISION_WORDS: [u64; 158] = [
    0x565388C483EC8B55,
    0xA5907D8D30758B57,
    0xA07D8DF28BA5A5A5,
    0x8BFC4D89A5A5A5A5,
    0x347D8300FB45C6F8,
    0x8B000004B0840F00,
    0x8B087DA0453B9045,
    0x8B06EBBC4589A045,
    0xBC5D8BBC45899045,
    0x087EA8453B98458B,
    0x06EBB84589A8458B,
    0x758BB8458998458B,
    0x7DA4453B94458BB8,
    0xEBB44589A4458B08,
    0x8BB4458994458B06,
    0x9C458BF04589B445,
    0xAC458B087EAC453B,
    0x9C458B06EBB04589,
    0x4589B0458BB04589,
    0x00001DD84845DDEC,
    0x850F9EE0DF9B0000,
    0xD81845DD00000103,
    0xE0DF9B000000001D,
    0xDD000000F0850F9E,
    0x000000001DD84045,
    0x00DD850F9EE0DF9B,
    0x001DD81045DD0000,
    0x0F9EE0DF9B000000,
    0x3845DD000000CA85,
    0xDF9B000000001DD8,
    0x000000B7850F9EE0,
    0x0000001DD80845DD,
    0xA4850F9EE0DF9B00,
    0xCC8C0FF32B000000,
    0x89C4758946000003,
    0xEC458BF0758BF45D,
    0xC04589407A7CC62B,
    0x5D03FC5D2BF45D8B,
    0x450358452BC68B54,
    0x045F3B5B7CDB8550,
    0x473B527CC085567D,
    0x148B0C578B4D7D08,
    0x8B417400023C809A,
    0x245D032C5D2BF45D,
    0x20450328452BC68B,
    0x3B34558B2C7CDB85,
    0x207CC085247D045A,
    0x187D08423B34558B,
    0x148B0C528B34558B,
    0xC6097400023C809A,
    0x00000347E901FB45,
    0x45FF8A75C04DFF46,
    0xFF70850FC44DFFF4,
    0xDD00000330E9FFFF,
    0x000000001DD83845,
    0x012B850F9EE0DF9B,
    0x001DD80845DD0000,
    0x0F9EE0DF9B000000,
    0x0FF32B0000011885,
    0x758946000003028C,
    0x8BF0758BF45D89C4,
    0x00EA8C0FC62BEC45,
    0x458BC04589400000,
    0xDB8C4589FC452BF4,
    0x5445DB4875DC8C45,
    0x243CDBF4C483C1DE,
    0xD88B00000000E89B,
    0x8C458958452BC68B,
    0x45DB4075DC8C45DB,
    0x3CDBF4C483C1DE50,
    0x8500000000E89B24,
    0x3B000000938C0FDB,
    0x0000008A8D0F045F,
    0x000000828C0FC085,
    0x0C578B7D7D08473B,
    0x7400023C809A148B,
    0x892C452BF4458B71,
    0x1875DC8C45DB8C45,
    0xF4C483C1DE2445DB,
    0x000000E89B243CDB,
    0x28452BC68BD88B00,
    0x75DC8C45DB8C4589,
    0xC483C1DE2045DB10,
    0x0000E89B243CDBF4,
    0x558B2C7CDB850000,
    0xC085247D045A3B34,
    0x08423B34558B207C,
    0x0C528B34558B187D,
    0x7400023C809A148B,
    0x020DE901FB45C609,
    0x850FC04DFF460000,
    0xFFF445FFFFFFFF1A,
    0xFFFFFEFC850FC44D,
    0x3845DD000001F2E9,
    0x000000002DDBE0D9,
    0x0000000035D8C9DE,
    0xE89B243CDBF4C483,
    0x9BE05DDD00000000,
    0x002DDBE0D93845DD,
    0x0035D8C9DE000000,
    0x3CDBF4C483000000,
    0xDD00000000E89B24,
    0xE0D90845DD9BD85D,
    0xC9DE000000002DDB,
    0xC4830000000035D8,
    0x0000E89B243CDBF4,
    0x45DD9BD05DDD0000,
    0x0000002DDBE0D908,
    0x00000035D8C9DE00,
    0x9B243CDBF4C48300,
    0xC85DDD00000000E8,
    0x00015E8C0FF32B9B,
    0xF45D89C475894600,
    0xC62BEC458BF0758B,
    0x89400000013D8C0F,
    0xFC452BF4458BC045,
    0x4DDC8C45DB8C4589,
    0x458958452BC68BD8,
    0xDEE04DDC8845DB88,
    0xDE5445DB4875DCC1,
    0x9B243CDBF4C483C1,
    0x8BD88B00000000E8,
    0xDB8C458958452BC6,
    0xF4458BD84DDC8C45,
    0x45DB884589FC452B,
    0x75DCE9DEE04DDC88,
    0xC483C1DE5045DB40,
    0x0000E89B243CDBF4,
    0x00BF8C0FDB850000,
    0xB68D0F045F3B0000,
    0xAE8C0FC085000000,
    0x8D0F08473B000000,
    0x8B0C578B000000A5,
    0x840F00023C809A14,
    0x2BF4458B00000095,
    0x8C45DB8C45892C45,
    0x28452BC68BC84DDC,
    0x4DDC8845DB884589,
    0x45DB1875DCC1DED0,
    0x3CDBF4C483C1DE24,
    0x8B00000000E89B24,
    0x458928452BC68BD8,
    0x8BC84DDC8C45DB8C,
    0x8845892C452BF445,
    0xE9DED04DDC8845DB,
    0xC1DE2045DB1075DC,
    0xE89B243CDBF4C483,
    0x297CDB8500000000,
    0x217D045A3B34558B,
    0x3B34558B1D7CC085,
    0x8B34558B157D0842,
    0x023C809A148B0C52,
    0xEB01FB45C6067400,
    0xC7850FC04DFF4616,
    0x4DFFF445FFFFFFFE,
    0x0FFFFFFEA9850FC4,
    0xE58B5B5E5FFB45B6,
    0x000000000054C25D,
];
static GM8_COLLISION_MASKS: [u64; 158] = [
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0x0000FFFFFFFFFFFF,
    0xFFFFFFFFFFFF0000,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFF00000000FF,
    0xFFFFFFFFFFFFFFFF,
    0x00000000FFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0x00FFFFFFFFFFFFFF,
    0xFFFFFFFFFF000000,
    0xFFFFFFFFFFFFFFFF,
    0xFFFF00000000FFFF,
    0xFFFFFFFFFFFFFFFF,
    0x000000FFFFFFFFFF,
    0xFFFFFFFFFFFFFF00,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0x00000000FFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0x00FFFFFFFFFFFFFF,
    0xFFFFFFFFFF000000,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFF00000000FFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFF00000000FFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0x000000FFFFFFFFFF,
    0xFFFFFFFFFFFFFF00,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0x0000FFFFFFFFFFFF,
    0xFFFFFFFFFFFF0000,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0x00000000FFFFFFFF,
    0x00000000FFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFF00000000,
    0x00FFFFFFFFFFFFFF,
    0x00FFFFFFFF000000,
    0xFFFFFFFFFF000000,
    0xFF00000000FFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFF00000000FFFF,
    0xFFFF00000000FFFF,
    0x0000FFFFFFFFFFFF,
    0xFFFFFFFFFFFF0000,
    0x000000FFFFFFFFFF,
    0x000000FFFFFFFF00,
    0xFFFFFFFFFFFFFF00,
    0xFFFFFF00000000FF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFF00000000FF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0x0000FFFFFFFFFFFF,
    0xFFFFFFFFFFFF0000,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFF00000000FFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFF00000000,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0x00000000FFFFFFFF,
];

const GM8_COLLISION_KIND: i32 = 3;
static mut GM8_COLLISION_HLE: bool = false;
static mut GM8_COLLISION_HITS: u32 = 0;
static mut GM8_COLLISION_FALLBACKS: [u32; 8] = [0; 8];
pub static mut DELPHI_IN_EAX: i32 = 0;
pub static mut DELPHI_IN_ECX: i32 = 0;
pub static mut DELPHI_IN_EDX: i32 = 0;

#[no_mangle]
pub fn set_jit_gm8_collision_hle(on: u32) { unsafe { GM8_COLLISION_HLE = on != 0 } }
#[no_mangle]
pub fn get_jit_gm8_collision_hle() -> u32 { unsafe { GM8_COLLISION_HLE as u32 } }
#[no_mangle]
pub unsafe fn jit_gm8_collision_hits() -> u32 { GM8_COLLISION_HITS }
#[no_mangle]
pub unsafe fn jit_gm8_collision_fallback_reason(i: u32) -> u32 { GM8_COLLISION_FALLBACKS[(i & 7) as usize] }

#[inline(always)]
unsafe fn gm8_miss(reason: usize) -> i32 {
    GM8_COLLISION_FALLBACKS[reason] = GM8_COLLISION_FALLBACKS[reason].wrapping_add(1);
    -1
}

unsafe fn gm8_collision_match_phys(phys: u32) -> bool {
    if phys & 0xFFF > 0x1000 - 8 * GM8_COLLISION_WORDS.len() as u32 || memory::in_mapped_range(phys) {
        return false;
    }
    let base = memory::mem8.add(phys as usize) as *const u64;
    let mut i = 0;
    while i < GM8_COLLISION_WORDS.len() {
        if std::ptr::read_unaligned(base.add(i)) & GM8_COLLISION_MASKS[i] != GM8_COLLISION_WORDS[i] {
            return false;
        }
        i += 1;
    }
    true
}

#[inline(always)]
unsafe fn gm8_read32(acc: &WbufAccess, addr: u32) -> Option<u32> {
    if wbuf_ok(acc, addr, 4, false) { Some(wbuf_read_u32(addr)) } else { None }
}

#[inline(always)]
unsafe fn gm8_f64(addr: u32) -> f64 {
    f64::from_bits(std::ptr::read_unaligned(memory::mem8.add(addr as usize) as *const u64))
}

#[inline(always)]
fn gm8_floor(v: f64) -> Option<i32> {
    if !(v.abs() < 9223372036854775808.0) {
        return None;
    }
    let t = v.trunc();
    let low = t as i64 as i32;
    Some(if v - t < 0.0 { low.wrapping_sub(1) } else { low })
}

struct Gm8Mask {
    width: i32,
    height: i32,
    data: u32,
}

#[inline(always)]
unsafe fn gm8_mask(acc: &WbufAccess, mask: u32) -> Option<Gm8Mask> {
    if !wbuf_ok(acc, mask, 16, false) {
        return None;
    }
    Some(Gm8Mask { width: wbuf_read_u32(mask + 4) as i32, height: wbuf_read_u32(mask + 8) as i32, data: wbuf_read_u32(mask + 12) })
}

#[inline(always)]
unsafe fn gm8_pixel(acc: &WbufAccess, m: &Gm8Mask, x: i32, y: i32) -> Option<bool> {
    if x < 0 || x >= m.width || y < 0 || y >= m.height {
        return Some(false);
    }
    let column = gm8_read32(acc, m.data.wrapping_add((x as u32).wrapping_mul(4)))?;
    let at = column.wrapping_add(y as u32);
    if !wbuf_ok(acc, at, 1, false) {
        return None;
    }
    Some(*memory::mem8.add(at as usize) != 0)
}

#[inline(always)]
unsafe fn gm8_readable_ram(acc: &WbufAccess, addr: u32, size: u32) -> bool {
    wbuf_ok(acc, addr, size, false)
        && !memory::in_mapped_range(addr)
        && !memory::in_mapped_range(addr + size - 1)
}

// Absolute operands and rel32 displacements are wildcards in the runner signature.
// Validate the rotation's dependencies at runtime, including relocated runners.
unsafe fn gm8_rotation_matches(acc: &WbufAccess, target: u32, floor: u32, one: u32, zero: u32) -> bool {
    let operand = |offset| wbuf_read_u32(target + offset);
    let call = |offset: u32| (target + offset + 4).wrapping_add(operand(offset));
    for offset in [0xB1, 0xC4, 0xD7] {
        if operand(offset) != one {
            return false;
        }
    }
    for offset in [0xFD, 0x1B4, 0x1C7] {
        if operand(offset) != zero {
            return false;
        }
    }
    for offset in [0x3C9, 0x3FE, 0x463, 0x498] {
        if call(offset) != floor {
            return false;
        }
    }
    let floor_zero = wbuf_read_u32(floor + 32);
    let trunc = floor.wrapping_add(12).wrapping_add(wbuf_read_u32(floor + 8));
    let frac = floor.wrapping_add(30).wrapping_add(wbuf_read_u32(floor + 26));
    if delphi_leaf_kind_virt(acc, trunc) != DELPHI_TRUNC_KIND
        || delphi_leaf_kind_virt(acc, frac) != DELPHI_FRAC_KIND
        || !gm8_readable_ram(acc, floor_zero, 4)
        || wbuf_read_u32(floor_zero) != 0
        || !gm8_readable_ram(acc, one, 4)
        || !gm8_readable_ram(acc, zero, 4)
    {
        return false;
    }
    let pi = operand(0x2F4);
    let divisor = operand(0x2FC);
    if [0x317, 0x33A, 0x35D].iter().any(|&o| operand(o) != pi)
        || [0x31F, 0x342, 0x365].iter().any(|&o| operand(o) != divisor)
        || !gm8_readable_ram(acc, pi, 10)
        || std::slice::from_raw_parts(memory::mem8.add(pi as usize), 10)
            != [0x35, 0xC2, 0x68, 0x21, 0xA2, 0xDA, 0x0F, 0xC9, 0x00, 0x40]
        || !gm8_readable_ram(acc, divisor, 4)
        || wbuf_read_u32(divisor) != 180.0f32.to_bits()
    {
        return false;
    }
    for (first, second, opcode) in [(0x308, 0x34E, 0xFE), (0x32B, 0x371, 0xFF)] {
        let leaf = call(first);
        let bytes = [0x55, 0x8B, 0xEC, 0xDB, 0x6D, 0x08, 0xD9, opcode, 0x9B, 0x5D, 0xC2, 0x0C, 0x00];
        if call(second) != leaf
            || !gm8_readable_ram(acc, leaf, bytes.len() as u32)
            || std::slice::from_raw_parts(memory::mem8.add(leaf as usize), bytes.len()) != bytes
        {
            return false;
        }
    }
    true
}

fn gm8_rotation(angle: f64) -> Option<(f64, f64)> {
    // The guest loads the m80 π above as this f64, multiplies, then divides by 180.
    // Keep the same rounding points and use the same Wasm libm as FSIN/FCOS.
    let radians = (-angle * std::f64::consts::PI) / 180.0;
    if angle != 0.0 && !radians.is_normal() {
        return None;
    }
    Some((radians.sin(), radians.cos()))
}

#[inline(always)]
fn gm8_mask_coords(
    (dx, dy): (i32, i32), (ox, oy): (i32, i32), (xs, ys): (f64, f64),
    unscaled: bool, rotation: Option<(f64, f64)>,
) -> Option<(i32, i32)> {
    if unscaled {
        return Some((dx.wrapping_add(ox), dy.wrapping_add(oy)));
    }
    let (mut x, mut y) = (dx as f64, dy as f64);
    if let Some((sin, cos)) = rotation {
        (x, y) = (x * cos + y * sin, y * cos - x * sin);
    }
    x = x / xs + ox as f64;
    y = y / ys + oy as f64;
    // A subnormal can take a different m80 conversion path in the JIT.
    if rotation.is_some() && (x.is_subnormal() || y.is_subnormal()) {
        return None;
    }
    Some((gm8_floor(x)?, gm8_floor(y)?))
}

unsafe fn gm8_collision(acc: &WbufAccess, esp: u32, target: u32) -> i32 {
    if !GM8_COLLISION_HLE {
        return gm8_miss(0);
    }
    if !crate::softfloat::is_fpu_relaxed() {
        return gm8_miss(1);
    }
    let cw = *global_pointers::fpu_control_word;
    let sw = *global_pointers::fpu_status_word;
    if sw & !cw & 0x3F != 0 || cw & 0x300 == 0 || cw & 0xC00 != 0 || cw & 0x32 != 0x32 {
        return gm8_miss(2);
    }
    let top = *global_pointers::fpu_stack_ptr as u32;
    if !delphi_lean_slot_free(top, 4) {
        return gm8_miss(2);
    }
    let floor_target = target.wrapping_add(0x216).wrapping_add(wbuf_read_u32(target + 0x212));
    let one_addr = wbuf_read_u32(target + 0x9E);
    let zero_addr = wbuf_read_u32(target + 0xEA);
    if delphi_leaf_kind_virt(acc, floor_target) != DELPHI_FLOOR_KIND
        || gm8_read32(acc, one_addr) != Some(0x3F80_0000)
        || gm8_read32(acc, zero_addr) != Some(0)
    {
        return gm8_miss(3);
    }
    if esp < 0xC0 || !wbuf_ok(acc, esp - 0xC0, 0xC0, true) || !wbuf_ok(acc, esp, 0x58, false) {
        return gm8_miss(4);
    }
    let arg = |o: u32| esp + o - 4;
    let mask1 = DELPHI_IN_EAX as u32;
    let rect1 = DELPHI_IN_EDX as u32;
    let x1 = DELPHI_IN_ECX;
    let mask2 = wbuf_read_u32(arg(0x34));
    let result = if mask2 == 0 {
        0
    }
    else {
        let rect2 = wbuf_read_u32(arg(0x30));
        if !wbuf_ok(acc, rect1, 16, false) || !wbuf_ok(acc, rect2, 16, false) {
            return gm8_miss(4);
        }
        let r = |p: u32, i: u32| wbuf_read_u32(p + i * 4) as i32;
        let left = r(rect2, 0).max(r(rect1, 0));
        let top_y = r(rect2, 1).max(r(rect1, 1));
        let right = r(rect2, 2).min(r(rect1, 2));
        let bottom = r(rect2, 3).min(r(rect1, 3));
        let d = |o: u32| gm8_f64(arg(o));
        let (xs1, ys1, a1, xs2, ys2, a2) = (d(0x48), d(0x40), d(0x38), d(0x18), d(0x10), d(0x08));
        if [xs1, ys1, a1, xs2, ys2, a2].iter().any(|v| v.is_nan()) {
            return gm8_miss(5);
        }
        let rotated = a1 != 0.0 || a2 != 0.0;
        let unscaled = !rotated && xs1 == 1.0 && xs2 == 1.0 && ys1 == 1.0 && ys2 == 1.0;
        if !unscaled && (xs1 == 0.0 || ys1 == 0.0 || xs2 == 0.0 || ys2 == 0.0) {
            return gm8_miss(5);
        }
        let (rotation1, rotation2) = if rotated {
            if !gm8_rotation_matches(acc, target, floor_target, one_addr, zero_addr) {
                return gm8_miss(6);
            }
            if ![xs1, ys1, xs2, ys2].iter().all(|v| v.is_normal()) {
                return gm8_miss(5);
            }
            match (gm8_rotation(a1), gm8_rotation(a2)) {
                (Some(r1), Some(r2)) => (Some(r1), Some(r2)),
                _ => return gm8_miss(5),
            }
        }
        else {
            (None, None)
        };
        let i = |o: u32| wbuf_read_u32(arg(o)) as i32;
        let (y1, ox1, oy1, x2, y2, ox2, oy2) = (i(0x58), i(0x54), i(0x50), i(0x2C), i(0x28), i(0x24), i(0x20));
        let m1 = match gm8_mask(acc, mask1) {
            Some(m) => m,
            None => return gm8_miss(4),
        };
        let m2 = match gm8_mask(acc, mask2) {
            Some(m) => m,
            None => return gm8_miss(4),
        };
        let mut hit = 0;
        if top_y <= bottom {
            'outer: for x in left..=right {
                for y in top_y..=bottom {
                    let Some((p1x, p1y)) = gm8_mask_coords(
                        (x.wrapping_sub(x1), y.wrapping_sub(y1)), (ox1, oy1), (xs1, ys1), unscaled, rotation1,
                    ) else {
                        return gm8_miss(5);
                    };
                    match gm8_pixel(acc, &m1, p1x, p1y) {
                        Some(true) => {},
                        Some(false) => continue,
                        None => return gm8_miss(4),
                    }
                    let Some((p2x, p2y)) = gm8_mask_coords(
                        (x.wrapping_sub(x2), y.wrapping_sub(y2)), (ox2, oy2), (xs2, ys2), unscaled, rotation2,
                    ) else {
                        return gm8_miss(5);
                    };
                    match gm8_pixel(acc, &m2, p2x, p2y) {
                        Some(true) => {
                            hit = 1;
                            break 'outer;
                        },
                        Some(false) => {},
                        None => return gm8_miss(4),
                    }
                }
            }
        }
        hit
    };
    DELPHI_CALL_EAX = result;
    DELPHI_CALL_ECX = DELPHI_IN_ECX;
    DELPHI_CALL_EDX = DELPHI_IN_EDX;
    DELPHI_CALL_ESP = (esp + 4 + 0x54) as i32;
    GM8_COLLISION_HITS = GM8_COLLISION_HITS.wrapping_add(1);
    GM8_COLLISION_KIND
}

unsafe fn delphi_call_site_inner(acc: &WbufAccess, esp: u32, ebp: u32, ebx: u32, target: u32, known: i32) -> i32 {
    let verified = known >= 0;
    if known == DELPHI_MOVE_KIND {
        return delphi_move_call(acc, esp);
    }
    if known == GM8_FIND_KIND {
        return gm8_find_call(acc, esp, target);
    }
    if !verified && DELPHI_MOVE_FUSION && delphi_move_kind(acc, target) == DELPHI_MOVE_KIND {
        return delphi_move_call(acc, esp);
    }
    if known >= GM8_VERTEX_KIND {
        return gm8_vertex_call(acc, esp, known);
    }
    if !verified && GM8_NAME_LOOKUP && gm8_find_kind(acc, target) == GM8_FIND_KIND {
        return gm8_find_call(acc, esp, target);
    }
    if known >= RTL_INIT_RECORD_KIND {
        return delphi_rtl_call(acc, esp, known);
    }
    if !verified && GM8_VERTEX_HLE {
        let vk = gm8_vertex_kind(acc, target);
        if vk >= 0 {
            return gm8_vertex_call(acc, esp, vk);
        }
    }
    if !verified && DELPHI_RTL_FUSION {
        let rk = delphi_rtl_kind(acc, target);
        if rk >= 0 {
            return delphi_rtl_call(acc, esp, rk);
        }
    }
    if !verified && target & 0xFFF <= 0x1000 - 8 * GM8_COLLISION_WORDS.len() as u32
        && *memory::mem8.add(target as usize + 3) == 0x83
        && wbuf_ok(acc, target, 8 * GM8_COLLISION_WORDS.len() as u32, false)
        && gm8_collision_match_phys(target)
    {
        return gm8_collision(acc, esp, target);
    }
    if !DELPHI_CALL_FUSION {
        return delphi_miss(2);
    }
    let kind = if verified { known } else { delphi_leaf_kind_virt(acc, target) };
    if kind < 0 {
        DELPHI_LAST_MISS_TARGET = target;
        return delphi_miss(2);
    }
    if crate::softfloat::is_fpu_relaxed() {
        let r = delphi_lean(acc, kind, esp, ebp, ebx, target, verified);
        if r >= 0 {
            return r;
        }
    }
    if !delphi_exceptions_impossible(acc, kind, esp) {
        return delphi_miss(3);
    }
    match kind {
        DELPHI_TRUNC_KIND => {
            let base = match esp.checked_sub(12) {
                Some(base) => base,
                None => return delphi_miss(4),
            };
            if !wbuf_ok(acc, base, 12, true) {
                return delphi_miss(4);
            }
            let (ecx, eax, edx) = delphi_trunc(base);
            DELPHI_CALL_ECX = ecx;
            DELPHI_CALL_EAX = eax;
            DELPHI_CALL_EDX = edx;
            DELPHI_CALL_ESP = (esp + 4) as i32;
        },
        DELPHI_FRAC_KIND => {
            let low = match esp.checked_sub(8) {
                Some(low) => low,
                None => return delphi_miss(4),
            };
            if !wbuf_ok(acc, low, 8, true) || !wbuf_ok(acc, esp + 4, 12, false) {
                return delphi_miss(4);
            }
            delphi_frac(esp, ebp);
            DELPHI_CALL_ESP = (esp + 16) as i32;
        },
        _ => {
            let low = match esp.checked_sub(32) {
                Some(low) => low,
                None => return delphi_miss(4),
            };
            if !wbuf_ok(acc, low, 32, true) || !wbuf_ok(acc, esp + 4, 12, false) {
                return delphi_miss(4);
            }
            let trunc_target = target.wrapping_add(12).wrapping_add(wbuf_read_u32(target + 8));
            let frac_target = target.wrapping_add(30).wrapping_add(wbuf_read_u32(target + 26));
            let zero_addr = wbuf_read_u32(target + 32);
            if !verified && (delphi_leaf_kind_virt(acc, trunc_target) != DELPHI_TRUNC_KIND
                || delphi_leaf_kind_virt(acc, frac_target) != DELPHI_FRAC_KIND)
                || !wbuf_ok(acc, zero_addr, 4, false)
            {
                return delphi_miss(5);
            }
            let frame = esp - 4;
            wbuf_write_u32(frame, ebp);
            wbuf_write_u32(esp - 8, ebx);
            crate::cpu::fpu::fpu_fldm80_without_fault((esp + 4) as i32);
            wbuf_write_u32(esp - 12, target + 12);
            let (ecx, eax, edx) = delphi_trunc(esp - 24);
            let mut floor = eax;
            wbuf_write_u32(esp - 12, (wbuf_read_u32(esp + 12) & 0xFFFF) as u32);
            wbuf_write_u32(esp - 16, wbuf_read_u32(esp + 8));
            wbuf_write_u32(esp - 20, wbuf_read_u32(esp + 4));
            wbuf_write_u32(esp - 24, target + 30);
            delphi_frac(esp - 24, frame);
            crate::cpu::instructions::instr_D8_3_mem(zero_addr as i32);
            let ah = (crate::cpu::fpu::fpu_load_status_word() >> 8) as i32;
            *global_pointers::flags = *global_pointers::flags & !255 | ah;
            *global_pointers::flags = *global_pointers::flags & crate::cpu::cpu::FLAGS_MASK | crate::cpu::cpu::FLAGS_DEFAULT;
            *global_pointers::flags_changed &= !255;
            if ah & 1 != 0 {
                floor = crate::cpu::arith::dec32(floor);
            }
            DELPHI_CALL_ECX = ecx;
            DELPHI_CALL_EAX = floor;
            DELPHI_CALL_EDX = edx;
            DELPHI_CALL_ESP = (esp + 16) as i32;
        },
    }
    cpu::mark_fpu_simd_dirty();
    kind
}

#[no_mangle]
pub unsafe fn jit_delphi_call_site(esp: u32, ebp: u32, ebx: u32) -> i32 {
    if !DELPHI_CALL_FUSION && !GM8_COLLISION_HLE && !DELPHI_RTL_FUSION && !GM8_VERTEX_HLE && !GM8_NAME_LOOKUP && !DELPHI_MOVE_FUSION {
        return -1;
    }
    let r = delphi_call_site_entry(esp, ebp, ebx);
    if r < 0 {
        DELPHI_CALL_SITE_FALLBACKS = DELPHI_CALL_SITE_FALLBACKS.wrapping_add(1);
    }
    else {
        DELPHI_CALL_SITE_HITS = DELPHI_CALL_SITE_HITS.wrapping_add(1);
    }
    r
}

unsafe fn delphi_call_site_entry(esp: u32, ebp: u32, ebx: u32) -> i32 {
    if *global_pointers::cr & (cpu::CR0_EM | cpu::CR0_TS) != 0 {
        return delphi_miss(0);
    }
    let acc = wbuf_access();
    if !wbuf_ok(&acc, esp, 4, false) {
        return delphi_miss(1);
    }
    let ret = wbuf_read_u32(esp);
    if DELPHI_SITE_CACHE_ON {
        let slot = delphi_site_slot(ret);
        let entry = DELPHI_SITE_CACHE[slot];
        if entry.ret == ret && entry.epoch == DELPHI_CODE_EPOCH {
            DELPHI_SITE_CACHE_HITS = DELPHI_SITE_CACHE_HITS.wrapping_add(1);
            if entry.skip > 0 {
                DELPHI_SITE_CACHE[slot].skip -= 1;
                DELPHI_RTL_SKIPPED = DELPHI_RTL_SKIPPED.wrapping_add(1);
                return -1;
            }
            let r = delphi_call_site_inner(&acc, esp, ebp, ebx, entry.target, entry.kind);
            if entry.kind >= RTL_INIT_RECORD_KIND {
                let e = &mut DELPHI_SITE_CACHE[slot];
                if r < 0 {
                    e.misses = e.misses.saturating_add(1);
                    if e.misses >= DELPHI_SITE_MISS_STREAK {
                        e.skip = DELPHI_SITE_SKIP_CALLS;
                        e.misses = 0;
                    }
                }
                else {
                    e.misses = 0;
                }
            }
            return r;
        }
    }
    let site = match ret.checked_sub(5) {
        Some(site) => site,
        None => return delphi_miss(1),
    };
    if !wbuf_ok(&acc, site, 5, false) || *memory::mem8.add(site as usize) != 0xE8 {
        return delphi_miss(1);
    }
    let target = ret.wrapping_add(wbuf_read_u32(site + 1));
    let epoch = DELPHI_CODE_EPOCH;
    DELPHI_RTL_LAST_FAIL_KIND = -1;
    let r = delphi_call_site_inner(&acc, esp, ebp, ebx, target, -1);
    if DELPHI_SITE_CACHE_ON && r < 0 && DELPHI_RTL_LAST_FAIL_KIND >= RTL_INIT_RECORD_KIND {
        delphi_site_remember(ret, target, DELPHI_RTL_LAST_FAIL_KIND, epoch);
    }
    if DELPHI_SITE_CACHE_ON && ((DELPHI_TRUNC_KIND..=DELPHI_FLOOR_KIND).contains(&r) || ((RTL_INIT_RECORD_KIND..=RTL_DYN_SETLEN_KIND).contains(&r) || (GM8_VERTEX_KIND..GM8_VERTEX_KIND + 8).contains(&r) || r == GM8_FIND_KIND || r == DELPHI_MOVE_KIND)) {
        delphi_site_remember(ret, target, r, epoch);
    }
    r
}

static mut WBUF_CALL_SITES: u32 = 1;
static mut WBUF_CALL_SITES_COMPILED: u32 = 0;
static mut WBUF_CALL_SITE_HITS: u32 = 0;
static mut WBUF_CALL_SITE_FALLBACKS: u32 = 0;

#[no_mangle]
pub unsafe fn jit_wbuf_call_sites_set_enabled(enabled: u32) { WBUF_CALL_SITES = (enabled != 0) as u32; }
#[no_mangle]
pub unsafe fn jit_wbuf_call_sites_get_enabled() -> u32 { WBUF_CALL_SITES }
#[no_mangle]
pub unsafe fn jit_wbuf_call_sites_get_compiled() -> u32 { WBUF_CALL_SITES_COMPILED }
#[no_mangle]
pub unsafe fn jit_wbuf_call_sites_get_hits() -> u32 { WBUF_CALL_SITE_HITS }
#[no_mangle]
pub unsafe fn jit_wbuf_call_sites_get_fallbacks() -> u32 { WBUF_CALL_SITE_FALLBACKS }

unsafe fn wbuf_intrinsic_find(target: u32) -> WbufIntrinsicDesc {
    for hot in WBUF_INTRINSIC_HOT {
        if hot.target == target {
            return hot;
        }
    }
    // The direct slots cover the common shader/draw targets. Keep the exact table as a
    // correctness-preserving secondary path: duplicate exports can legitimately make a
    // different same-name stub hot, and the outer min/max guard has already rejected the
    // overwhelming majority of ordinary indirect CALL targets.
    let start = wbuf_intrinsic_hash(target);
    for probe in 0..WBUF_INTRINSIC_PROBES {
        let candidate = WBUF_INTRINSIC_TABLE[(start + probe) & (WBUF_INTRINSIC_CAPACITY - 1)];
        if candidate.target == target {
            return candidate;
        }
        if candidate.target == 0 {
            break;
        }
    }
    WBUF_INTRINSIC_EMPTY
}

/// Compile-time filter for a direct CALL: true when its target is a `jmp dword [abs32]`
/// import thunk whose slot currently holds a registered WBUF target. Only a hint for the
/// code shape; `jit_wbuf_intrinsic_execute_call_site` re-checks every byte at run time.
pub(crate) unsafe fn wbuf_call_site_candidate(call_target: i32) -> bool {
    if WBUF_CALL_SITES == 0 || WBUF_INTRINSIC_ENABLED == 0 || WBUF_INTRINSIC_REGISTERED == 0 {
        return false;
    }
    let stub = match cpu::translate_address_read_no_side_effects(call_target) {
        Ok(phys) => phys,
        Err(()) => return false,
    };
    if stub & 0xFFF > 0x1000 - 6 || !wbuf_guest_range_ok(stub, 6) || memory::in_mapped_range(stub) {
        return false;
    }
    if memory::read8(stub) != 0xFF || memory::read8(stub + 1) != 0x25 {
        return false;
    }
    let slot = memory::read32s(stub + 2);
    let slot_phys = match cpu::translate_address_read_no_side_effects(slot) {
        Ok(phys) => phys,
        Err(()) => return false,
    };
    if slot_phys & 0xFFF > 0x1000 - 4
        || !wbuf_guest_range_ok(slot_phys, 4)
        || memory::in_mapped_range(slot_phys)
    {
        return false;
    }
    let target = memory::read32s(slot_phys) as u32;
    if wbuf_intrinsic_find(target).target == 0 {
        return false;
    }
    if !codegen_dry_run() {
        WBUF_CALL_SITES_COMPILED = WBUF_CALL_SITES_COMPILED.wrapping_add(1);
    }
    true
}

/// Runs after a direct `CALL rel32` has pushed its return address. When the callee is still
/// a `jmp dword [abs32]` thunk whose slot holds a registered target, executes that target
/// exactly as the tail-JMP path would and returns the stack cleanup (the caller then pops the
/// return address itself). -1 lets the CALL proceed into the thunk unchanged.
#[no_mangle]
pub unsafe fn jit_wbuf_intrinsic_execute_call_site(esp: u32) -> i32 {
    if WBUF_INTRINSIC_ENABLED == 0 || WBUF_CALL_SITES == 0 {
        return -1;
    }
    let cleanup = wbuf_call_site_inner(esp);
    if cleanup < 0 {
        WBUF_CALL_SITE_FALLBACKS = WBUF_CALL_SITE_FALLBACKS.wrapping_add(1);
    }
    else {
        WBUF_CALL_SITE_HITS = WBUF_CALL_SITE_HITS.wrapping_add(1);
        WBUF_INTRINSIC_HITS = WBUF_INTRINSIC_HITS.wrapping_add(1);
    }
    cleanup
}

unsafe fn wbuf_call_site_inner(esp: u32) -> i32 {
    WBUF_WALKED = false;
    let acc = wbuf_access();
    if !wbuf_ok(&acc, esp, 4, false) {
        return -1;
    }
    let ret = wbuf_read_u32(esp);
    let site = match ret.checked_sub(5) {
        Some(site) => site,
        None => return -1,
    };
    if !wbuf_ok(&acc, site, 5, false) || *memory::mem8.add(site as usize) != 0xE8 {
        return -1;
    }
    let stub = ret.wrapping_add(wbuf_read_u32(site + 1));
    if !wbuf_ok(&acc, stub, 6, false)
        || *memory::mem8.add(stub as usize) != 0xFF
        || *memory::mem8.add(stub as usize + 1) != 0x25
    {
        return -1;
    }
    let slot = wbuf_read_u32(stub + 2);
    if !wbuf_ok(&acc, slot, 4, false) {
        return -1;
    }
    let target = wbuf_read_u32(slot);
    if target < WBUF_INTRINSIC_MIN_TARGET || target > WBUF_INTRINSIC_MAX_TARGET {
        return -1;
    }
    let cleanup = match esp.checked_add(4) {
        Some(args) => wbuf_intrinsic_execute_with(&acc, target, args, 4),
        None => -1,
    };
    if cleanup >= 0 && WBUF_WALKED {
        wbuf_range_fill_tlb(site, 5, false);
        wbuf_range_fill_tlb(stub, 6, false);
        wbuf_range_fill_tlb(slot, 4, false);
    }
    cleanup
}

/// Every guest range this may touch is validated — bounds AND paging — before the first byte
/// moves, so a decline is indistinguishable from the CALL never having been intercepted.
unsafe fn wbuf_intrinsic_execute_inner(target: u32, esp: u32, lead: u32) -> i32 {
    let acc = wbuf_access();
    wbuf_intrinsic_execute_with(&acc, target, esp, lead)
}

#[inline(always)]
unsafe fn wbuf_intrinsic_execute_with(acc: &WbufAccess, target: u32, esp: u32, lead: u32) -> i32 {
    let desc = wbuf_intrinsic_find(target);
    if desc.target != 0 && cpu::DBG_ENABLED && cpu::DBG_BP_COUNT != 0 {
        return -1;
    }
    // The control word is read AND written back, so it must be writable, not merely present.
    if desc.target == 0 || !wbuf_ok(acc, desc.ctrl_addr, 4, true) {
        return -1;
    }

    let kind = desc.meta & 0xFF;
    let arg_count = desc.meta >> 8 & 0xFF;
    let is_stdcall = desc.meta >> 16 & 1 != 0;
    let stack_bytes = arg_count * 4;
    let stack_base = match esp.checked_sub(lead) {
        Some(base) => base,
        None => return -1,
    };
    if !wbuf_ok(acc, stack_base, lead + stack_bytes, false) {
        return -1;
    }

    let head = wbuf_read_u32(desc.ctrl_addr);
    if head > desc.capacity {
        return -1;
    }

    let mut payload = (0u32, 0u32); // (data_ptr, byte length) — empty for the scalar kind
    let stride = if kind == WBUF_KIND_SCALAR {
        (arg_count + 1) * 4
    }
    else if kind == WBUF_KIND_NO_ARGS {
        8
    }
    else {
        let data_ptr = wbuf_read_u32(esp + 8);
        let vec4_count = wbuf_read_u32(esp + 12);
        if vec4_count == 0 || vec4_count > 256 {
            return -1;
        }
        let payload_bytes = vec4_count * 16;
        if !wbuf_ok(acc, data_ptr, payload_bytes, false) {
            return -1;
        }
        payload = (data_ptr, payload_bytes);
        (4 + vec4_count * 4) * 4
    };
    let dst = match desc.data_base.checked_add(head) {
        Some(dst) => dst,
        None => return -1,
    };
    if stride > desc.capacity - head || !wbuf_ok(acc, dst, stride, true) {
        return -1;
    }
    // The ring is guest-addressable and both source ranges are guest-controlled, so an
    // aliasing caller could otherwise make the copy read bytes this call is still writing.
    if wbuf_ranges_overlap(payload.0, payload.1, dst, stride)
        || wbuf_ranges_overlap(stack_base, lead + stack_bytes, dst, stride)
    {
        return -1;
    }

    if WBUF_WALKED {
        wbuf_range_fill_tlb(desc.ctrl_addr, 4, true);
        wbuf_range_fill_tlb(stack_base, lead + stack_bytes, false);
        wbuf_range_fill_tlb(dst, stride, true);
        wbuf_range_fill_tlb(payload.0, payload.1, false);
    }

    wbuf_write_u32(dst, desc.func_id);
    if kind == WBUF_KIND_SCALAR {
        for i in 0..arg_count {
            wbuf_write_u32(dst + 4 + i * 4, wbuf_read_u32(esp + i * 4));
        }
    }
    else if kind == WBUF_KIND_NO_ARGS {
        wbuf_write_u32(dst + 4, 0);
    }
    else {
        let this_ptr = wbuf_read_u32(esp);
        let start_reg = wbuf_read_u32(esp + 4);
        let data_ptr = wbuf_read_u32(esp + 8);
        let vec4_count = wbuf_read_u32(esp + 12);
        wbuf_write_u32(dst + 4, this_ptr);
        wbuf_write_u32(dst + 8, start_reg);
        wbuf_write_u32(dst + 12, vec4_count);
        std::ptr::copy_nonoverlapping(
            memory::mem8.add(data_ptr as usize),
            memory::mem8.add((dst + 16) as usize),
            (vec4_count * 16) as usize,
        );
    }
    wbuf_write_u32(desc.ctrl_addr, head + stride);
    if is_stdcall { stack_bytes as i32 } else { 0 }
}

#[no_mangle]
pub unsafe fn jit_wbuf_intrinsic_get_hits() -> u32 { WBUF_INTRINSIC_HITS }
#[no_mangle]
pub unsafe fn jit_wbuf_intrinsic_get_fallbacks() -> u32 { WBUF_INTRINSIC_FALLBACKS }
#[no_mangle]
pub unsafe fn jit_wbuf_intrinsic_get_probe_misses() -> u32 { WBUF_INTRINSIC_PROBE_MISSES }
#[no_mangle]
pub unsafe fn jit_wbuf_intrinsic_get_enabled() -> u32 { WBUF_INTRINSIC_ENABLED }
#[no_mangle]
pub unsafe fn jit_wbuf_intrinsic_get_registered() -> u32 { WBUF_INTRINSIC_REGISTERED }
#[no_mangle]
pub unsafe fn jit_wbuf_intrinsic_get_min_target() -> u32 { WBUF_INTRINSIC_MIN_TARGET }
#[no_mangle]
pub unsafe fn jit_wbuf_intrinsic_get_max_target() -> u32 { WBUF_INTRINSIC_MAX_TARGET }
#[no_mangle]
pub unsafe fn jit_wbuf_intrinsic_get_codegen_call32() -> u32 { WBUF_INTRINSIC_CODEGEN_CALL32 }
#[no_mangle]
pub unsafe fn jit_wbuf_intrinsic_get_codegen_ss32() -> u32 { WBUF_INTRINSIC_CODEGEN_SS32 }
#[no_mangle]
pub unsafe fn jit_wbuf_intrinsic_reset_stats() {
    WBUF_INTRINSIC_HITS = 0;
    WBUF_INTRINSIC_FALLBACKS = 0;
    WBUF_INTRINSIC_PROBE_MISSES = 0;
}

/// Drop all process-owned WBUF intrinsic state. Generated modules only retain pointers to
/// these runtime words, so clearing the registry is sufficient to make every old CALL site
/// decline safely until the next process publishes fresh descriptors.
#[no_mangle]
pub unsafe fn jit_wbuf_intrinsic_clear_registry() {
    WBUF_INTRINSIC_ENABLED = 0;
    WBUF_INTRINSIC_MIN_TARGET = u32::MAX;
    WBUF_INTRINSIC_MAX_TARGET = 0;
    WBUF_INTRINSIC_TABLE = [WBUF_INTRINSIC_EMPTY; WBUF_INTRINSIC_CAPACITY];
    WBUF_INTRINSIC_BITMAP = [0; 8192];
    WBUF_INTRINSIC_HOT = [WBUF_INTRINSIC_EMPTY; WBUF_INTRINSIC_HOT_CAPACITY];
    WBUF_INTRINSIC_HOT_MIN_TARGET = u32::MAX;
    WBUF_INTRINSIC_HOT_MAX_TARGET = 0;
    WBUF_INTRINSIC_REGISTERED = 0;
    WBUF_INTRINSIC_HITS = 0;
    WBUF_INTRINSIC_FALLBACKS = 0;
    WBUF_INTRINSIC_PROBE_MISSES = 0;
    WBUF_INTRINSIC_CODEGEN_CALL32 = 0;
    WBUF_INTRINSIC_CODEGEN_SS32 = 0;
}

// Maximum number of pages per wasm module. Necessary for the following reasons:
// - There is an upper limit on the size of a single function in wasm (currently ~7MB in all browsers)
//   See https://github.com/WebAssembly/design/issues/1138
// - v8 poorly handles large br_table elements and OOMs on modules much smaller than the above limit
//   See https://bugs.chromium.org/p/v8/issues/detail?id=9697 and https://bugs.chromium.org/p/v8/issues/detail?id=9141
//   Will hopefully be fixed in the near future by generating direct control flow
static mut MAX_PAGES: u32 = 3;

static mut JIT_USE_LOOP_SAFETY: bool = true;

// Page-tail compilation. Stock v86 never analyses an instruction that STARTS in the last
// MAX_INSTRUCTION_LENGTH bytes of a page: the analyser reads raw physical bytes, and an
// instruction there may run onto the next PHYSICAL page, which is not the next virtual page,
// may be unmapped or MMIO, and whose later writes would not invalidate this page's module.
// With this on, every analysis is bounded to the page (cpu_context::decode_within): an
// instruction that fits -- including one ending exactly at the page end -- is compiled, and
// one that would cross is cut off before any byte of the next page is read and left to the
// interpreter's real page-crossing fetch. Code-shaping; default off emits byte-identical
// modules. Needs a JIT cache clear to take effect on already-compiled pages.
static mut JIT_PAGE_TAILS: bool = false;

#[no_mangle]
pub fn set_jit_page_tails(on: u32) { unsafe { JIT_PAGE_TAILS = on != 0 } }
#[no_mangle]
pub fn get_jit_page_tails() -> u32 { unsafe { JIT_PAGE_TAILS as u32 } }
fn page_tails_enabled() -> bool { unsafe { JIT_PAGE_TAILS } }

// Exit-site sampling for the harness EIP profiler. A JS sampler can only read CPU state between
// slices, and a slice ends at the first budget check after its instruction budget runs out:
// a module exit or chain attempt, which has already written the TARGET's address into
// instruction_pointer. Sampled EIPs therefore name the block entered next, not the activation
// that spent the budget. With this on, every real module exit stores its own exit instruction
// (a physical address, equal to the virtual one under an identity map) into
// JIT_EXIT_SITE_EIP, and cycle_internal stores the dispatch entry first, so the slot always
// names the last activation that ran. Code-shaping and folded into the fingerprint only when
// on; needs a JIT cache clear to reach already-compiled modules.
static mut JIT_EXIT_SITE_SAMPLING: bool = false;
pub static mut JIT_EXIT_SITE_EIP: u32 = 0;

#[no_mangle]
pub fn set_jit_exit_site_sampling(on: u32) { unsafe { JIT_EXIT_SITE_SAMPLING = on != 0 } }
#[no_mangle]
pub fn get_jit_exit_site_sampling() -> u32 { unsafe { JIT_EXIT_SITE_SAMPLING as u32 } }
#[no_mangle]
pub fn jit_exit_site_eip() -> u32 { unsafe { JIT_EXIT_SITE_EIP } }
pub fn exit_site_sampling_enabled() -> bool { unsafe { JIT_EXIT_SITE_SAMPLING } }

// x87 80-bit memory forms in relaxed FPU mode. FLD m80 converts inline when the image is
// exactly representable as f64 (zero, or a normal value with the integer bit set, the low
// 11 significand bits clear and the exponent in the f64 normal range); every other image
// takes the helper and keeps its full 80-bit value. FSTP m80 writes a relaxed register
// inline (zero or a normal f64, which convert exactly) and leaves everything else to the
// helper, and it no longer ends the basic block. Code-shaping; default off emits
// byte-identical modules. Changing the mode clears the JIT cache, so no module compiled
// under one mode is captured for AOT under another.
// Mode 2 is a deliberately wrong build for the differential's negative control: FLD m80
// also converts images whose low significand bits are set, truncating them.
static mut JIT_X87_M80_INLINE: u32 = 0;

#[no_mangle]
pub fn set_jit_x87_m80_inline(mode: u32) {
    let mode = if mode > 2 { 1 } else { mode };
    unsafe {
        if JIT_X87_M80_INLINE == mode {
            return;
        }
        JIT_X87_M80_INLINE = mode;
    }
    jit_clear_cache_js();
}
#[no_mangle]
pub fn get_jit_x87_m80_inline() -> u32 { unsafe { JIT_X87_M80_INLINE } }
pub fn x87_m80_inline_enabled() -> bool { unsafe { JIT_X87_M80_INLINE != 0 } }
pub fn x87_m80_inline_mutated() -> bool { unsafe { JIT_X87_M80_INLINE == 2 } }

// Hot-edge region formation. A module stops growing at a page whose entries are already
// compiled elsewhere (page_blacklist) or at MAX_PAGES, so a hot direct CALL/JMP between two
// such pages leaves the module on every execution: spill, return to cycle_internal, dispatch,
// reload. With this on, generated code tags each constant-target module exit with its source
// page; cycle_internal samples (source page, target eip) pairs, and a pair that stays hot is
// JOINED: the source module is freed, and its recompilation may pull the target's page in
// beyond both the blacklist and the page cap (at most HOT_EDGE_EXTRA_PAGES more). The joined
// module becomes the target page's dispatch owner; the previous owner keeps it as a hidden
// page, so every module containing the page is still freed by a write to it. Only WHICH pages
// a module covers changes -- the multi-page machinery (page-switch checks, per-page entry
// lists, page-granular invalidation) is the stock one. Code-shaping; default off emits
// byte-identical modules. With block chaining, sample cross-page direct CALLs by
// occasionally exiting their chain at the CALL's already-committed target EIP.
static mut JIT_HOT_EDGE_REGIONS: bool = false;

// Guard groups (analysis::gg_plan, codegen GgCtx). A module is first compiled as a dry run that
// records its guarded accesses, register writes and barriers; the plan names anchors (one TLB
// check widened to the group's extent) and members (no check while the anchor's ok holds, the
// normal guarded path otherwise); the module is then emitted from the plan and kept only if
// that pass recorded the identical stream. Code-shaping; default off emits byte-identical
// modules (the dry run and the plan are never built). Needs a JIT cache clear to take effect.
static mut JIT_GUARD_GROUPS: bool = false;
/// Bit 0 (UNSOUND negative control): members skip the ok test. Bit 1 (UNSOUND negative
/// control): a base-register write neither ends nor shifts a group. Bit 2: compile runtime
/// counters (GG_RT_*) into grouped accesses. Bit 3 (UNSOUND negative control): barriers are
/// ignored.
static mut GG_DEBUG: u32 = 0;
pub const GG_DEBUG_NC_SKIP_OK: u32 = 1;
pub const GG_DEBUG_NC_NO_BASE_KILL: u32 = 2;
pub const GG_DEBUG_COUNT: u32 = 4;
pub const GG_DEBUG_NC_NO_BARRIER: u32 = 8;
static mut GG_MAX_EXTENT: u32 = 1024;
static mut GG_MAX_SLOTS: u32 = 24;
/// Codegen-time counters that must not count the dry run.
static mut CODEGEN_DRY_RUN: bool = false;
pub fn codegen_dry_run() -> bool { unsafe { CODEGEN_DRY_RUN } }

// Runtime counters, compiled in only under GG_DEBUG_COUNT (they perturb timing: counts only).
// + kind (R/W/RMW): member fast arm, member fallback, every guarded access in any module.
pub const GG_RT_MEMBER_FAST: usize = 0;
pub const GG_RT_MEMBER_SLOW: usize = 3;
pub const GG_RT_ANCHOR: usize = 6;
pub const GG_RT_ANCHOR_OK: usize = 7;
pub const GG_RT_ACCESS: usize = 8;
/// Accesses of grouped modules that got no role: + 0 no address description, 1 not at the
/// instruction's top level, 2 top level (no group reached them and they did not anchor one).
pub const GG_RT_NONE: usize = 12;
const GG_RT_COUNT: usize = 16;
static mut GG_RT: [u64; GG_RT_COUNT] = [0; GG_RT_COUNT];
pub fn gg_rt_addr(i: usize) -> u32 { unsafe { (&raw mut GG_RT[i]) as u32 } }
pub fn gg_count_enabled() -> bool { unsafe { GG_DEBUG & GG_DEBUG_COUNT != 0 } }

// Compile-time census: 0 modules planned, 1 modules emitted with roles, 2 plans abandoned
// (the emitting pass recorded a different stream), 3 anchors, 4 members, 5 anchors dropped for
// extent, 6 keys dropped for slots, 7 analyses not converged, 8 accesses recorded, 9 of them
// with an address description, 10 of them at instruction top level, 11 plans abandoned for
// the local budget.
// 12..=15: plans not made, by GgPlan::bail (malformed, block mismatch, availability, anchors).
const GG_STAT_COUNT: usize = 16;
static mut GG_STATS: [u64; GG_STAT_COUNT] = [0; GG_STAT_COUNT];
fn gg_stat_add(i: usize, n: u64) { unsafe { GG_STATS[i] += n } }

static mut GG_BARRIER_NAMES: Vec<(String, u64)> = Vec::new();
pub fn gg_note_barrier_name(name: &str) {
    if !codegen_dry_run() {
        return;
    }
    unsafe {
        let names = &mut *std::ptr::addr_of_mut!(GG_BARRIER_NAMES);
        match names.iter_mut().find(|(n, _)| n == name) {
            Some(e) => e.1 += 1,
            None => names.push((name.to_string(), 1)),
        }
    }
}

// Diagnostic: a text record of every emitted plan (one line per grouped access).
static mut GG_TRACE: bool = false;
static mut GG_TRACE_TEXT: String = String::new();
#[no_mangle]
pub fn set_jit_guard_groups_trace(on: u32) {
    unsafe {
        GG_TRACE = on != 0;
        (&mut *std::ptr::addr_of_mut!(GG_TRACE_TEXT)).clear();
    }
}
#[no_mangle]
pub fn gg_trace_ptr() -> u32 { unsafe { (&*std::ptr::addr_of!(GG_TRACE_TEXT)).as_ptr() as u32 } }
#[no_mangle]
pub fn gg_trace_len() -> u32 { unsafe { (&*std::ptr::addr_of!(GG_TRACE_TEXT)).len() as u32 } }
fn gg_trace_plan(plan: &analysis::GgPlan, used: bool) {
    use std::fmt::Write;
    let t = unsafe { &mut *std::ptr::addr_of_mut!(GG_TRACE_TEXT) };
    if t.len() > (4 << 20) {
        return;
    }
    let _ = writeln!(t, "module used={} anchors={} members={} slots={}", used, plan.anchors, plan.members, plan.slots);
    for (i, ev) in plan.accesses.iter().enumerate() {
        if let analysis::GgEvent::Access { at, kind, width, desc, top } = ev {
            let d = match desc {
                Some(d) => format!("seg{} b{} i{} s{} d{}", d.seg, d.base, d.index, d.scale, d.disp),
                None => "-".to_string(),
            };
            let _ = writeln!(t, "  {:08x} k{} w{} top{} {} {:?}", at, kind, width, *top as u8, d, plan.roles[i]);
        }
    }
}

#[no_mangle]
pub fn set_jit_guard_groups(on: u32) { unsafe { JIT_GUARD_GROUPS = on != 0 } }
#[no_mangle]
pub fn get_jit_guard_groups() -> u32 { unsafe { JIT_GUARD_GROUPS as u32 } }
#[no_mangle]
pub fn set_jit_guard_groups_debug(bits: u32) {
    unsafe {
        GG_DEBUG = bits & 15;
        analysis::GG_DEBUG_NO_BASE_KILL = bits & GG_DEBUG_NC_NO_BASE_KILL != 0;
        analysis::GG_DEBUG_NO_BARRIER = bits & GG_DEBUG_NC_NO_BARRIER != 0;
    }
}
#[no_mangle]
pub fn get_jit_guard_groups_debug() -> u32 { unsafe { GG_DEBUG } }
#[no_mangle]
pub fn set_jit_guard_groups_params(max_extent: u32, max_slots: u32) {
    unsafe {
        GG_MAX_EXTENT = max_extent.clamp(8, 0x1000);
        GG_MAX_SLOTS = max_slots.clamp(1, 48);
    }
}
#[no_mangle]
pub fn get_jit_guard_groups_param(i: u32) -> u32 {
    unsafe {
        match i {
            0 => GG_MAX_EXTENT,
            _ => GG_MAX_SLOTS,
        }
    }
}
#[no_mangle]
pub fn get_jit_guard_group_stat(i: u32) -> f64 {
    unsafe { if (i as usize) < GG_STAT_COUNT { GG_STATS[i as usize] as f64 } else { -1.0 } }
}
#[no_mangle]
pub fn get_jit_guard_group_rt(i: u32) -> f64 {
    unsafe { if (i as usize) < GG_RT_COUNT { GG_RT[i as usize] as f64 } else { -1.0 } }
}
#[no_mangle]
pub fn jit_guard_group_stats_reset() {
    unsafe {
        GG_STATS = [0; GG_STAT_COUNT];
        GG_RT = [0; GG_RT_COUNT];
        (&mut *std::ptr::addr_of_mut!(GG_BARRIER_NAMES)).clear();
    }
}
#[no_mangle]
pub fn jit_guard_group_rt_reset() { unsafe { GG_RT = [0; GG_RT_COUNT] } }
#[no_mangle]
pub fn gg_barrier_count() -> u32 { unsafe { (&*std::ptr::addr_of!(GG_BARRIER_NAMES)).len() as u32 } }
#[no_mangle]
pub fn gg_barrier_name_ptr(i: u32) -> u32 {
    unsafe { (&*std::ptr::addr_of!(GG_BARRIER_NAMES)).get(i as usize).map_or(0, |e| e.0.as_ptr() as u32) }
}
#[no_mangle]
pub fn gg_barrier_name_len(i: u32) -> u32 {
    unsafe { (&*std::ptr::addr_of!(GG_BARRIER_NAMES)).get(i as usize).map_or(0, |e| e.0.len() as u32) }
}
#[no_mangle]
pub fn gg_barrier_hits(i: u32) -> f64 {
    unsafe { (&*std::ptr::addr_of!(GG_BARRIER_NAMES)).get(i as usize).map_or(0.0, |e| e.1 as f64) }
}

/// Guard groups apply to a module only when no other guard experiment reshapes its accesses.
fn guard_groups_for(state_flags: CachedStateFlags) -> bool {
    unsafe {
        JIT_GUARD_GROUPS
            && !fastmem_writes_compile_enabled(state_flags)
            && crate::cpu::perm_map::get_perm_map_reads() == 0
            && JIT_READ_TLB_CACHE_MODE == 0
            && crate::codegen::get_stack_raw_unsafe() == 0
    }
}
static mut HOT_EDGE_THRESHOLD: u32 = 256;
static mut HOT_EDGE_EXTRA_PAGES: u32 = 5;
static mut HOT_EDGE_MAX_JOINS: u32 = 256;
static mut HOT_EDGE_PROMPT_REFORM: bool = true;
#[no_mangle]
pub fn set_jit_hot_edge_prompt_reform(on: u32) { unsafe { HOT_EDGE_PROMPT_REFORM = on != 0 } }
#[no_mangle]
pub fn get_jit_hot_edge_prompt_reform() -> u32 { unsafe { HOT_EDGE_PROMPT_REFORM as u32 } }
// Sample one exit in 2^HOT_EDGE_SAMPLE_SHIFT: the per-exit cost is then one load and a branch.
const HOT_EDGE_SAMPLE_SHIFT: u32 = 4;
// A generated direct-call exit is already sampled. The high bit is outside the
// range of physical page numbers plus one.
const HOT_EDGE_PRESAMPLED: u32 = 1 << 31;
// Halve every counter each 2^16 samples (~1M exits), so "hot" means a sustained rate.
const HOT_EDGE_DECAY_MASK: u32 = 0xFFFF;
const HOT_EDGE_SLOTS: usize = 1024;
#[derive(Clone, Copy)]
struct HotEdgeSlot {
    src: u32,
    tgt: u32,
    hits: u32,
}
// Heap-allocated on first use, not a static: std on this target seeds every HashMap from the
// address of its first heap allocation, and 12 KB of new statics moves the heap base -- which
// reorders the stock page walk and hands the switch-OFF engine different (equally valid)
// modules than a build without this feature. OFF must stay byte-identical, so OFF allocates
// nothing.
static mut HOT_EDGES: Option<Box<[HotEdgeSlot; HOT_EDGE_SLOTS]>> = None;
fn hot_edges() -> &'static mut [HotEdgeSlot; HOT_EDGE_SLOTS] {
    unsafe {
        let slot = &mut *std::ptr::addr_of_mut!(HOT_EDGES);
        slot.get_or_insert_with(|| Box::new([HotEdgeSlot { src: 0, tgt: 0, hits: 0 }; HOT_EDGE_SLOTS]))
    }
}
// Written by generated code right before a constant-target exit: source phys page + 1.
static mut HOT_EDGE_EXIT_SRC: u32 = 0;
static mut HOT_EDGE_TICK: u32 = 0;
static mut HOT_EDGE_SAMPLES: u32 = 0;
// [joins, reforms, refused, joined compiles, joined bytes, all compiles, all bytes,
//  samples, joined pages admitted]
static mut HOT_EDGE_STATS: [u64; 9] = [0; 9];

#[no_mangle]
pub fn set_jit_hot_edge_regions(on: u32) { unsafe { JIT_HOT_EDGE_REGIONS = on != 0 } }
#[no_mangle]
pub fn get_jit_hot_edge_regions() -> u32 { unsafe { JIT_HOT_EDGE_REGIONS as u32 } }
/// threshold = samples within a decay window; extra = pages a join may add past MAX_PAGES.
#[no_mangle]
pub fn set_jit_hot_edge_params(threshold: u32, extra_pages: u32, max_joins: u32) {
    unsafe {
        HOT_EDGE_THRESHOLD = threshold.max(1);
        HOT_EDGE_EXTRA_PAGES = extra_pages.min(16);
        HOT_EDGE_MAX_JOINS = max_joins;
    }
}
#[no_mangle]
pub fn get_jit_hot_edge_stat(i: u32) -> f64 {
    unsafe { (&*std::ptr::addr_of!(HOT_EDGE_STATS)).get(i as usize).map_or(0.0, |v| *v as f64) }
}
/// Forget all evidence and joins (the A/B harness calls this with every cache clear, so an
/// arm never inherits the other arm's region decisions).
#[no_mangle]
pub fn jit_hot_edge_reset() {
    unsafe {
        if let Some(t) = (*std::ptr::addr_of_mut!(HOT_EDGES)).as_mut() {
            for e in t.iter_mut() {
                *e = HotEdgeSlot { src: 0, tgt: 0, hits: 0 };
            }
        }
        HOT_EDGE_EXIT_SRC = 0;
        HOT_EDGE_TICK = 0;
        HOT_EDGE_SAMPLES = 0;
        HOT_EDGE_STATS = [0; 9];
    }
    let mut ctx = get_jit_state();
    ctx.region_joins.clear();
    ctx.region_join_done.clear();
}
pub fn hot_edge_regions_enabled() -> bool { unsafe { JIT_HOT_EDGE_REGIONS } }
fn hot_call_regions_enabled() -> bool { hot_edge_regions_enabled() && block_chaining_enabled() }
fn hot_edge_exit_src_addr() -> u32 { std::ptr::addr_of!(HOT_EDGE_EXIT_SRC) as u32 }

/// cycle_internal, right after a compiled module returned: `target` is the eip it left at.
/// Only a constant-target exit tags HOT_EDGE_EXIT_SRC, and the tag is consumed here, so a
/// pair is never formed across an interrupt, a thread switch or a different exit kind.
#[inline]
pub fn hot_edge_note_exit(target: u32) {
    let src = unsafe { HOT_EDGE_EXIT_SRC };
    if src == 0 {
        return;
    }
    unsafe { HOT_EDGE_EXIT_SRC = 0 };
    if src & HOT_EDGE_PRESAMPLED != 0 {
        hot_edge_sample(src & !HOT_EDGE_PRESAMPLED, target);
        return;
    }
    unsafe {
        HOT_EDGE_TICK = HOT_EDGE_TICK.wrapping_add(1);
        if HOT_EDGE_TICK & ((1 << HOT_EDGE_SAMPLE_SHIFT) - 1) != 0 {
            return;
        }
    }
    hot_edge_sample(src, target);
}

#[cold]
fn hot_edge_sample(src: u32, target: u32) {
    let fire = unsafe {
        HOT_EDGE_STATS[7] += 1;
        HOT_EDGE_SAMPLES = HOT_EDGE_SAMPLES.wrapping_add(1);
        if HOT_EDGE_SAMPLES & HOT_EDGE_DECAY_MASK == 0 {
            for e in hot_edges().iter_mut() {
                e.hits >>= 1;
            }
        }
        let h = (src.wrapping_mul(0x9E37_79B1) ^ target.wrapping_mul(0x85EB_CA6B)) >> 22;
        let slot = &mut hot_edges()[h as usize & (HOT_EDGE_SLOTS - 1)];
        if slot.src == src && slot.tgt == target {
            slot.hits += 1;
        }
        else if slot.hits == 0 {
            *slot = HotEdgeSlot { src, tgt: target, hits: 1 };
        }
        else {
            // Space-saving decrement: a hot pair survives a stream of cold ones sharing its slot.
            slot.hits -= 1;
        }
        if slot.hits >= HOT_EDGE_THRESHOLD {
            slot.hits = 0;
            true
        }
        else {
            false
        }
    };
    if fire {
        hot_edge_form(Page::of_u32(src - 1), target);
    }
}

/// Record a join and free the source module so it recompiles with the target page in reach.
/// Runs between module entries (cycle_internal), where freeing modules is safe.
fn hot_edge_form(src_page: Page, target: u32) {
    let mut ctx = get_jit_state();
    let refuse = |ctx: &mut JitState| {
        let _ = ctx;
        unsafe { HOT_EDGE_STATS[2] += 1 };
    };
    if ctx.compiling.is_some() {
        // A module is in flight; its publication could race the free below. Try again later.
        return refuse(&mut ctx);
    }
    let tgt_phys = match cpu::translate_address_read_no_side_effects(target as i32) {
        Ok(p) => p,
        Err(()) => return refuse(&mut ctx),
    };
    let tgt_page = Page::page_of(tgt_phys);
    if tgt_page == src_page
        || region_target_excluded(target)
        || ctx.region_join_done.contains(&(src_page, tgt_page))
        || unsafe { HOT_EDGE_STATS[0] } >= unsafe { HOT_EDGE_MAX_JOINS } as u64
    {
        return refuse(&mut ctx);
    }
    let src_index = match ctx.pages.get(&src_page) {
        Some(info) => info.wasm_table_index,
        None => return refuse(&mut ctx),
    };
    if ctx.pages.get(&tgt_page).map_or(false, |info| info.wasm_table_index == src_index) {
        return refuse(&mut ctx);
    }
    ctx.region_join_done.insert((src_page, tgt_page));
    let joins = ctx.region_joins.entry(src_page).or_insert_with(Vec::new);
    if joins.len() as u32 >= unsafe { HOT_EDGE_EXTRA_PAGES } {
        return refuse(&mut ctx);
    }
    joins.push(tgt_page);
    unsafe {
        HOT_EDGE_STATS[0] += 1;
        HOT_EDGE_STATS[1] += 1;
    }
    if unsafe { HOT_EDGE_PROMPT_REFORM } {
        free_for_reform(&mut ctx, src_index);
    }
    else {
        free_wasm_module_tree(&mut ctx, src_index);
    }
}

fn free_for_reform(ctx: &mut JitState, root: WasmTableIndex) {
    let before: Vec<Page> = ctx.pages.keys().copied().collect();
    free_wasm_module_tree(ctx, root);
    for page in before {
        if ctx.pages.contains_key(&page) {
            continue;
        }
        if let Some((hotness, _)) = ctx.entry_points.get_mut(&page) {
            *hotness = (*hotness).max(get_jit_threshold());
        }
    }
}

fn straddle_analysis(phys: u32, virt: i32, cpu: &CpuContext) -> Option<u32> {
    let next_virt = (virt & !0xFFF).wrapping_add(0x1000);
    let next_phys = cpu::translate_address_read_no_side_effects(next_virt).ok()?;
    if next_phys & !0xFFF != (phys & !0xFFF) + 0x1000 || memory::in_mapped_range(next_phys) {
        return None;
    }
    let mut c = CpuContext { eip: phys, ..cpu.clone() };
    let limit = (phys & !0xFFF) + 0x1000 + 15;
    let (analysis, fits) = crate::cpu_context::decode_within(limit, || analysis::analyze_step(&mut c));
    if !fits || analysis.ty != AnalysisType::Normal || analysis.no_next_instruction || analysis.absolute_jump {
        return None;
    }
    if c.eip - phys > 15 || c.eip <= (phys & !0xFFF) + 0x1000 {
        return None;
    }
    Some(c.eip)
}

/// Analyse one instruction without reading past the end of its page. None = it would cross.
fn analyze_step_within_page(cpu: &mut CpuContext) -> Option<analysis::Analysis> {
    let limit = (cpu.eip & !0xFFF).wrapping_add(0x1000);
    let (analysis, fits) =
        crate::cpu_context::decode_within(limit, || analysis::analyze_step(cpu));
    if fits { Some(analysis) } else { None }
}

/// Whether an entry point in a page tail can ever start a compiled block: the instruction
/// there must lie wholly inside the page, and STI is cut off near the end in any case.
/// Registering one that cannot would leave the page permanently "not fully compiled" and
/// recompile it at every hotness threshold.
fn tail_entry_compilable(phys_address: u32, cs_offset: u32, state_flags: CachedStateFlags) -> bool {
    let mut cpu = CpuContext { eip: phys_address, prefixes: 0, cs_offset, state_flags };
    match analyze_step_within_page(&mut cpu) {
        Some(a) => a.ty != AnalysisType::STI,
        None => false,
    }
}

/// Byte offset of `end` from the page that holds `start`, in [1, 0x1000]. Equal to
/// `end & 0xFFF` except for a block/instruction ending exactly at the page end, where the
/// low bits alone would name the START of the same page.
pub fn page_offset_of_end(start: u32, end: u32) -> i32 { end.wrapping_sub(start & !0xFFF) as i32 }
// Direct known-successor cross-module chaining: after a direct jump leaves the
// current module, resolve the already-written runtime EIP through DISPATCH_META
// and tail-call the destination module instead of returning to cycle_internal.
// Gated at COMPILE time — toggle via set_jit_config(4) and clear the JIT cache.
static mut JIT_BLOCK_CHAINING: bool = false;
// RET/AbsoluteEip dynamic chaining: when the in-module AbsoluteEip
// re-dispatch misses, attempt a cross-module tail-call at the runtime eip instead of
// exiting to main_loop. Gated at COMPILE time — toggle via
// set_jit_config(12) and clear the JIT cache.
static mut JIT_RET_CHAINING: bool = false;
// Count CHAINED module entries in the V8-tier census (idx 20, default ON). Tier-2
// promotion itself is retired-instruction weighted; this switch is now diagnostics-only.
// It changes no emitted code, so switching needs no cache clear.
static mut JIT_CHAIN_TIER2_ACCOUNTING: bool = true;
// RET-target speculation (superblock lite): annotate the RET of a
// small module-local leaf with its call sites' return addresses and emit inline
// eip-compare + direct dispatcher re-entry, skipping the jit_find_cache_entry_in_page
// helper on the hot return path. Same-page CALL discovery already splices the callee's
// blocks into the caller's module (follow_jump), so no new SMC surface: the callee's
// page is already in the module's page set. set_jit_config(13); budget idx 14 caps the
// callee's total instruction count (leaf qualification).
static mut JIT_RET_SPECULATION: bool = false;
static mut JIT_RET_MEMO_INLINE: bool = false;
static mut JIT_INDIRECT_SITE_CACHE: bool = false;
static mut JIT_FWAIT_INLINE: bool = false;
static mut JIT_MULTI_ENTRY_LOOP_SAFETY: bool = false;
static mut JIT_SSE_SCALAR_INLINE: bool = false;
static mut JIT_X87_LEAN: bool = false;
static mut JIT_X87_TOP_LOCAL: bool = false;
static mut JIT_X87_RUNS: bool = false;
static mut JIT_CARRY8_INLINE: bool = false;
static mut JIT_SSE_CONVERT_INLINE: bool = false;
static mut JIT_PAGE_FALLTHROUGH: bool = false;
static mut JIT_FIST64_INLINE: bool = false;
#[no_mangle]
pub fn set_jit_fist64_inline(on: u32) { unsafe { JIT_FIST64_INLINE = on != 0 } }
#[no_mangle]
pub fn get_jit_fist64_inline() -> u32 { unsafe { JIT_FIST64_INLINE as u32 } }
pub fn fist64_inline_enabled() -> bool { unsafe { JIT_FIST64_INLINE } }
static mut JIT_FLAG_LOCALS_AUTO: bool = false;
static mut JIT_SMC_EXIT: bool = false;
static mut JIT_FLAG_CARRY_NEUTRAL: bool = false;
#[no_mangle]
pub fn set_jit_flag_carry_neutral(on: u32) { unsafe { JIT_FLAG_CARRY_NEUTRAL = on != 0 } }
#[no_mangle]
pub fn get_jit_flag_carry_neutral() -> u32 { unsafe { JIT_FLAG_CARRY_NEUTRAL as u32 } }
pub fn flag_carry_neutral_enabled() -> bool { unsafe { JIT_FLAG_CARRY_NEUTRAL } }
static mut JIT_COND_SKIP: bool = false;
#[no_mangle]
pub fn set_jit_cond_skip(on: u32) { unsafe { JIT_COND_SKIP = on != 0 } }
#[no_mangle]
pub fn get_jit_cond_skip() -> u32 { unsafe { JIT_COND_SKIP as u32 } }
pub fn cond_skip_enabled() -> bool { unsafe { JIT_COND_SKIP } }
static mut COND_SKIPS_COMPILED: u32 = 0;
static mut JIT_X87_ENTRY_STATE: bool = false;
#[no_mangle]
pub fn set_jit_x87_entry_state(on: u32) { unsafe { JIT_X87_ENTRY_STATE = on != 0 } }
#[no_mangle]
pub fn get_jit_x87_entry_state() -> u32 { unsafe { JIT_X87_ENTRY_STATE as u32 } }
pub fn x87_entry_state_enabled() -> bool { unsafe { JIT_X87_ENTRY_STATE } }
static mut JIT_PAGE_STRADDLE: bool = false;
#[no_mangle]
pub fn set_jit_page_straddle(on: u32) { unsafe { JIT_PAGE_STRADDLE = on != 0 } }
#[no_mangle]
pub fn get_jit_page_straddle() -> u32 { unsafe { JIT_PAGE_STRADDLE as u32 } }
pub fn page_straddle_enabled() -> bool { unsafe { JIT_PAGE_STRADDLE } }
static mut JIT_X87_CMP_LEAN: bool = false;
#[no_mangle]
pub fn set_jit_x87_cmp_lean(on: u32) { unsafe { JIT_X87_CMP_LEAN = on != 0 } }
#[no_mangle]
pub fn get_jit_x87_cmp_lean() -> u32 { unsafe { JIT_X87_CMP_LEAN as u32 } }
pub fn x87_cmp_lean_enabled() -> bool { unsafe { JIT_X87_CMP_LEAN } }
static mut JIT_GG_THROUGH_RUNS: bool = false;
#[no_mangle]
pub fn set_jit_gg_through_runs(on: u32) { unsafe { JIT_GG_THROUGH_RUNS = on != 0 } }
#[no_mangle]
pub fn get_jit_gg_through_runs() -> u32 { unsafe { JIT_GG_THROUGH_RUNS as u32 } }
pub fn gg_through_runs_enabled() -> bool { unsafe { JIT_GG_THROUGH_RUNS } }
static mut JIT_ADC_CF_ONLY: bool = false;
#[no_mangle]
pub fn set_jit_adc_cf_only(on: u32) { unsafe { JIT_ADC_CF_ONLY = on != 0 } }
#[no_mangle]
pub fn get_jit_adc_cf_only() -> u32 { unsafe { JIT_ADC_CF_ONLY as u32 } }
pub fn adc_cf_only_enabled() -> bool { unsafe { JIT_ADC_CF_ONLY } }
static mut JIT_INCDEC_CF_KEEP: bool = false;
#[no_mangle]
pub fn set_jit_incdec_cf_keep(on: u32) { unsafe { JIT_INCDEC_CF_KEEP = on != 0 } }
#[no_mangle]
pub fn get_jit_incdec_cf_keep() -> u32 { unsafe { JIT_INCDEC_CF_KEEP as u32 } }
pub fn incdec_cf_keep_enabled() -> bool { unsafe { JIT_INCDEC_CF_KEEP } }
static mut JIT_LOOP_EIP_LAZY: bool = false;
#[no_mangle]
pub fn set_jit_loop_eip_lazy(on: u32) { unsafe { JIT_LOOP_EIP_LAZY = on != 0 } }
#[no_mangle]
pub fn get_jit_loop_eip_lazy() -> u32 { unsafe { JIT_LOOP_EIP_LAZY as u32 } }
pub fn loop_eip_lazy_enabled() -> bool { unsafe { JIT_LOOP_EIP_LAZY } }
static mut JIT_FLAGS_FAULT_MAT: bool = false;
#[no_mangle]
pub fn set_jit_flags_fault_mat(on: u32) { unsafe { JIT_FLAGS_FAULT_MAT = on != 0 } }
#[no_mangle]
pub fn get_jit_flags_fault_mat() -> u32 { unsafe { JIT_FLAGS_FAULT_MAT as u32 } }
pub fn flags_fault_mat_enabled() -> bool { unsafe { JIT_FLAGS_FAULT_MAT } }
static mut FLAGS_FAULT_MAT_COMPILED: u32 = 0;
#[no_mangle]
pub fn jit_flags_fault_mat_compiled() -> u32 { unsafe { FLAGS_FAULT_MAT_COMPILED } }
static mut JIT_REG8_LEAN: bool = false;
#[no_mangle]
pub fn set_jit_reg8_lean(on: u32) { unsafe { JIT_REG8_LEAN = on != 0 } }
#[no_mangle]
pub fn get_jit_reg8_lean() -> u32 { unsafe { JIT_REG8_LEAN as u32 } }
pub fn reg8_lean_enabled() -> bool { unsafe { JIT_REG8_LEAN } }
static mut JIT_ADC8_CF_DIRECT: bool = false;
#[no_mangle]
pub fn set_jit_adc8_cf_direct(on: u32) { unsafe { JIT_ADC8_CF_DIRECT = on != 0 } }
#[no_mangle]
pub fn get_jit_adc8_cf_direct() -> u32 { unsafe { JIT_ADC8_CF_DIRECT as u32 } }
pub fn adc8_cf_direct_enabled() -> bool { unsafe { JIT_ADC8_CF_DIRECT } }
static mut JIT_PF_INLINE: bool = false;
#[no_mangle]
pub fn set_jit_pf_inline(on: u32) { unsafe { JIT_PF_INLINE = on != 0 } }
#[no_mangle]
pub fn get_jit_pf_inline() -> u32 { unsafe { JIT_PF_INLINE as u32 } }
pub fn pf_inline_enabled() -> bool { unsafe { JIT_PF_INLINE } }
static mut JIT_SSE_PACKED_INLINE: bool = false;
#[no_mangle]
pub fn set_jit_sse_packed_inline(on: u32) { unsafe { JIT_SSE_PACKED_INLINE = on != 0 } }
#[no_mangle]
pub fn get_jit_sse_packed_inline() -> u32 { unsafe { JIT_SSE_PACKED_INLINE as u32 } }
pub fn sse_packed_inline_enabled() -> bool { unsafe { JIT_SSE_PACKED_INLINE } }
static mut JIT_ALU16_INLINE: bool = false;
#[no_mangle]
pub fn set_jit_alu16_inline(on: u32) { unsafe { JIT_ALU16_INLINE = on != 0 } }
#[no_mangle]
pub fn get_jit_alu16_inline() -> u32 { unsafe { JIT_ALU16_INLINE as u32 } }
pub fn alu16_inline_enabled() -> bool { unsafe { JIT_ALU16_INLINE } }
static mut JIT_FLDCW_INLINE: bool = false;
#[no_mangle]
pub fn set_jit_fldcw_inline(on: u32) { unsafe { JIT_FLDCW_INLINE = on != 0 } }
#[no_mangle]
pub fn get_jit_fldcw_inline() -> u32 { unsafe { JIT_FLDCW_INLINE as u32 } }
pub fn fldcw_inline_enabled() -> bool { unsafe { JIT_FLDCW_INLINE } }
static mut JIT_MMX_INLINE: bool = false;
#[no_mangle]
pub fn set_jit_mmx_inline(on: u32) { unsafe { JIT_MMX_INLINE = on != 0 } }
#[no_mangle]
pub fn get_jit_mmx_inline() -> u32 { unsafe { JIT_MMX_INLINE as u32 } }
pub fn mmx_inline_enabled() -> bool { unsafe { JIT_MMX_INLINE } }
static mut JIT_MMX_LOGIC_INLINE: bool = false;
#[no_mangle]
pub fn set_jit_mmx_logic_inline(on: u32) { unsafe { JIT_MMX_LOGIC_INLINE = on != 0 } }
#[no_mangle]
pub fn get_jit_mmx_logic_inline() -> u32 { unsafe { JIT_MMX_LOGIC_INLINE as u32 } }
pub fn mmx_logic_inline_enabled() -> bool { unsafe { JIT_MMX_LOGIC_INLINE } }
static mut JIT_RMW_MISC_INLINE: bool = false;
#[no_mangle]
pub fn set_jit_rmw_misc_inline(on: u32) { unsafe { JIT_RMW_MISC_INLINE = on != 0 } }
#[no_mangle]
pub fn get_jit_rmw_misc_inline() -> u32 { unsafe { JIT_RMW_MISC_INLINE as u32 } }
pub fn rmw_misc_inline_enabled() -> bool { unsafe { JIT_RMW_MISC_INLINE } }
static mut JIT_OUT_DIRECT: bool = false;
#[no_mangle]
pub fn set_jit_out_direct(on: u32) { unsafe { JIT_OUT_DIRECT = on != 0 } }
#[no_mangle]
pub fn get_jit_out_direct() -> u32 { unsafe { JIT_OUT_DIRECT as u32 } }
pub fn out_direct_enabled() -> bool { unsafe { JIT_OUT_DIRECT && JIT_SMC_EXIT } }
static mut JIT_GG_MEMBER_INLINE_FALLBACK: bool = false;
#[no_mangle]
pub fn set_jit_gg_member_inline_fallback(on: u32) { unsafe { JIT_GG_MEMBER_INLINE_FALLBACK = on != 0 } }
#[no_mangle]
pub fn get_jit_gg_member_inline_fallback() -> u32 { unsafe { JIT_GG_MEMBER_INLINE_FALLBACK as u32 } }
pub fn gg_member_inline_fallback_enabled() -> bool { unsafe { JIT_GG_MEMBER_INLINE_FALLBACK } }
static mut JIT_CVTTPS2PI_INLINE: bool = false;
#[no_mangle]
pub fn set_jit_cvttps2pi_inline(on: u32) { unsafe { JIT_CVTTPS2PI_INLINE = on != 0 } }
#[no_mangle]
pub fn get_jit_cvttps2pi_inline() -> u32 { unsafe { JIT_CVTTPS2PI_INLINE as u32 } }
pub fn cvttps2pi_inline_enabled() -> bool { unsafe { JIT_CVTTPS2PI_INLINE } }
static mut JIT_FRNDINT_INLINE: bool = false;
#[no_mangle]
pub fn set_jit_frndint_inline(on: u32) { unsafe { JIT_FRNDINT_INLINE = on != 0 } }
#[no_mangle]
pub fn get_jit_frndint_inline() -> u32 { unsafe { JIT_FRNDINT_INLINE as u32 } }
pub fn frndint_inline_enabled() -> bool { unsafe { JIT_FRNDINT_INLINE } }
static mut JIT_IDIV_INLINE: bool = false;
#[no_mangle]
pub fn set_jit_idiv_inline(on: u32) { unsafe { JIT_IDIV_INLINE = on != 0 } }
#[no_mangle]
pub fn get_jit_idiv_inline() -> u32 { unsafe { JIT_IDIV_INLINE as u32 } }
pub fn idiv_inline_enabled() -> bool { unsafe { JIT_IDIV_INLINE } }
static mut JIT_FLD80_INLINE: bool = false;
#[no_mangle]
pub fn set_jit_fld80_inline(on: u32) { unsafe { JIT_FLD80_INLINE = on != 0 } }
#[no_mangle]
pub fn get_jit_fld80_inline() -> u32 { unsafe { JIT_FLD80_INLINE as u32 } }
pub fn fld80_inline_enabled() -> bool { unsafe { JIT_FLD80_INLINE } }
static mut JIT_SMC_EXIT_LOCAL: bool = false;
#[no_mangle]
pub fn set_jit_smc_exit_local(on: u32) { unsafe { JIT_SMC_EXIT_LOCAL = on != 0 } }
#[no_mangle]
pub fn get_jit_smc_exit_local() -> u32 { unsafe { JIT_SMC_EXIT_LOCAL as u32 } }
pub fn next_overwrites_all_but_cf(ctx: &JitContext) -> bool {
    let addr = ctx.cpu.eip;
    if addr > ctx.block_last_instruction || !ctx.cpu.state_flags.is_32() {
        return false;
    }
    let mut a = addr;
    if read_jit_u8(a) == 0x66 {
        a += 1;
    }
    match read_jit_u8(a) {
        0x40..=0x4F => true,
        0xFE | 0xFF => {
            let modrm = read_jit_u8(a + 1);
            modrm >= 0xC0 && (modrm >> 3) & 7 <= 1
        },
        _ => false,
    }
}
static mut STRADDLES_COMPILED: u32 = 0;
#[no_mangle]
pub fn jit_straddles_compiled() -> u32 { unsafe { STRADDLES_COMPILED } }
pub fn block_is_straddle(block: &BasicBlock) -> bool {
    Page::page_of(block.end_addr - 1) != Page::page_of(block.addr)
}
static mut X87_ENTRY_FACTS: Vec<(u32, bool, bool, bool)> = Vec::new();
static mut X87_ENTRY_IN: Option<HashMap<u32, (bool, bool)>> = None;
static mut X87_ENTRY_KNOWN: u32 = 0;
#[no_mangle]
pub fn jit_x87_entry_known_blocks() -> u32 { unsafe { X87_ENTRY_KNOWN } }
#[allow(static_mut_refs)]
fn x87_entry_in(addr: u32) -> (bool, bool) {
    if codegen_dry_run() {
        return (false, false);
    }
    unsafe {
        match &X87_ENTRY_IN {
            Some(m) => m.get(&addr).copied().unwrap_or((false, false)),
            None => (false, false),
        }
    }
}
#[allow(static_mut_refs)]
fn x87_entry_compute(basic_blocks: &HashMap<u32, BasicBlock>, entries: &HashSet<u32>) {
    let facts: HashMap<u32, (bool, bool, bool)> = unsafe {
        std::mem::take(&mut X87_ENTRY_FACTS)
            .into_iter()
            .map(|(a, cr0, kept, dirty)| (a, (cr0, kept, dirty)))
            .collect()
    };
    let mut preds: HashMap<u32, Vec<u32>> = HashMap::new();
    for b in basic_blocks.values() {
        let succs: Vec<u32> = match b.ty {
            BasicBlockType::Normal { next_block_addr, .. } => next_block_addr.into_iter().collect(),
            BasicBlockType::ConditionalJump {
                next_block_addr,
                next_block_branch_taken_addr,
                ..
            } => next_block_addr.into_iter().chain(next_block_branch_taken_addr).collect(),
            BasicBlockType::AbsoluteEip | BasicBlockType::Exit => Vec::new(),
        };
        for t in succs {
            preds.entry(t).or_default().push(b.addr);
        }
    }
    let mut state: HashMap<u32, (bool, bool)> = HashMap::new();
    for b in basic_blocks.values() {
        let known = !b.is_entry_block && !entries.contains(&b.addr) && preds.contains_key(&b.addr);
        state.insert(b.addr, (known, known));
    }
    let out = |state: &HashMap<u32, (bool, bool)>, p: u32| -> (bool, bool) {
        let (cr0_in, dirty_in) = state.get(&p).copied().unwrap_or((false, false));
        match facts.get(&p) {
            Some(&(cr0, kept, dirty)) => (cr0 || cr0_in && kept, dirty || dirty_in),
            None => (false, false),
        }
    };
    loop {
        let mut changed = false;
        let addrs: Vec<u32> = state.keys().copied().collect();
        for a in addrs {
            let (cr0_in, dirty_in) = state[&a];
            if !cr0_in && !dirty_in {
                continue;
            }
            let mut cr0 = cr0_in;
            let mut dirty = dirty_in;
            for &p in &preds[&a] {
                let (pc, pd) = out(&state, p);
                cr0 &= pc;
                dirty &= pd;
            }
            if (cr0, dirty) != (cr0_in, dirty_in) {
                state.insert(a, (cr0, dirty));
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    state.retain(|_, v| v.0 || v.1);
    unsafe {
        X87_ENTRY_KNOWN = X87_ENTRY_KNOWN.saturating_add(state.len() as u32);
        X87_ENTRY_IN = Some(state);
    }
}
#[no_mangle]
pub fn jit_cond_skips_compiled() -> u32 { unsafe { COND_SKIPS_COMPILED } }
static mut SMC_EXIT_PENDING: u8 = 0;
static mut SMC_EXITS: u64 = 0;
static mut SMC_PENDING_SET: u32 = 0;
#[no_mangle]
pub fn jit_smc_exits() -> u32 { unsafe { SMC_EXITS as u32 } }
#[no_mangle]
pub fn jit_smc_pending_set() -> u32 { unsafe { SMC_PENDING_SET } }
pub fn smc_exits_addr() -> u32 { std::ptr::addr_of!(SMC_EXITS) as u32 }
#[no_mangle]
pub fn set_jit_smc_exit(on: u32) { unsafe { JIT_SMC_EXIT = on != 0 } }
#[no_mangle]
pub fn get_jit_smc_exit() -> u32 { unsafe { JIT_SMC_EXIT as u32 } }
pub fn smc_exit_enabled() -> bool { unsafe { JIT_SMC_EXIT } }
pub fn smc_exit_pending_addr() -> u32 { std::ptr::addr_of!(SMC_EXIT_PENDING) as u32 }
#[no_mangle]
pub fn set_jit_flag_locals_auto(on: u32) { unsafe { JIT_FLAG_LOCALS_AUTO = on != 0 } }
#[no_mangle]
pub fn get_jit_flag_locals_auto() -> u32 { unsafe { JIT_FLAG_LOCALS_AUTO as u32 } }
pub fn flag_locals_auto_enabled() -> bool { unsafe { JIT_FLAG_LOCALS_AUTO } }
#[no_mangle]
pub fn set_jit_page_fallthrough(on: u32) { unsafe { JIT_PAGE_FALLTHROUGH = on != 0 } }
#[no_mangle]
pub fn get_jit_page_fallthrough() -> u32 { unsafe { JIT_PAGE_FALLTHROUGH as u32 } }
pub fn page_fallthrough_enabled() -> bool { unsafe { JIT_PAGE_FALLTHROUGH } }
#[no_mangle]
pub fn set_jit_sse_convert_inline(on: u32) { unsafe { JIT_SSE_CONVERT_INLINE = on != 0 } }
#[no_mangle]
pub fn get_jit_sse_convert_inline() -> u32 { unsafe { JIT_SSE_CONVERT_INLINE as u32 } }
pub fn sse_convert_inline_enabled() -> bool { unsafe { JIT_SSE_CONVERT_INLINE } }
#[no_mangle]
pub fn set_jit_carry8_inline(on: u32) { unsafe { JIT_CARRY8_INLINE = on != 0 } }
#[no_mangle]
pub fn get_jit_carry8_inline() -> u32 { unsafe { JIT_CARRY8_INLINE as u32 } }
pub fn carry8_inline_enabled() -> bool { unsafe { JIT_CARRY8_INLINE } }
#[no_mangle]
pub fn set_jit_x87_runs(on: u32) { unsafe { JIT_X87_RUNS = on != 0 } }
#[no_mangle]
pub fn get_jit_x87_runs() -> u32 { unsafe { JIT_X87_RUNS as u32 } }
static mut X87_RUNS_COMPILED: u32 = 0;
#[no_mangle]
pub fn jit_x87_runs_compiled() -> u32 { unsafe { X87_RUNS_COMPILED } }
pub fn x87_runs_note_compiled() {
    if !codegen_dry_run() {
        unsafe { X87_RUNS_COMPILED = X87_RUNS_COMPILED.saturating_add(1) }
    }
}
static mut JIT_X87_RUN_TAIL: bool = false;
#[no_mangle]
pub fn set_jit_x87_run_tail(on: u32) { unsafe { JIT_X87_RUN_TAIL = on != 0 } }
#[no_mangle]
pub fn get_jit_x87_run_tail() -> u32 { unsafe { JIT_X87_RUN_TAIL as u32 } }
pub fn x87_run_tail_enabled() -> bool { unsafe { JIT_X87_RUN_TAIL } }
static mut JIT_X87_RUN_GUARD_SHARE: bool = false;
#[no_mangle]
pub fn set_jit_x87_run_guard_share(on: u32) { unsafe { JIT_X87_RUN_GUARD_SHARE = on != 0 } }
#[no_mangle]
pub fn get_jit_x87_run_guard_share() -> u32 { unsafe { JIT_X87_RUN_GUARD_SHARE as u32 } }
pub fn x87_run_guard_share_enabled() -> bool { unsafe { JIT_X87_RUN_GUARD_SHARE } }
pub fn x87_runs_enabled() -> bool {
    unsafe {
        JIT_X87_RUNS
            && !JIT_X87_TOP_LOCAL
            && !JIT_X87_LOCALS
            && JIT_READ_TLB_CACHE_MODE == 0
            && crate::cpu::perm_map::get_perm_map_reads() == 0
            && crate::softfloat::is_fpu_relaxed()
    }
}
#[no_mangle]
pub fn set_jit_x87_top_local(on: u32) { unsafe { JIT_X87_TOP_LOCAL = on != 0 } }
#[no_mangle]
pub fn get_jit_x87_top_local() -> u32 { unsafe { JIT_X87_TOP_LOCAL as u32 } }
#[no_mangle]
pub fn set_jit_x87_lean(on: u32) { unsafe { JIT_X87_LEAN = on != 0 } }
#[no_mangle]
pub fn get_jit_x87_lean() -> u32 { unsafe { JIT_X87_LEAN as u32 } }
pub fn x87_lean_enabled() -> bool { unsafe { JIT_X87_LEAN } }
#[no_mangle]
pub fn set_jit_sse_scalar_inline(on: u32) { unsafe { JIT_SSE_SCALAR_INLINE = on != 0 } }
#[no_mangle]
pub fn get_jit_sse_scalar_inline() -> u32 { unsafe { JIT_SSE_SCALAR_INLINE as u32 } }
pub fn sse_scalar_inline_enabled() -> bool { unsafe { JIT_SSE_SCALAR_INLINE } }
#[no_mangle]
pub fn set_jit_multi_entry_loop_safety(on: u32) { unsafe { JIT_MULTI_ENTRY_LOOP_SAFETY = on != 0 } }
#[no_mangle]
pub fn get_jit_multi_entry_loop_safety() -> u32 { unsafe { JIT_MULTI_ENTRY_LOOP_SAFETY as u32 } }
#[no_mangle]
pub fn set_jit_fwait_inline(on: u32) { unsafe { JIT_FWAIT_INLINE = on != 0 } }
#[no_mangle]
pub fn get_jit_fwait_inline() -> u32 { unsafe { JIT_FWAIT_INLINE as u32 } }
pub fn fwait_inline_enabled() -> bool { unsafe { JIT_FWAIT_INLINE } }
#[no_mangle]
pub fn set_jit_ret_memo_inline(on: u32) { unsafe { JIT_RET_MEMO_INLINE = on != 0 } }
#[no_mangle]
pub fn get_jit_ret_memo_inline() -> u32 { unsafe { JIT_RET_MEMO_INLINE as u32 } }

#[no_mangle]
pub fn set_jit_indirect_site_cache(on: u32) { unsafe { JIT_INDIRECT_SITE_CACHE = on != 0 } }
#[no_mangle]
pub fn get_jit_indirect_site_cache() -> u32 { unsafe { JIT_INDIRECT_SITE_CACHE as u32 } }
static mut JIT_RET_SPEC_MAX_INSTR: u32 = 24;
const RET_SPEC_MAX_CANDIDATES: usize = 4;

// B1b: direct-mapped memo in front of the dynamic-chaining tlb_code walk
// (measured 1.5% self + part of the 7% indirect-jump bucket, NFSU in-race).
// Entries are (virt eip, state_flags, packed target, epoch); packed < 0 = empty.
// The cache holds MODULE-LIFETIME data (a packed wasm-table slot + dispatcher state),
// so every event that could invalidate a dispatch target the stock per-dispatch
// re-validation would have caught MUST bump RET_CACHE_EPOCH (O(1) invalidate-all;
// entries stamped with an older epoch miss on probe). Bump sites:
//   - free_wasm_table_index — the ONLY place a wasm-table slot is nulled
//     (jit_clear_func). NOT free_wasm_module: codegen_finalize_finished's
//     module-overwrite path (INVALIDATE_MODULE_UNUSED_AFTER_OVERWRITE) frees the
//     replaced module's index WITHOUT going through free_wasm_module — missing this
//     bump causes a null-function crash (Mechanism 0).
//   - clear_tlb_code, when it actually drops a Code entry — the stock resolver
//     re-derived liveness from tlb_code on every dispatch; after an eviction/remap
//     a memo hit would dispatch a stale-but-live module the resolver would have
//     rejected (Mechanism 1: wrong-code execution, not a trap).
// Fastmem-tracked units (generation != 0) are never cached — their per-dispatch
// generation check cannot be memoized. No per-thread state: entries are eip-keyed,
// and the budget/in_hlt guard still runs before every probe.
// Capacity is the ALLOCATED ceiling; the live size is RET_CACHE_MASK + 1 (set_jit_config
// idx 25, log2). A runtime knob rather than a const because the two candidate answers here
// ("the memo is too small for a vtable-heavy working set" vs "the memo is fine and the cost
// is the helper call itself") are only separable by an A/B inside ONE scene — a fresh boot
// changes the guest's own call mix. Not a codegen input: no emitted byte depends on it, so
// it stays out of jit_codegen_fingerprint and needs only an epoch bump to take effect.
// 1 << 9 = the live default, not a ceiling to grow into: the array is emitted whole into
// the wasm data section, so a 16 K ceiling cost 252 KB of shipped module (10%) for a knob
// whose own measurement said there was nothing to win — the memo hits 98.9% at 512 and
// conflict misses are 1%. Raise this deliberately if a title is ever shown to thrash it.
const RET_CACHE_CAPACITY: usize = 1 << 9;

/// One memo entry, 16 bytes so four share a cache line. The epoch is u32 rather than the
/// u64 counter it mirrors: on wasm32 a 64-bit compare is two operations on the single
/// hottest branch in the JIT, and this probe runs ~20M times a second. Wrap is made
/// impossible rather than argued about — `ret_cache_invalidate_all` wipes the array when
/// the counter reaches 0 again, so a 2^32-old entry can never alias a current one.
#[derive(Clone, Copy)]
#[repr(C)]
struct RetMemo {
    eip: u32,
    flags: u32,
    packed: i32,
    epoch: u32,
}
static mut RET_CACHE: [RetMemo; RET_CACHE_CAPACITY] =
    [RetMemo { eip: 0, flags: 0, packed: -1, epoch: 0 }; RET_CACHE_CAPACITY];
// One most recent cross-module target per indirect instruction. This bounded,
// tagged table keeps storage independent of compiled-module and AOT lifetimes.
// Site collisions only evict predictions. Destination validity is the same as
// for RET_CACHE, including its handling of code-TLB eviction and table reuse.
const INDIRECT_SITE_CAPACITY: usize = 4096;

#[derive(Clone, Copy)]
#[repr(C)]
struct IndirectSiteEntry {
    site_and_flags: u64,
    eip: u32,
    epoch: u32,
    packed: i32,
}

static mut INDIRECT_SITE_CACHE: [IndirectSiteEntry; INDIRECT_SITE_CAPACITY] =
    [IndirectSiteEntry { site_and_flags: 0, eip: 0, epoch: 0, packed: 0 }; INDIRECT_SITE_CAPACITY];

#[derive(Clone, Copy)]
struct IndirectSiteProbe {
    address: u32,
    tag: i64,
}

impl IndirectSiteProbe {
    fn new(physical_site: u32, state_flags: CachedStateFlags) -> Self {
        let index = (physical_site ^ (physical_site >> 12) ^ (physical_site >> 24)) as usize
            & (INDIRECT_SITE_CAPACITY - 1);
        Self {
            address: std::ptr::addr_of!(INDIRECT_SITE_CACHE) as u32
                + (index * std::mem::size_of::<IndirectSiteEntry>()) as u32,
            tag: ((physical_site as u64) << 32 | state_flags.to_u32() as u64) as i64,
        }
    }

    fn gen_fill(self, builder: &mut WasmBuilder, packed: &WasmLocal) {
        builder.const_i32(self.address as i32);
        builder.const_i64(self.tag);
        builder.store_aligned_i64(0);
        builder.const_i32(self.address as i32);
        codegen::gen_get_eip(builder);
        builder.store_aligned_i32(8);
        builder.const_i32(self.address as i32);
        builder.load_fixed_i32(std::ptr::addr_of!(RET_CACHE_EPOCH) as u32);
        builder.store_aligned_i32(12);
        builder.const_i32(self.address as i32);
        builder.get_local(packed);
        builder.store_aligned_i32(16);
    }
}

static mut RET_CACHE_MASK: usize = 512 - 1;
// Index derivation (set_jit_config idx 26): 0 = stock `virt >> 2`, which uses only bits
// 2..2+log2(size) — inside one 4 KiB page that is fine, but indirect targets scattered over
// many pages alias on their page offset alone. 1 folds the page number in.
static mut RET_CACHE_HASH_MIX: bool = false;

#[inline]
unsafe fn ret_cache_index(virt_address: u32) -> usize {
    if RET_CACHE_HASH_MIX {
        let v = virt_address ^ (virt_address >> 12) ^ (virt_address >> 20);
        (v >> 2) as usize & RET_CACHE_MASK
    }
    else {
        (virt_address >> 2) as usize & RET_CACHE_MASK
    }
}
// Starts at 1 so zero-initialized entries can never match before their first fill.
static mut RET_CACHE_EPOCH: u32 = 1;

pub fn ret_cache_invalidate_all() {
    unsafe {
        RET_CACHE_EPOCH = RET_CACHE_EPOCH.wrapping_add(1);
        if RET_CACHE_EPOCH == 0 {
            // Wrapped: the only way a live entry could carry a current-looking epoch is if
            // it survived exactly 2^32 invalidations. Wipe instead of reasoning about it.
            #[allow(static_mut_refs)]
            for e in RET_CACHE.iter_mut() {
                e.packed = -1;
            }
            std::ptr::write_bytes(std::ptr::addr_of_mut!(INDIRECT_SITE_CACHE), 0, 1);
            RET_CACHE_EPOCH = 1;
        }
    }
}

// Count of double-frees the release-safe guard in free_wasm_table_index absorbed.
// Nonzero means a free-discipline bug survives somewhere — investigate, don't shrug.
static mut WASM_TABLE_INDEX_DOUBLE_FREE_SKIPPED: u32 = 0;

#[no_mangle]
pub fn jit_get_double_free_skipped() -> u32 { unsafe { WASM_TABLE_INDEX_DOUBLE_FREE_SKIPPED } }

// ── Wrong-entry dispatch detector (diagnostic; House/BoD garbage-register hunt) ──
// Every dispatch resolved through DISPATCH_META is re-verified against ctx.pages —
// the authoritative publication record. A mismatch is a STALE/WRONG dispatch (the
// silent wrong-entry class: the guest enters a valid-looking block with another call
// site's registers). Mismatches are counted, their details latched, and the dispatch
// REFUSED (interpreter/main-loop takes over) — so if this class is the crash, the
// detector build both proves it (counter > 0) and survives.
static mut WRONG_ENTRY_DIRECT: u32 = 0;
static mut WRONG_ENTRY_CHAIN: u32 = 0;
static mut RET_MEMO_MISMATCH: u32 = 0;
// Stale memo hits split by whether the cached slot still names a LIVE module
// (primary or hidden in ctx.pages). live = benign overwrite staleness (same guest
// bytes, older module); dead/recycled = genuine wrong-code dispatch.
static mut RET_MEMO_STALE_LIVE: u32 = 0;
static mut RET_MEMO_STALE_DEAD: u32 = 0;
// Wrong-entry detector mode (set_jit_config idx 24):
// 0 = OFF (no verification — production default; the verify costs a lock + entry-list
//     find per module entry), 1 = passive (verify + count, dispatch anyway),
// 2 = refuse (verify + count, mismatches fall back to the interpreter/verified path).
static mut WRONG_ENTRY_REFUSE: u32 = 0;
// Ring of the first N mismatches, 4 u32 each:
// [eip, phys, dispatched idx<<16|state, expected idx<<16|state] for wrong-entry records;
// [eip, cached packed, fresh packed, 2 (tag)] for memo-mismatch records.
const WRONG_ENTRY_RING_CAP: usize = 32;
static mut WRONG_ENTRY_RING: [[u32; 4]; WRONG_ENTRY_RING_CAP] = [[0; 4]; WRONG_ENTRY_RING_CAP];
static mut WRONG_ENTRY_RING_LEN: u32 = 0;
// eip, phys, dispatched idx<<16|state, expected idx<<16|state
static mut WRONG_ENTRY_LAST: [u32; 4] = [0; 4];

fn wrong_entry_ring_push(rec: [u32; 4]) {
    unsafe {
        let len = WRONG_ENTRY_RING_LEN as usize;
        if len < WRONG_ENTRY_RING_CAP {
            WRONG_ENTRY_RING[len] = rec;
            WRONG_ENTRY_RING_LEN += 1;
        }
    }
}

/// Read ring record field: i = record index, f = field 0..3. 0 when out of range.
#[no_mangle]
pub fn jit_get_wrong_entry_ring(i: u32, f: u32) -> u32 {
    unsafe {
        if (i as usize) < WRONG_ENTRY_RING_LEN as usize && f < 4 {
            WRONG_ENTRY_RING[i as usize][f as usize]
        }
        else {
            0
        }
    }
}
#[no_mangle]
pub fn jit_get_wrong_entry_ring_len() -> u32 { unsafe { WRONG_ENTRY_RING_LEN } }

/// Static layout probes: where the JIT's big statics live in linear memory, to check
/// adjacency against externally-writable buffers (D3D9_ARENA & co).
#[no_mangle]
pub fn jit_get_dispatch_slabs_ptr() -> u32 {
    unsafe { std::ptr::addr_of!(DISPATCH_SLABS) as u32 }
}
#[no_mangle]
pub fn jit_get_dispatch_slabs_len() -> u32 { (DISPATCH_SLAB_COUNT * 0x1000 * 2) as u32 }
#[no_mangle]
pub fn jit_get_dispatch_meta_ptr() -> u32 {
    unsafe { std::ptr::addr_of!(DISPATCH_META) as u32 }
}

/// Raw meta word for a virt page (diagnostic readback), split into two u32 halves.
#[no_mangle]
pub fn jit_debug_meta_lo(vpage: u32) -> u32 { dispatch_meta_get(vpage) as u32 }
#[no_mangle]
pub fn jit_debug_meta_hi(vpage: u32) -> u32 { (dispatch_meta_get(vpage) >> 32) as u32 }
/// Raw slab cell for a virt page's slab at byte-offset `off` (diagnostic readback).
#[no_mangle]
pub fn jit_debug_slab_cell(vpage: u32, off: u32) -> u32 {
    let meta = dispatch_meta_get(vpage);
    if meta == 0 {
        return 0xFFFF_FFFF;
    }
    let slab = (meta as u16) as usize;
    if slab == 0 || slab >= DISPATCH_SLAB_COUNT || off >= 0x1000 {
        return 0xFFFF_FFFF;
    }
    unsafe { DISPATCH_SLABS[slab * 0x1000 + off as usize] as u32 }
}

#[no_mangle]
pub fn jit_get_wrong_entry_direct() -> u32 { unsafe { WRONG_ENTRY_DIRECT } }
#[no_mangle]
pub fn jit_get_wrong_entry_chain() -> u32 { unsafe { WRONG_ENTRY_CHAIN } }
#[no_mangle]
pub fn jit_get_ret_memo_mismatch() -> u32 { unsafe { RET_MEMO_MISMATCH } }
#[no_mangle]
pub fn jit_get_wrong_entry_info(i: u32) -> u32 {
    unsafe { (&*std::ptr::addr_of!(WRONG_ENTRY_LAST)).get(i as usize).copied().unwrap_or(0) }
}
#[no_mangle]
pub fn jit_get_ret_memo_stale_live() -> u32 { unsafe { RET_MEMO_STALE_LIVE } }
#[no_mangle]
pub fn jit_get_ret_memo_stale_dead() -> u32 { unsafe { RET_MEMO_STALE_DEAD } }

// Free-time meta audit: DISPATCH_META entries still referencing a slot at the moment
// it is freed, split by why the TLB sweep missed them. Any nonzero count means a virt
// page keeps dispatching into the freed (soon-recycled) slot.
static mut STALE_META_AT_FREE: u32 = 0;
static mut STALE_META_TLB_LIVE: u32 = 0; // tlb_data != 0 yet sweep missed it (?!)
static mut STALE_META_TLB_DEAD: u32 = 0; // tlb_data == 0 — meta survived an eviction path

#[no_mangle]
pub fn jit_get_stale_meta_at_free() -> u32 { unsafe { STALE_META_AT_FREE } }
#[no_mangle]
pub fn jit_get_stale_meta_tlb_live() -> u32 { unsafe { STALE_META_TLB_LIVE } }
#[no_mangle]
pub fn jit_get_stale_meta_tlb_dead() -> u32 { unsafe { STALE_META_TLB_DEAD } }

fn wrong_entry_refuse() -> bool { unsafe { WRONG_ENTRY_REFUSE >= 2 } }

pub fn wrong_entry_verify_enabled() -> bool { unsafe { WRONG_ENTRY_REFUSE != 0 } }

#[no_mangle]
pub fn jit_wrong_entry_refuse_enabled() -> bool { wrong_entry_refuse() }

/// Verify a meta-resolved dispatch target against ctx.pages. Returns true when they
/// agree (dispatch may proceed). `virt` is only for the latched diagnostic record.
pub fn jit_verify_dispatch_entry(
    phys_addr: u32,
    state_flags: CachedStateFlags,
    wasm_table_index: u16,
    initial_state: u16,
    virt: u32,
    chain: bool,
) -> bool {
    let entry = jit_find_cache_entry(phys_addr, state_flags);
    if entry.wasm_table_index.to_u16() == wasm_table_index && entry.initial_state == initial_state
    {
        return true;
    }
    unsafe {
        if chain {
            WRONG_ENTRY_CHAIN += 1;
        }
        else {
            WRONG_ENTRY_DIRECT += 1;
        }
        WRONG_ENTRY_LAST = [
            virt,
            phys_addr,
            (wasm_table_index as u32) << 16 | initial_state as u32,
            (entry.wasm_table_index.to_u16() as u32) << 16 | entry.initial_state as u32,
        ];
        wrong_entry_ring_push(WRONG_ENTRY_LAST);
        // Capture the two disagreeing sources: the published SLAB for the virt page
        // (tag 4) and ctx.pages' entry list for the phys page (tag 5) — first pairs
        // of each, packed offset<<16|state.
        let meta = dispatch_meta_get(virt >> 12);
        if meta != 0 {
            let slab = (meta as u16) as usize;
            let mut pairs = [0u32; 2];
            let mut n = 0;
            for off in 0..0x1000usize {
                let st = unsafe { DISPATCH_SLABS[slab * 0x1000 + off] };
                // Cells hold state + 1, so 0 — not u16::MAX — is the miss sentinel
                // (see dispatch_state_lookup), and the reported state must be decoded
                // back so it is comparable with the tag-5 record below.
                if st != 0 {
                    if n < 2 {
                        pairs[n] = (off as u32) << 16 | (st - 1) as u32;
                    }
                    n += 1;
                }
            }
            wrong_entry_ring_push([virt & !0xFFF | (n as u32 & 0xFFF), pairs[0], pairs[1], 4]);
            // Is this slab SHARED? Scan every meta for the same slab id — sharing means
            // a slab id was handed out twice (double free / free-stack corruption) and
            // pages overwrite each other's dispatch tables.
            let mut share = 0u32;
            let mut others = [0u32; 2];
            for p in 0..(1usize << 20) {
                let m = unsafe { DISPATCH_META[p] };
                if m != 0 && (m as u16) as usize == slab {
                    if (p as u32) != virt >> 12 && (share as usize) < 2 {
                        others[share as usize] = (p as u32) << 12;
                    }
                    share += 1;
                }
            }
            wrong_entry_ring_push([slab as u32 | share << 16, others[0], others[1], 6]);
        }
        {
            let ctx = get_jit_state();
            if let Some(info) = ctx.pages.get(&Page::page_of(phys_addr)) {
                let l = &info.entry_points;
                let pk = |i: usize| {
                    l.get(i)
                        .map_or(0, |&(o, s)| (o as u32) << 16 | s as u32)
                };
                wrong_entry_ring_push([
                    phys_addr & !0xFFF | (l.len() as u32 & 0xFFF),
                    pk(0),
                    pk(1),
                    5,
                ]);
            }
        }
    }
    dbg_log!(
        "WRONG-ENTRY {} eip={:x} phys={:x} dispatched={}:{} expected={}:{}",
        if chain { "chain" } else { "direct" },
        virt,
        phys_addr,
        wasm_table_index,
        initial_state,
        entry.wasm_table_index.to_u16(),
        entry.initial_state,
    );
    false
}

// B3 hotness tiering: generated modules credit their RETIRED guest instructions at
// module exits and before cross-module tail calls. This fixes the structural bias of
// entry-count tiering: a long, tight physics loop is hot even if it enters its module
// once, while fragmented/vtable-heavy code no longer wins merely by dispatching often.
// Crossing the threshold queues a promotion for the next cycle_internal safe point.
// Threshold 0 disables (set_jit_config idx 15).
// Experimental and opt-in.  The retired-instruction policy and bounded replacement
// set are safe to exercise, but the expanded modules regressed the representative
// mixed RE workload in a fresh-load host-timed A/B.  Shipping therefore keeps the
// threshold at zero until a policy/budget wins on representative games.
static mut JIT_TIER2_THRESHOLD: u32 = 0;
static mut JIT_TIER2_RET_SPEC_MAX_INSTR: u32 = 96;
// Runtime-tunable (set_jit_config idx 17) so the tier-2 module-size budget can be
// A/B'd in-race without a rebuild; 8 was never tuned. Raising it grows only PROMOTED
// modules (cold code keeps the global MAX_PAGES), so the V8 large-function OOM risk
// that forbids raising the global cap doesn't apply at moderate values.
static mut TIER2_MAX_PAGES: u32 = 8;
const TIER2_PAGE_SET_CAP: usize = 256;
const TIER2_CANDIDATE_SET_CAP: usize = 1024;
const TIER2_REPLACE_HITS: u8 = 8;
static mut MODULE_RETIRED_COUNTS: [u64; 0x10000] = [0; 0x10000];
static mut MODULE_RETIRED_TOTALS: [u64; 0x10000] = [0; 0x10000];
// Monotonic instance-lifetime denominator for the V8 tier census. Per-slot totals must
// reset on recycling, but this one deliberately does not: work retired by a module that
// is promoted, invalidated, or evicted is reported as unobserved rather than disappearing.
static mut TIER2_RETIRED_TOTAL: u64 = 0;
// Number of threshold quanta represented by a queued promotion. A single long-running
// activation can retire many quanta before it exits, and deserves equivalent admission
// weight without enqueueing the same table slot repeatedly.
static mut MODULE_PROMOTION_CREDITS: [u8; 0x10000] = [0; 0x10000];

// Per-module entry count for the SLOT'S CURRENT LIFE (reset when the index is freed).
// It weights a per-slot V8 tier sample (dbg.jitTierStats) by execution, turning "how many
// modules are in baseline" into "what share of EXECUTION never reaches the optimizing
// tier". Reset-on-free lets the sampler detect slot recycling: a negative delta means a
// different module.
static mut MODULE_ENTRY_TOTALS: [u32; 0x10000] = [0; 0x10000];

#[no_mangle]
pub fn jit_get_module_entry_total(wasm_table_index: u32) -> u32 {
    unsafe { MODULE_ENTRY_TOTALS[(wasm_table_index & 0xFFFF) as usize] }
}

/// Retired guest instructions for the slot's current life. f64 is exact for every
/// realistic session total and crosses the wasm boundary without BigInt plumbing.
#[no_mangle]
pub fn jit_get_module_retired_total(wasm_table_index: u32) -> f64 {
    unsafe { MODULE_RETIRED_TOTALS[(wasm_table_index & 0xFFFF) as usize] as f64 }
}

#[no_mangle]
pub fn jit_get_tier2_retired_total() -> f64 {
    unsafe { TIER2_RETIRED_TOTAL as f64 }
}

// Tier-2 observability (read via dbg.tier2Stats()): without these there is no way to
// tell "promotions landed" apart from "promotions starved by the page-set cap" — the
// exact ambiguity that made the in-race B3 A/B unreadable (threshold changes showed
// zero FPS delta because the cap, not the threshold, was the limiter candidate).
static mut TIER2_PROMOTIONS: u32 = 0;
static mut TIER2_BLOCKED_BY_CAP: u32 = 0;
static mut TIER2_EVICTIONS: u32 = 0;

#[no_mangle]
pub fn jit_get_tier2_page_count() -> u32 {
    get_jit_state().tier2_pages.len() as u32
}
#[no_mangle]
pub fn jit_get_tier2_promotions() -> u32 {
    unsafe { TIER2_PROMOTIONS }
}
#[no_mangle]
pub fn jit_get_tier2_blocked_by_cap() -> u32 {
    unsafe { TIER2_BLOCKED_BY_CAP }
}
#[no_mangle]
pub fn jit_get_tier2_evictions() -> u32 {
    unsafe { TIER2_EVICTIONS }
}
/// Distinct probationary pages deferred by the active-set admission policy (see
/// `tier2_blocked_pages`). Read against the deferral count: distinct << count means a few
/// candidates are accumulating replacement evidence, while distinct ~ count means the
/// hot set is broadly wider than TIER2_PAGE_SET_CAP.
#[no_mangle]
pub fn jit_get_tier2_blocked_distinct() -> u32 {
    get_jit_state().tier2_blocked_pages.len() as u32
}
/// i-th tier-2 page address (page<<12), 0 when i >= count. Sorted by address so a
/// capped trace watcher sees a reproducible subset rather than HashSet iteration order.
#[no_mangle]
pub fn jit_get_tier2_page_at(i: u32) -> u32 {
    let ctx = get_jit_state();
    let mut pages: Vec<Page> = ctx.tier2_pages.iter().copied().collect();
    pages.sort_by_key(|p| p.to_address());
    pages.get(i as usize).map_or(0, |p| p.to_address())
}

/// Bump the entry census for one module entry. Promotion uses retired instructions;
/// entries remain useful for measuring V8 Liftoff/TurboFan exposure.
#[inline]
fn tier2_count_entry(wasm_table_index: u16) { tier2_count_entry_by(wasm_table_index, 1) }

/// As `tier2_count_entry`, but crediting a sampled chained-dispatch stride at once.
#[inline]
fn tier2_count_entry_by(wasm_table_index: u16, by: u32) {
    unsafe {
        let t = &mut (*std::ptr::addr_of_mut!(MODULE_ENTRY_TOTALS))[wasm_table_index as usize];
        *t = t.wrapping_add(by);
    }
}

fn tier2_pending_enqueue(idx: u16) {
    unsafe {
        let len = TIER2_PENDING_LEN as usize;
        if TIER2_PENDING[..len].contains(&idx) {
            return;
        }
        if len >= TIER2_PENDING_CAP {
            TIER2_PENDING_DROPPED += 1;
            return;
        }
        TIER2_PENDING[len] = idx;
        TIER2_PENDING_LEN += 1;
    }
}

/// Credit actual guest instructions retired by one generated module activation.
/// Called from generated code while its frame is live, so it only queues promotion.
#[no_mangle]
pub fn jit_tier2_note_retired(wasm_table_index: u32, retired: u32) {
    if retired == 0 || wasm_table_index > u16::MAX as u32 {
        return;
    }
    let idx = wasm_table_index as u16;
    let threshold = unsafe { JIT_TIER2_THRESHOLD } as u64;
    // Shipping OFF is also an accounting-overhead kill switch. Live modules compiled
    // while OFF omit this call entirely and the chain resolvers gate it at the call site;
    // this guard covers an in-flight/old module and the ungated A/B arm.
    if threshold == 0 {
        return;
    }
    unsafe {
        TIER2_RETIRED_TOTAL = TIER2_RETIRED_TOTAL.wrapping_add(retired as u64);
        let total = &mut (*std::ptr::addr_of_mut!(MODULE_RETIRED_TOTALS))[idx as usize];
        *total = total.wrapping_add(retired as u64);
        let count = &mut (*std::ptr::addr_of_mut!(MODULE_RETIRED_COUNTS))[idx as usize];
        *count += retired as u64;
        let crossings = *count / threshold;
        if crossings == 0 {
            return;
        }
        *count %= threshold;
        let credit = &mut (*std::ptr::addr_of_mut!(MODULE_PROMOTION_CREDITS))[idx as usize];
        *credit = credit.saturating_add(crossings.min(u8::MAX as u64) as u8);
    }
    tier2_pending_enqueue(idx);
}

// Call gates for the two per-dispatch bookkeeping calls (chain helpers → note_retired,
// cycle_internal → drain_pending). Both are exact: note_retired does nothing at threshold 0,
// and drain_pending does nothing with an empty queue. With tier-2 off (shipping) that turns
// an out-of-line call per dispatch into a load and a branch. TIER2_UNGATED restores the
// unconditional calls — the A/B arm, not a correctness switch.
static mut TIER2_UNGATED: bool = false;

#[no_mangle]
pub fn jit_tier2_call_gate_set(on: u32) { unsafe { TIER2_UNGATED = on == 0 } }
#[no_mangle]
pub fn jit_tier2_call_gate_get() -> u32 { unsafe { !TIER2_UNGATED as u32 } }

#[inline(always)]
fn tier2_note_retired_gated(wasm_table_index: u32, retired: u32) {
    if unsafe { JIT_TIER2_THRESHOLD != 0 || TIER2_UNGATED } {
        jit_tier2_note_retired(wasm_table_index, retired);
    }
}

#[inline(always)]
pub fn tier2_drain_pending_gated() {
    if unsafe { TIER2_PENDING_LEN != 0 || TIER2_UNGATED } {
        jit_tier2_drain_pending();
    }
}

/// AOT units are relocatable and intentionally contain no wasm-table slot constant. They
/// therefore contribute to the lifetime retired denominator without participating in
/// per-slot promotion; the JS census reports this work as `unknown` instead of losing it.
#[no_mangle]
pub fn jit_tier2_note_aot_retired(retired: u32) {
    if unsafe { JIT_TIER2_THRESHOLD } == 0 { return; }
    unsafe { TIER2_RETIRED_TOTAL = TIER2_RETIRED_TOTAL.wrapping_add(retired as u64) };
}

/// Record evidence for pages asking to displace the active set. The candidate set is
/// independently bounded; on overflow Misra-Gries decay preserves recurring candidates
/// while cancelling one-shot breadth. This prevents both unbounded metadata and a full
/// table permanently freezing out a later hot phase.
fn tier2_note_candidates(ctx: &mut JitState, pages: &[Page], credit: u8, touch: u64) {
    for &page in pages.iter().filter(|p| !ctx.tier2_pages.contains(p)) {
        if let Some((hits, last)) = ctx.tier2_candidates.get_mut(&page) {
            *hits = hits.saturating_add(credit);
            *last = touch;
            continue;
        }
        if ctx.tier2_candidates.len() >= TIER2_CANDIDATE_SET_CAP {
            // Bounded Misra-Gries decay: a full table must not permanently freeze when every
            // old candidate has more hits than a recurring new phase's single credit. Decay
            // all evidence and reclaim zeros; frequent pages survive and repeated newcomers
            // eventually obtain a tracked slot, while one-shot broad scans cancel out.
            let decay = credit.max(1);
            let mut expired = Vec::new();
            ctx.tier2_candidates.retain(|p, (hits, _)| {
                *hits = hits.saturating_sub(decay);
                if *hits == 0 { expired.push(*p); false } else { true }
            });
            for p in expired { ctx.tier2_blocked_pages.remove(&p); }
            if ctx.tier2_candidates.len() >= TIER2_CANDIDATE_SET_CAP {
                continue;
            }
        }
        ctx.tier2_candidates.insert(page, (credit, touch));
        ctx.tier2_blocked_pages.insert(page);
    }
}

/// Admit a module's pages into the bounded active hot set. Coarse LRU touches happen
/// only at retired-instruction threshold crossings. Once the set is full, a candidate
/// must accumulate several crossings before it may replace the oldest active pages; the
/// hysteresis preserves phase adaptation without the compile/evict storm caused by pure
/// LRU on broad workloads.
fn tier2_admit_pages(ctx: &mut JitState, pages: &[Page], credit: u8) -> bool {
    if pages.len() > TIER2_PAGE_SET_CAP {
        unsafe { TIER2_BLOCKED_BY_CAP += 1 };
        for p in pages { ctx.tier2_blocked_pages.insert(*p); }
        return false;
    }

    ctx.tier2_touch_clock = ctx.tier2_touch_clock.wrapping_add(1);
    let touch = ctx.tier2_touch_clock;
    let new_count = pages.iter().filter(|p| !ctx.tier2_pages.contains(p)).count();
    let evict_count = (ctx.tier2_pages.len() + new_count).saturating_sub(TIER2_PAGE_SET_CAP);
    if evict_count > 0 {
        tier2_note_candidates(ctx, pages, credit.max(1), touch);
        let qualified = pages.iter()
            .filter(|p| !ctx.tier2_pages.contains(p))
            .all(|p| ctx.tier2_candidates.get(p).is_some_and(|(hits, _)| *hits >= TIER2_REPLACE_HITS));
        if !qualified {
            unsafe { TIER2_BLOCKED_BY_CAP += 1 };
            return false;
        }
        let incoming: HashSet<Page> = pages.iter().copied().collect();
        let mut victims: Vec<(u64, u32, Page)> = ctx.tier2_pages.iter()
            .filter(|p| !incoming.contains(p))
            .map(|p| (*ctx.tier2_page_touches.get(p).unwrap_or(&0), p.to_address(), *p))
            .collect();
        victims.sort_by_key(|v| (v.0, v.1));
        if victims.len() < evict_count {
            unsafe { TIER2_BLOCKED_BY_CAP += 1 };
            for p in pages { ctx.tier2_blocked_pages.insert(*p); }
            return false;
        }
        let mut victim_roots = Vec::new();
        for &(_, _, victim) in victims.iter().take(evict_count) {
            if let Some(info) = ctx.pages.get(&victim) {
                victim_roots.push(info.wasm_table_index);
            }
            ctx.tier2_pages.remove(&victim);
            ctx.tier2_page_touches.remove(&victim);
            unsafe { TIER2_EVICTIONS += 1 };
        }
        // Removing the admission tag alone leaves the already-expanded wasm resident. At
        // this safe point no generated frame is live, so invalidate each victim module once;
        // a later cache miss recompiles it with baseline budgets unless another tagged page
        // from that module remains active.
        if !victim_roots.is_empty() {
            free_wasm_module_forest(ctx, victim_roots);
        }
    }
    for p in pages {
        ctx.tier2_pages.insert(*p);
        ctx.tier2_page_touches.insert(*p, touch);
        ctx.tier2_candidates.remove(p);
        ctx.tier2_blocked_pages.remove(p);
    }
    true
}

/// Promote a module's pages to tier-2 and free the module so hotness recompiles it with the
/// tier-2 budget. Returns true when the module was actually freed.
///
/// CONTRACT: no generated frame for `wasm_table_index` (or any module it shares pages with)
/// may be live — this nulls table slots, clears dispatch meta and drops the TLB HAS_CODE
/// bit. The sole call site is `jit_tier2_drain_pending`, run from cycle_internal between
/// module entries before dispatch.
fn tier2_promote(wasm_table_index: u16) -> bool {
    let credit = unsafe {
        let c = MODULE_PROMOTION_CREDITS[wasm_table_index as usize].max(1);
        MODULE_PROMOTION_CREDITS[wasm_table_index as usize] = 0;
        c
    };
    let mut ctx = get_jit_state();
    let index = WasmTableIndex(wasm_table_index);
    let pages: Vec<Page> = ctx
        .pages
        .iter()
        .filter(|(_, info)| info.wasm_table_index == index)
        .map(|(p, _)| *p)
        .collect();
    if pages.is_empty() {
        return false;
    }
    // Already fully tier-2? Refresh its coarse LRU position without recompiling.
    if pages.iter().all(|p| ctx.tier2_pages.contains(p)) {
        tier2_admit_pages(&mut ctx, &pages, credit);
        return false;
    }
    if !tier2_admit_pages(&mut ctx, &pages, credit) {
        return false;
    }
    unsafe { TIER2_PROMOTIONS += 1 };
    free_wasm_module_tree(&mut ctx, index);
    true
}

/// Called from cycle_internal on every compiled-module entry. This is an entry-path census
/// only; retired-instruction accounting queues tier-2 promotion from generated code.
#[no_mangle]
pub fn jit_tier2_note_execution(wasm_table_index: u16) -> bool {
    unsafe { TIER2_DIRECT_ENTRIES += 1 };
    tier2_count_entry(wasm_table_index);
    false
}

// Entry-event census, split by the path the entry arrived on. RET chaining (idx 12) changes
// both the emitted CODE and the hotness COUNTER; the share chain/(chain+direct) is what makes
// the two separable.
// Sampling state for chain_note_execution. MASK is (stride - 1); stride is a power of two
// set through set_jit_config idx 27; stride 1 restores the exact, pre-sampling behaviour
// and is the arm an A/B compares against.
static mut CHAIN_NOTE_TICK: u32 = 0;
static mut CHAIN_NOTE_MASK: u32 = 32 - 1;

static mut TIER2_CHAIN_ENTRIES: u64 = 0;
static mut TIER2_DIRECT_ENTRIES: u64 = 0;

#[no_mangle]
pub fn jit_get_tier2_chain_entries() -> f64 { unsafe { TIER2_CHAIN_ENTRIES as f64 } }
#[no_mangle]
pub fn jit_get_tier2_direct_entries() -> f64 { unsafe { TIER2_DIRECT_ENTRIES as f64 } }

// Promotions owed to retired instructions. Generated modules credit their local counter
// while a frame is live, then promotion is applied here at the next safe point.
//
// Bounded and lossy on purpose: overflow only delays a promotion to the module's next
// threshold crossing, so the cap costs accuracy, never correctness — and a static array
// keeps the enqueue allocation-free.
const TIER2_PENDING_CAP: usize = 64;
static mut TIER2_PENDING: [u16; TIER2_PENDING_CAP] = [0; TIER2_PENDING_CAP];
static mut TIER2_PENDING_LEN: u32 = 0;
static mut TIER2_PENDING_DROPPED: u32 = 0;

/// Queued chain promotions that were dropped because the queue was full. Nonzero means
/// some promotions slipped to a later crossing — visible rather than mysterious.
#[no_mangle]
pub fn jit_get_tier2_pending_dropped() -> u32 { unsafe { TIER2_PENDING_DROPPED } }

/// Drop every queued promotion naming `idx`. Called when the slot is freed: the queue holds
/// slot numbers, not module identities, so a stale entry would promote the slot's next owner.
fn tier2_pending_drop(idx: u16) {
    unsafe {
        let n = TIER2_PENDING_LEN as usize;
        let mut w = 0usize;
        for r in 0..n {
            if TIER2_PENDING[r] != idx {
                TIER2_PENDING[w] = TIER2_PENDING[r];
                w += 1;
            }
        }
        TIER2_PENDING_LEN = w as u32;
    }
}

/// Apply the promotions queued by chained entries.
///
/// MUST be called only from cycle_internal, i.e. between module entries, because promotion
/// invalidates compiled table entries. The per-block call site goes through
/// `tier2_drain_pending_gated`, so an empty queue costs no call.
#[no_mangle]
pub fn jit_tier2_drain_pending() {
    if unsafe { JIT_TIER2_THRESHOLD } == 0 {
        unsafe { TIER2_PENDING_LEN = 0 };
        return;
    }
    let n = unsafe { TIER2_PENDING_LEN } as usize;
    if n == 0 {
        return;
    }
    unsafe { TIER2_PENDING_LEN = 0 };
    for i in 0..n {
        tier2_promote(unsafe { TIER2_PENDING[i] });
    }
}

/// Runtime kill switch for Tier-2. This export is called from JS between main-loop slices,
/// never from a live generated frame, so clearing compiled modules is safe. A full cache
/// clear is intentional: an older admission policy may have left expanded modules whose
/// page tags were already evicted, and retaining those would make an OFF arm dishonest.
fn tier2_disable_and_clear() {
    unsafe {
        TIER2_PENDING_LEN = 0;
        for i in 0..0x10000 {
            MODULE_RETIRED_COUNTS[i] = 0;
            MODULE_PROMOTION_CREDITS[i] = 0;
        }
    }
    let mut ctx = get_jit_state();
    jit_clear_cache(&mut ctx);
    ctx.tier2_pages.clear();
    ctx.tier2_page_touches.clear();
    ctx.tier2_candidates.clear();
    ctx.tier2_blocked_pages.clear();
    ctx.tier2_touch_clock = 0;
}

static mut JIT_DEAD_FLAG_ELISION: bool = false;
static mut JIT_X87_LOCALS: bool = false;
// Cache the runtime x87 precision-control predicate across consecutive relaxed
// arithmetic instructions in one basic block (idx 31). Any non-arithmetic
// instruction ends the run, so control-word restoring instructions cannot leave
// a stale value behind.
static mut JIT_X87_PC_LOCAL: bool = true;
static mut JIT_PUSH_RUN_COALESCING: bool = false;
// Fastmem WRITES behind a per-page writability map (idx 19).
// Off by default until the in-game gate passes.
static mut JIT_FASTMEM_WRITES: bool = false;
// Lazy-flag tuple in wasm
// LOCALS instead of linear-memory globals 96-120 (idx 21, default OFF). Removes
// per-ALU-op flag stores AND their TurboFan aliasing barriers. Correctness
// contract: locals are authoritative between spills; the builder-level call_fn
// funnel spills/reloads around every non-whitelisted helper call (covers arith
// flag-protocol helpers AND OUT/hypercall context saves), and the
// module epilogues spill at every exit.
static mut JIT_FLAG_LOCALS: bool = false;

// Wasm branch hints (idx 22, bitmask of wasm_builder::HINT_GROUP_*, default 0 = OFF).
// Emits a "metadata.code.branch_hint" custom section marking the slow-path side of
// memory/TLB/x87 guards as unlikely. Pure layout advice: no observable semantics, and a
// malformed section only loses the hints (V8 decodes it with an inner decoder). Read by
// the optimizing tier only — Liftoff ignores hints, so any win is scaled by the module's
// share of tier-up'd time. Bit 1 = memory guards, bit 2 = x87 relaxed cache.
static mut JIT_BRANCH_HINTS: u32 = 0;
// Robustness self-test knob (idx 23): shift every emitted hint offset by N bytes so the
// hints deliberately point at non-branch instructions. Modules must still compile and
// produce identical results — that is the property being asserted.
static mut JIT_BRANCH_HINT_OFFSET_FUZZ: u32 = 0;

// Guest attribution for the host profiler (idx 28). Emit a wasm `name` section naming each
// generated module's function body with the guest address it was compiled from, so Chrome's
// sampler shows `g005ca1b0@t842` instead of `wasm-function[21]` — a module-local index that
// cannot be joined to v86's global wasm TABLE index (measured: 0 of 6660 samples resolved).
// Without it there is NO time-proportional guest attribution at all: the embedded EIP sampler
// fires at yield points and ranks where the guest PARKS, not where it spends time.
//
// ON by default: the cost is a FIXED 26 bytes per module — 0.021 % of a 125 KB module,
// measured end-to-end (tools/probes/jit-function-names.mjs) — and attribution is only free to
// future investigations if a trace captured without foreknowledge already has it.
static mut JIT_FUNCTION_NAMES: bool = true;

// Block-local read micro-TLB (idx 29) for one offline-profiled guest code page (idx 30).
// 0=off, 1=on, 2=on+census. The cache never crosses a basic block and every generated
// guest write invalidates it, so it cannot survive an operation that may refill/clear the
// architectural TLB. Targeting keeps the extra locals/guards out of unrelated modules.
static mut JIT_READ_TLB_CACHE_MODE: u32 = 0;
static mut JIT_READ_TLB_CACHE_PAGE: u32 = u32::MAX;

pub fn read_tlb_cache_enabled_for(code_addr: u32) -> bool {
    unsafe { JIT_READ_TLB_CACHE_MODE != 0 && code_addr >> 12 == JIT_READ_TLB_CACHE_PAGE }
}

pub fn read_tlb_cache_census_enabled() -> bool {
    unsafe { JIT_READ_TLB_CACHE_MODE >= 2 }
}

pub fn x87_pc_local_enabled() -> bool { unsafe { JIT_X87_PC_LOCAL } }

// Tier-2R region recompiler: grow page groups across
// indirect edges using trace_profiler target histograms, and make hot indirect
// targets dispatcher entries so AbsoluteEip re-dispatches stay intra-module.
// Off by default; requires collected trace2 data to have any effect.
static mut JIT_INDIRECT_REGIONS: bool = false;

// Region-growth safety: virtual-address range that indirect-region growth must NEVER pull
// targets from — the thunk/callback/spin bucket. Guest code indirect-calls thunk
// stubs constantly (GetProcAddress'd exports), so profiled indirect targets point
// into stub pages; compiling those into a guest superblock traps `unreachable`
// at CALLBACK_STUB+0x477f0. Set by JS via
// jit_set_region_exclusion (scheduler arms it with [THUNK_CODE_BASE, ROM_BASE)).
// hi == 0 → no exclusion (feature off, e.g. older TS).
static mut REGION_EXCLUDE_LO: u32 = 0;
static mut REGION_EXCLUDE_HI: u32 = 0;

#[no_mangle]
pub fn jit_set_region_exclusion(lo: u32, hi: u32) {
    unsafe {
        REGION_EXCLUDE_LO = lo;
        REGION_EXCLUDE_HI = hi;
    }
}

fn region_target_excluded(target: u32) -> bool {
    unsafe { REGION_EXCLUDE_HI != 0 && target >= REGION_EXCLUDE_LO && target < REGION_EXCLUDE_HI }
}
static mut JIT_INDIRECT_REGION_MIN_SHARE: u32 = 5; // percent of per-site hits
const JIT_INDIRECT_REGION_MAX_TARGETS: usize = 16;
// Keep the emitted per-site PIC deliberately small. Region formation may still absorb
// more profiled targets below, but only the two hottest targets get an inline EIP compare;
// everything else keeps the stock in-page resolver + dynamic-chain fallback.
const JIT_INDIRECT_REGION_PIC_TARGETS: usize = 2;
// Page budget for region growth ACROSS INDIRECT EDGES only — kept separate from
// the global MAX_PAGES (which caps normal direct-jump BFS at 3). Raising the
// global cap instead bloats EVERY module via long direct-call chains and OOMs
// V8 on NFSU (large generated functions / br_tables — v86's own warning). Here
// only a dispatcher block that hits recorded hot targets grows, and only up to
// this many pages, prioritising the hottest targets first.
static mut JIT_INDIRECT_REGION_MAX_PAGES: u32 = 8;

pub static mut MAX_EXTRA_BASIC_BLOCKS: u32 = 250;

// Block-chaining dispatch characterisation toggle.
// When enabled, the JIT emits the always-on dispatch-characterisation counters (BLOCK_EXECUTION
// and MODULE_EXIT_*) and the runtime increments MODULE_REENTRY / MODULE_EXIT_INDIRECT. The
// codegen-emitted counters are gated at COMPILE time, so enable this BEFORE the workload compiles
// its hot modules (set_dispatch_stats(1) at boot, then clear the JIT cache) and read the result
// via profiler_dispatch_stat_get. OFF by default — zero cost on the production path.
pub static mut DISPATCH_STATS: bool = false;

// ---------------------------------------------------------------------------
// Entry-EIP census (docs/performance/sota-roadmap/07)
// ---------------------------------------------------------------------------
//
// The dispatch counters say WHICH CLASS of transition pays the tax; they cannot say which
// call site or return site produces it, and "widen the memo" and "form a bigger region
// here" are decisions about specific addresses. So this samples the EIP every dispatcher
// entry takes, which is the address a `re resolve` can turn into a function name.
//
// A direct-mapped table rather than a hash map: this runs on the dispatch path, and a
// table that allocates or rehashes there would change what it measures. A colliding entry
// EVICTS and is counted, so the readout can say how much of the distribution it lost
// instead of presenting a truncated top-N as if it were complete.
//
// Gated by DISPATCH_STATS, so production pays one predictable branch.
const ENTRY_EIP_SLOTS: usize = 1024;

#[allow(non_upper_case_globals)]
static mut entry_eip_addr: [u32; ENTRY_EIP_SLOTS] = [0; ENTRY_EIP_SLOTS];
#[allow(non_upper_case_globals)]
static mut entry_eip_hits: [u64; ENTRY_EIP_SLOTS] = [0; ENTRY_EIP_SLOTS];
#[allow(non_upper_case_globals)]
static mut entry_eip_evictions: u64 = 0;
#[allow(non_upper_case_globals)]
static mut entry_eip_samples: u64 = 0;

/// Fibonacci hashing of the address: the low bits of an EIP are far from uniform (aligned
/// function entries, one hot loop per page), and indexing on them alone would pile the
/// interesting addresses into a handful of slots.
#[inline]
fn entry_eip_slot(eip: u32) -> usize {
    (eip.wrapping_mul(0x9E37_79B9) >> (32 - 10)) as usize & (ENTRY_EIP_SLOTS - 1)
}

pub fn note_entry_eip(eip: u32) {
    if !dispatch_stats_enabled() {
        return;
    }
    unsafe {
        entry_eip_samples += 1;
        let slot = entry_eip_slot(eip);
        if entry_eip_addr[slot] == eip {
            entry_eip_hits[slot] += 1;
        }
        else if entry_eip_hits[slot] == 0 {
            entry_eip_addr[slot] = eip;
            entry_eip_hits[slot] = 1;
        }
        else {
            // Occupied by a different address. Decay rather than replace outright, so a
            // genuinely hot address displaces a one-off but a stream of one-offs cannot
            // displace a hot one.
            entry_eip_hits[slot] -= 1;
            entry_eip_evictions += 1;
        }
    }
}

#[no_mangle]
pub fn entry_eip_census_reset() {
    unsafe {
        #[allow(static_mut_refs)]
        for x in entry_eip_addr.iter_mut() { *x = 0 }
        #[allow(static_mut_refs)]
        for x in entry_eip_hits.iter_mut() { *x = 0 }
        entry_eip_evictions = 0;
        entry_eip_samples = 0;
    }
}

#[no_mangle]
pub fn entry_eip_census_slots() -> u32 { ENTRY_EIP_SLOTS as u32 }

#[no_mangle]
pub fn entry_eip_census_addr(i: u32) -> u32 {
    if (i as usize) < ENTRY_EIP_SLOTS { unsafe { entry_eip_addr[i as usize] } } else { 0 }
}

#[no_mangle]
pub fn entry_eip_census_hits(i: u32) -> f64 {
    if (i as usize) < ENTRY_EIP_SLOTS { unsafe { entry_eip_hits[i as usize] as f64 } } else { 0.0 }
}

/// Samples the table could not attribute (collisions). A large share against
/// `entry_eip_census_samples` means the top-N below is a sample of a wider distribution,
/// not the distribution.
#[no_mangle]
pub fn entry_eip_census_evictions() -> f64 { unsafe { entry_eip_evictions as f64 } }

#[no_mangle]
pub fn entry_eip_census_samples() -> f64 { unsafe { entry_eip_samples as f64 } }
pub fn dispatch_stats_enabled() -> bool { unsafe { DISPATCH_STATS } }
fn ret_chaining_enabled() -> bool { unsafe { JIT_RET_CHAINING } }
fn block_chaining_enabled() -> bool { unsafe { JIT_BLOCK_CHAINING } }
fn ret_speculation_enabled() -> bool { unsafe { JIT_RET_SPECULATION } }
fn dead_flag_elision_enabled() -> bool { unsafe { JIT_DEAD_FLAG_ELISION } }


// ── Fastmem READ map ───────────────────────────────────────────────────────
// One byte per 4 KB virtual page. The JIT loads this byte for every speculative
// read, so a mapping/protection change is a local data update, never a global
// JIT invalidation. Byte 1 means exactly: present, identity-mapped RAM, outside
// low memory and the guard band. All other values force the normal TLB path.

// ── Fastmem WRITE map ─────────────────────────────────────────────────────────────
// One byte per 4 KB VA page across the full 4 GB space (1 MB static). The JIT store
// fast path (codegen::gen_fastmem_write_map) accepts a page IFF its byte == 1, so the
// byte is a bitfield where every restriction independently vetoes the fast path:
//   bit0  BASE_WRITABLE  committed, RW, plain identity-mapped RAM   — owner: TS choke points
//   bit1  HAS_CODE       page holds compiled code (SMC net)         — owner: rust tlb_set_has_code
//   bit2  WRITE_WATCH    debug write-watch armed on this page       — owner: rust dbg_set_write_watch
// Unlike read speculation this carries NO stale window and NO generation guard: the map
// is DATA, read per store, updated synchronously at the same choke points that keep the
// TLB honest, so compiled code never goes stale. A stale-writable byte on an
// RO/CoW/code page would be silent memory corruption, so the ONLY safe
// failure direction is leaving a byte != 1 (slow path, byte-precise). Init all zeros =
// conservative = correct; TS marks RW ranges as regions register/commit during boot.
pub const FASTMEM_WRITE_MAP_LEN: usize = 1 << 20; // 4 GB / 4 KB pages, one byte each
static mut FASTMEM_WRITE_MAP: [u8; FASTMEM_WRITE_MAP_LEN] = [0; FASTMEM_WRITE_MAP_LEN];
const FASTMEM_WRITE_BASE_WRITABLE: u8 = 1 << 0;
const FASTMEM_WRITE_HAS_CODE: u8 = 1 << 1;
const FASTMEM_WRITE_WATCH: u8 = 1 << 2;
static mut FASTMEM_SPECULATED_STORES_COMPILED: u32 = 0;
// Highest VA page for which TS has ever set bit0 — bounds the audit/count scans so they
// don't walk the whole 1 MB map every call (the populated prefix is tiny in practice).
static mut FASTMEM_WRITE_MAP_MAX_PAGE: u32 = 0;
// Hard "never fast-writable" page band [lo, hi) — TS points this at THUNK_CODE (which
// holds immutable RX stubs but has RW PTEs under the identity map, so a kind-blind PTE
// path could otherwise set bit0 on it). bit0 SET is refused inside this band regardless
// of caller. hi == 0 ⇒ no exclusion (feature off / older TS).
static mut FASTMEM_WRITE_EXCLUDE_LO_PAGE: u32 = 0;
static mut FASTMEM_WRITE_EXCLUDE_HI_PAGE: u32 = 0;

// ── DOD dispatch metadata ─────────────────────────────────────────────────────────
// Replaces the Box<Code> layout behind the old `cpu::tlb_code` pointer array. The
// hot resolvers (jit_find_cache_entry* — called on EVERY guest ret/indirect jump,
// hit or miss) previously walked THREE dependent loads, two through heap pointers:
//   tlb_code[page] → *Box<Code> → .state_table[offset]
// a cache-miss-bound pointer chase. The SoA replacement derives every address
// from `page` alone — the loads are INDEPENDENT and issue in parallel:
//   DISPATCH_META[page]                        ; packed word, dense 8 MB array
//   DISPATCH_SLABS[slab*0x1000 + (addr&0xFFF)] ; dense u16 pool, no chase
//
// meta packing: state_flags(u32) << 32 | wasm_table_index(u16) << 16 | slab(u16).
// meta == 0 ⇒ page has no compiled code. Slab index 0 is RESERVED-invalid so the
// zero word stays an unambiguous sentinel; usable slabs are 1..DISPATCH_SLAB_COUNT.
//
// Maintenance funnels are exactly the old tlb_code writers: set_tlb_code (compile/
// TLB-fill) and cpu::clear_tlb_code (eviction/invlpg/dirty) — no new choke points.
pub const DISPATCH_SLAB_COUNT: usize = 4096; // 4096 × 8 KB = 32 MB pool
static mut DISPATCH_META: [u64; 1 << 20] = [0; 1 << 20];
static mut DISPATCH_SLABS: [u16; DISPATCH_SLAB_COUNT * 0x1000] =
    [0; DISPATCH_SLAB_COUNT * 0x1000];
// Free stack of slab indices; filled 1..DISPATCH_SLAB_COUNT by rust_init.
static mut DISPATCH_SLAB_FREE: [u16; DISPATCH_SLAB_COUNT] = [0; DISPATCH_SLAB_COUNT];
static mut DISPATCH_SLAB_FREE_TOP: usize = 0;
static mut DISPATCH_SLAB_HIGH_WATER: u32 = 0;
static mut DISPATCH_SLAB_OVERFLOWS: u32 = 0;

pub fn dispatch_meta_init() {
    unsafe {
        // Stack of free slabs, slab 0 excluded (reserved sentinel).
        for i in 1..DISPATCH_SLAB_COUNT {
            DISPATCH_SLAB_FREE[i - 1] = i as u16;
        }
        DISPATCH_SLAB_FREE_TOP = DISPATCH_SLAB_COUNT - 1;
    }
}

#[inline]
pub fn dispatch_meta_get(page: u32) -> u64 { unsafe { DISPATCH_META[page as usize & 0xFFFFF] } }

#[inline]
pub fn dispatch_meta_state_flags(meta: u64) -> u32 { (meta >> 32) as u32 }

#[inline]
pub fn dispatch_meta_table_index(meta: u64) -> u16 { (meta >> 16) as u16 }

/// Slab cells store `initial_state + 1`, so the "no entry here" sentinel is ZERO —
/// the value uninitialized or externally-zeroed memory already has. With the previous
/// encoding (0 = a perfectly valid entry-block index, u16::MAX = miss) any agent that
/// zeroed a slab cell turned it into a LIVE dispatch to the module's block 0: the guest
/// re-enters a real compiled module at the wrong entry point, carrying whatever
/// registers the current call site had — silent wrong-code execution, observed as an
/// AV with several registers sharing one garbage value. Making the sentinel structural
/// downgrades that whole class to a dispatch MISS (interpret + recompile: slower, correct).
#[inline]
pub fn dispatch_state_lookup(meta: u64, virt_address: u32) -> u16 {
    unsafe {
        let slab = (meta as u16) as usize;
        dbg_assert!(slab != 0 && slab < DISPATCH_SLAB_COUNT);
        let cell = DISPATCH_SLABS[slab * 0x1000 + (virt_address as usize & 0xFFF)];
        if cell == 0 { u16::MAX } else { cell - 1 }
    }
}

/// Publish (or refresh) a page's dispatch entries. Reuses the page's existing slab
/// when present. On pool exhaustion the page simply stays unpublished (meta 0) —
/// resolvers miss, the interpreter runs the code, correctness is unaffected; the
/// loud counter makes the condition visible in stats long before it can matter
/// (pool = 4095 pages-with-code, typical live set is a few hundred).
pub fn dispatch_meta_set(
    virt_page: Page,
    wasm_table_index: WasmTableIndex,
    entries: &Vec<(u16, u16)>,
    state_flags: CachedStateFlags,
) {
    unsafe {
        let page = virt_page.to_u32() as usize & 0xFFFFF;
        let existing = DISPATCH_META[page];
        let slab = if existing != 0 {
            (existing as u16) as usize
        }
        else {
            if DISPATCH_SLAB_FREE_TOP == 0 {
                DISPATCH_SLAB_OVERFLOWS = DISPATCH_SLAB_OVERFLOWS.saturating_add(1);
                dbg_log!("dispatch: slab pool exhausted, page {:x} unpublished", page);
                return;
            }
            DISPATCH_SLAB_FREE_TOP -= 1;
            let s = DISPATCH_SLAB_FREE[DISPATCH_SLAB_FREE_TOP] as usize;
            let in_use = (DISPATCH_SLAB_COUNT - 1 - DISPATCH_SLAB_FREE_TOP) as u32;
            if in_use > DISPATCH_SLAB_HIGH_WATER {
                DISPATCH_SLAB_HIGH_WATER = in_use;
            }
            s
        };
        dbg_assert!(slab != 0 && slab < DISPATCH_SLAB_COUNT);

        // 0 = miss (see dispatch_state_lookup): cells hold state + 1.
        let table = &mut DISPATCH_SLABS[slab * 0x1000..slab * 0x1000 + 0x1000];
        table.fill(0);
        for &(addr, state) in entries {
            dbg_assert!(state != u16::MAX);
            if state == u16::MAX {
                continue; // cannot be represented as state+1; publishing it as a miss is safe
            }
            table[addr as usize] = state + 1;
        }

        DISPATCH_META[page] = (state_flags.to_u32() as u64) << 32
            | (wasm_table_index.to_u16() as u64) << 16
            | slab as u64;
        // Live-cell census, so a later rescan can tell "this slab was overwritten by
        // something outside the JIT" from "this slab legitimately has few entries".
        // With 0 = miss, a zero cell is no longer self-evidently damage.
        DISPATCH_SLAB_LIVE[slab] = entries.len() as u16;
    }
}

// Entries published per slab (see dispatch_meta_set). Compared against a live recount
// by `jit_slab_audit`.
static mut DISPATCH_SLAB_LIVE: [u16; DISPATCH_SLAB_COUNT] = [0; DISPATCH_SLAB_COUNT];

/// Slabs whose live-cell count no longer matches what was published — i.e. cells were
/// zeroed (or written) by something other than the JIT. Returns the number of damaged
/// slabs; `jit_slab_audit_last` names the most recent one.
#[no_mangle]
pub fn jit_slab_audit() -> u32 {
    unsafe {
        let mut damaged = 0;
        for s in 1..DISPATCH_SLAB_COUNT {
            let published = DISPATCH_SLAB_LIVE[s];
            if published == 0 {
                continue;
            }
            let mut live = 0u32;
            for i in 0..0x1000 {
                if DISPATCH_SLABS[s * 0x1000 + i] != 0 {
                    live += 1;
                }
            }
            if live != published as u32 {
                damaged += 1;
                SLAB_AUDIT_LAST = [s as u32, published as u32, live];
            }
        }
        damaged
    }
}

static mut SLAB_AUDIT_LAST: [u32; 3] = [0; 3];

#[no_mangle]
pub fn jit_slab_audit_last(i: u32) -> u32 {
    unsafe { (&*std::ptr::addr_of!(SLAB_AUDIT_LAST)).get(i as usize).copied().unwrap_or(0) }
}

/// Unpublish a page. Returns true if the page actually had an entry (callers use
/// this to bump the B1b ret-memo epoch only on real evictions, as before).
pub fn dispatch_meta_clear(page: u32) -> bool {
    unsafe {
        let page = page as usize & 0xFFFFF;
        let meta = DISPATCH_META[page];
        if meta == 0 {
            return false;
        }
        let slab = (meta as u16) as usize;
        dbg_assert!(slab != 0 && slab < DISPATCH_SLAB_COUNT);
        dbg_assert!(DISPATCH_SLAB_FREE_TOP < DISPATCH_SLAB_COUNT);
        DISPATCH_SLAB_FREE[DISPATCH_SLAB_FREE_TOP] = slab as u16;
        DISPATCH_SLAB_FREE_TOP += 1;
        DISPATCH_SLAB_LIVE[slab] = 0; // no longer published — exclude from the audit
        DISPATCH_META[page] = 0;
        true
    }
}

// Dispatch-slab occupancy counters exported for the TS stats verb.
#[no_mangle]
pub fn dispatch_slab_high_water() -> u32 { unsafe { DISPATCH_SLAB_HIGH_WATER } }
#[no_mangle]
pub fn dispatch_slab_overflows() -> u32 { unsafe { DISPATCH_SLAB_OVERFLOWS } }

// Compile-site counters; runtime hit/fill split is not instrumented.
static mut X87_LOCAL_CACHE_LOAD_SITES_COMPILED: u32 = 0;
static mut X87_LOCAL_CACHE_STORES_COMPILED: u32 = 0;
static mut X87_LOCAL_CACHE_INVALIDATES_COMPILED: u32 = 0;

static mut PUSH_RUN_SITES_COMPILED: u32 = 0;
static mut PUSH_RUN_REUSE_BRANCHES_COMPILED: u32 = 0;

// Mirrors emulator-config.ts; dbg.fastmemReads asserts equality.
pub const FASTMEM_LOW_MEM_END: u32 = 0x0010_0000;
pub const FASTMEM_GUARD_BASE: u32 = 0x2300_0000;
pub const FASTMEM_GUARD_SIZE: u32 = 0x0100_0000;

#[no_mangle]
pub fn fastmem_get_low_mem_end() -> u32 { FASTMEM_LOW_MEM_END }
#[no_mangle]
pub fn fastmem_get_guard_base() -> u32 { FASTMEM_GUARD_BASE }
#[no_mangle]
pub fn fastmem_get_guard_size() -> u32 { FASTMEM_GUARD_SIZE }

#[inline]
pub fn x87_locals_enabled() -> bool { unsafe { JIT_X87_LOCALS } }

#[inline]
pub fn push_run_coalescing_enabled() -> bool { unsafe { JIT_PUSH_RUN_COALESCING } }

#[inline]
pub fn flag_locals_enabled() -> bool { unsafe { JIT_FLAG_LOCALS } }

#[inline]
pub fn branch_hint_mask() -> u32 { unsafe { JIT_BRANCH_HINTS } }

// Compile-time gate for the store fast path. Same regime as fastmem reads (32-bit
// protected mode + paging): the map's identity-map store `mem8 + addr` is only valid
// where VA == PA, which BottleShip guarantees under paging. Any page NOT identity-RW
// simply never has bit0 set by TS, so even if the shape is emitted the fast path is
// never taken there — this gate only avoids emitting dead shape in other regimes.
pub fn fastmem_writes_compile_enabled(state_flags: CachedStateFlags) -> bool {
    unsafe {
        JIT_FASTMEM_WRITES
            && state_flags.is_32()
            && *global_pointers::protected_mode
            && (*global_pointers::cr & cpu::CR0_PG) != 0
    }
}

// Wasm-memory address of the write map, baked as a load base in the store fast path.
#[inline]
pub fn fastmem_write_map_base() -> u32 {
    unsafe { &FASTMEM_WRITE_MAP[0] as *const u8 as u32 }
}

#[inline]
pub fn fastmem_note_speculated_store_compiled() {
    if codegen_dry_run() {
        return;
    }
    unsafe {
        FASTMEM_SPECULATED_STORES_COMPILED = FASTMEM_SPECULATED_STORES_COMPILED.saturating_add(1);
    }
}

// ── Write-map maintenance ─────────────────────────────────────────────────────────
// TS owns bit0 only; rust owns bit1/bit2. The worker is single-threaded, so the split
// ownership is a plain (non-atomic) read-modify-write with no race.

/// bit0 (BASE_WRITABLE) over [start_page, start_page+page_count). Owner: TS choke
/// points (region register / commit / decommit / protect). Only bit0 is touched.
///
/// Setting bit0 is authoritatively clamped HERE to the SAME identity-RAM envelope the
/// read fast path trusts — [LOW_MEM_END, min(GUARD_BASE, ram)) ∪ [GUARD_END, ram), in
/// pages — so no TS caller can ever fast-enable a low-mem/MMIO page, the guard red zone,
/// or an unbacked (> ram) page, whatever range it passes. Clearing is unconditional
/// (slow path is always the safe direction).
#[no_mangle]
pub fn fastmem_write_map_set_base(start_page: u32, page_count: u32, writable: u32) {
    unsafe {
        let start = (start_page as usize).min(FASTMEM_WRITE_MAP_LEN);
        let end = (start_page as usize)
            .saturating_add(page_count as usize)
            .min(FASTMEM_WRITE_MAP_LEN);
        if writable == 0 {
            for p in start..end {
                FASTMEM_WRITE_MAP[p] &= !FASTMEM_WRITE_BASE_WRITABLE;
            }
            return;
        }
        let ram = *global_pointers::memory_size;
        let lo1 = (FASTMEM_LOW_MEM_END >> 12) as usize;
        let hi1 = (FASTMEM_GUARD_BASE.min(ram) >> 12) as usize;
        let lo2 = (FASTMEM_GUARD_BASE.wrapping_add(FASTMEM_GUARD_SIZE) >> 12) as usize;
        let hi2 = (ram >> 12) as usize;
        let excl_lo = FASTMEM_WRITE_EXCLUDE_LO_PAGE as usize;
        let excl_hi = FASTMEM_WRITE_EXCLUDE_HI_PAGE as usize;
        for p in start..end {
            let in_envelope = (p >= lo1 && p < hi1) || (p >= lo2 && p < hi2);
            let excluded = excl_hi != 0 && p >= excl_lo && p < excl_hi;
            if in_envelope && !excluded {
                FASTMEM_WRITE_MAP[p] |= FASTMEM_WRITE_BASE_WRITABLE;
                if (p as u32) > FASTMEM_WRITE_MAP_MAX_PAGE {
                    FASTMEM_WRITE_MAP_MAX_PAGE = p as u32;
                }
            }
        }
    }
}

/// TS points this at the THUNK_CODE band at boot so no PTE-level (kind-blind) SET can
/// ever fast-enable the immutable RX stubs. Also clears bit0 across the band defensively.
#[no_mangle]
pub fn fastmem_write_map_set_exclude(lo_page: u32, hi_page: u32) {
    unsafe {
        FASTMEM_WRITE_EXCLUDE_LO_PAGE = lo_page;
        FASTMEM_WRITE_EXCLUDE_HI_PAGE = hi_page;
        if hi_page > lo_page {
            let lo = (lo_page as usize).min(FASTMEM_WRITE_MAP_LEN);
            let hi = (hi_page as usize).min(FASTMEM_WRITE_MAP_LEN);
            for p in lo..hi {
                FASTMEM_WRITE_MAP[p] &= !FASTMEM_WRITE_BASE_WRITABLE;
            }
        }
    }
}

/// Wipe the whole map to zero (conservative). Called by TS at v86 (re)init before it
/// re-marks the RW regions, in case the wasm instance (and thus this static) persisted.
#[no_mangle]
pub fn fastmem_write_map_reset() {
    unsafe {
        core::ptr::write_bytes(&raw mut FASTMEM_WRITE_MAP as *mut u8, 0, FASTMEM_WRITE_MAP_LEN);
        FASTMEM_WRITE_MAP_MAX_PAGE = 0;
        FASTMEM_SPECULATED_STORES_COMPILED = 0;
    }
}

#[inline]
pub fn fastmem_write_map_set_code(page: u32) {
    unsafe {
        if (page as usize) < FASTMEM_WRITE_MAP_LEN {
            FASTMEM_WRITE_MAP[page as usize] |= FASTMEM_WRITE_HAS_CODE;
        }
    }
}

#[inline]
pub fn fastmem_write_map_clear_code(page: u32) {
    unsafe {
        if (page as usize) < FASTMEM_WRITE_MAP_LEN {
            FASTMEM_WRITE_MAP[page as usize] &= !FASTMEM_WRITE_HAS_CODE;
        }
    }
}

#[inline]
pub fn fastmem_write_map_set_watch(page: u32) {
    unsafe {
        if (page as usize) < FASTMEM_WRITE_MAP_LEN {
            FASTMEM_WRITE_MAP[page as usize] |= FASTMEM_WRITE_WATCH;
        }
    }
}

#[inline]
pub fn fastmem_write_map_clear_watch(page: u32) {
    unsafe {
        if (page as usize) < FASTMEM_WRITE_MAP_LEN {
            FASTMEM_WRITE_MAP[page as usize] &= !FASTMEM_WRITE_WATCH;
        }
    }
}

/// Raw map byte for one page (audit verb).
#[no_mangle]
pub fn fastmem_write_map_get(page: u32) -> u32 {
    unsafe {
        if (page as usize) < FASTMEM_WRITE_MAP_LEN {
            FASTMEM_WRITE_MAP[page as usize] as u32
        }
        else {
            0
        }
    }
}

/// Count pages within the populated prefix. mask == 0 → count acceptance (byte == 1);
/// otherwise count pages where (byte & mask) != 0. Bounded by the max marked page.
#[no_mangle]
pub fn fastmem_write_map_count(mask: u32) -> u32 {
    unsafe {
        let hi = (FASTMEM_WRITE_MAP_MAX_PAGE as usize + 1).min(FASTMEM_WRITE_MAP_LEN);
        let mut n = 0u32;
        for p in 0..hi {
            let b = FASTMEM_WRITE_MAP[p] as u32;
            let hit = if mask == 0 { b == 1 } else { (b & mask) != 0 };
            if hit {
                n = n.saturating_add(1);
            }
        }
        n
    }
}

#[no_mangle]
pub fn fastmem_get_speculated_stores_compiled() -> u32 {
    unsafe { FASTMEM_SPECULATED_STORES_COMPILED }
}

/// Highest VA page ever marked base-writable — upper bound for the audit scan.
#[no_mangle]
pub fn fastmem_write_map_max_page() -> u32 {
    unsafe { FASTMEM_WRITE_MAP_MAX_PAGE }
}

#[inline]
pub fn x87_locals_note_cache_load_site_compiled() {
    if codegen_dry_run() {
        return;
    }
    unsafe {
        X87_LOCAL_CACHE_LOAD_SITES_COMPILED =
            X87_LOCAL_CACHE_LOAD_SITES_COMPILED.saturating_add(1);
    }
}

#[inline]
pub fn x87_locals_note_cache_store_compiled() {
    if codegen_dry_run() {
        return;
    }
    unsafe {
        X87_LOCAL_CACHE_STORES_COMPILED =
            X87_LOCAL_CACHE_STORES_COMPILED.saturating_add(1);
    }
}

#[inline]
pub fn x87_locals_note_cache_invalidate_compiled() {
    if codegen_dry_run() {
        return;
    }
    unsafe {
        X87_LOCAL_CACHE_INVALIDATES_COMPILED =
            X87_LOCAL_CACHE_INVALIDATES_COMPILED.saturating_add(1);
    }
}

#[inline]
pub fn push_run_note_site_compiled() {
    if codegen_dry_run() {
        return;
    }
    unsafe {
        PUSH_RUN_SITES_COMPILED = PUSH_RUN_SITES_COMPILED.saturating_add(1);
    }
}

#[inline]
pub fn push_run_note_reuse_branch_compiled() {
    if codegen_dry_run() {
        return;
    }
    unsafe {
        PUSH_RUN_REUSE_BRANCHES_COMPILED =
            PUSH_RUN_REUSE_BRANCHES_COMPILED.saturating_add(1);
    }
}

#[no_mangle]
pub fn x87_locals_get_cache_load_sites_compiled() -> u32 {
    unsafe { X87_LOCAL_CACHE_LOAD_SITES_COMPILED }
}

#[no_mangle]
pub fn x87_locals_get_cache_stores_compiled() -> u32 { unsafe { X87_LOCAL_CACHE_STORES_COMPILED } }

#[no_mangle]
pub fn x87_locals_get_cache_invalidates_compiled() -> u32 {
    unsafe { X87_LOCAL_CACHE_INVALIDATES_COMPILED }
}

#[no_mangle]
pub fn push_run_get_sites_compiled() -> u32 { unsafe { PUSH_RUN_SITES_COMPILED } }

#[no_mangle]
pub fn push_run_get_reuse_branches_compiled() -> u32 {
    unsafe { PUSH_RUN_REUSE_BRANCHES_COMPILED }
}

#[no_mangle]
pub fn set_dispatch_stats(enabled: u32) { unsafe { DISPATCH_STATS = enabled != 0; } }

#[no_mangle]
pub fn get_dispatch_stats() -> u32 { unsafe { DISPATCH_STATS as u32 } }

pub const JIT_THRESHOLD_DEFAULT: u32 = 200 * 1000;
static mut JIT_THRESHOLD: u32 = JIT_THRESHOLD_DEFAULT;
#[no_mangle]
pub fn set_jit_threshold(value: u32) { unsafe { JIT_THRESHOLD = value.max(1) } }
#[no_mangle]
pub fn get_jit_threshold() -> u32 { unsafe { JIT_THRESHOLD } }

// less branches will generate if-else, more will generate brtable
pub const BRTABLE_CUTOFF: usize = 10;

// needs to be synced to const.js
pub const WASM_TABLE_SIZE: u32 = 900;

// Light the invariant checks up in debug builds — the corruption class
// (silent ExitProcess via #PF on garbage state) needs the free/publish
// discipline asserted loudly, not assumed.
pub const CHECK_JIT_STATE_INVARIANTS: bool = cfg!(debug_assertions);

const MAX_INSTRUCTION_LENGTH: u32 = 16;

static JIT_STATE: Mutex<MaybeUninit<JitState>> = Mutex::new(MaybeUninit::uninit());
fn get_jit_state() -> JitStateRef { JitStateRef(JIT_STATE.try_lock().unwrap()) }

struct JitStateRef(MutexGuard<'static, MaybeUninit<JitState>>);

impl Deref for JitStateRef {
    type Target = JitState;
    fn deref(&self) -> &Self::Target { unsafe { self.0.assume_init_ref() } }
}
impl DerefMut for JitStateRef {
    fn deref_mut(&mut self) -> &mut Self::Target { unsafe { self.0.assume_init_mut() } }
}

#[no_mangle]
pub fn rust_init() {
    dispatch_meta_init();

    let _ = JIT_STATE
        .try_lock()
        .unwrap()
        .write(JitState::create_and_initialise());

    crate::d3d9_glue::init();

    use std::panic;

    panic::set_hook(Box::new(|panic_info| {
        console_log!("{}", panic_info.to_string());
    }));
}

struct PageInfo {
    wasm_table_index: WasmTableIndex,
    hidden_wasm_table_indices: Vec<WasmTableIndex>,
    entry_points: Vec<(u16, u16)>,
    state_flags: CachedStateFlags,
}

enum CompilingPageState {
    Compiling { pages: HashMap<Page, PageInfo> },
    CompilingWritten,
    Unit,
}

struct JitState {
    wasm_builder: WasmBuilder,

    // as an alternative to HashSet, we could use a bitmap of 4096 bits here
    // (faster, but uses much more memory)
    // or a compressed bitmap (likely faster)
    // or HashSet<u32> rather than nested
    entry_points: HashMap<Page, (u32, HashSet<u16>)>,
    pages: HashMap<Page, PageInfo>,
    wasm_table_index_free_list: Vec<WasmTableIndex>,
    compiling: Option<(WasmTableIndex, CompilingPageState)>,
    // Rust owns this reservation until commit or abort. JS must clear its corresponding
    // table entry before calling abort; Rust never infers ownership from that table.
    aot_staged: Option<AotTransaction>,
    // B3 hotness tiering: pages promoted after retired-instruction threshold crossings —
    // modules whose entries land on these pages compile with the expanded tier-2 budgets.
    // Survives jit_clear_cache (the pages are still the hot ones); dies with the wasm
    // instance (per game load).
    tier2_pages: HashSet<Page>,
    // Coarse LRU stamp, updated only when a module crosses the retired-instruction
    // threshold. Same cardinality as tier2_pages; no per-entry hot-path map access.
    tier2_page_touches: HashMap<Page, u64>,
    tier2_touch_clock: u64,
    // Probationary pages that want to displace the active set: (threshold hits,
    // last touch). Bounded separately so phase adaptation cannot grow metadata forever.
    tier2_candidates: HashMap<Page, (u8, u64)>,
    // Probationary pages whose admission is deferred. The deferral COUNT cannot distinguish
    // "one candidate gathering evidence" from "hundreds of distinct pages competing", so
    // keep this distinct-page view alongside it for diagnostics.
    tier2_blocked_pages: HashSet<Page>,
    // Hot-edge region formation: source page -> target pages its module may absorb, and every
    // (source, target) pair ever decided, so a pair is joined (or refused) once.
    // Fixed-key hasher, not RandomState: std seeds each RandomState from a per-thread counter,
    // so two extra RandomState maps here would reseed every HashSet created after them and
    // reorder the page walk -- changing which pages a stock module admits under its cap.
    region_joins: HashMap<Page, Vec<Page>, FixedHasher>,
    region_join_done: HashSet<(Page, Page), FixedHasher>,
    fn_census: crate::fn_census::Census,
    fn_unit: crate::fn_unit::Units,
    #[cfg(debug_assertions)]
    wasm_table_index_to_page: HashMap<WasmTableIndex, HashSet<Page>>,
}

pub fn with_fn_census<R>(f: impl FnOnce(&mut crate::fn_census::Census) -> R) -> R {
    f(&mut get_jit_state().fn_census)
}

fn check_jit_state_invariants(ctx: &mut JitState) {
    if !CHECK_JIT_STATE_INVARIANTS {
        return;
    }

    match &ctx.compiling {
        Some((_, CompilingPageState::Compiling { pages })) => {
            dbg_assert!(pages.keys().all(|page| ctx.entry_points.contains_key(page)));
        },
        _ => {},
    }

    let free: HashSet<WasmTableIndex> =
        HashSet::from_iter(ctx.wasm_table_index_free_list.iter().copied());
    let used = HashSet::from_iter(ctx.pages.values().map(|info| info.wasm_table_index));
    let compiling = HashSet::from_iter(ctx.compiling.as_ref().map(|&(index, _)| index));
    let staged = HashSet::from_iter(ctx.aot_staged.as_ref().map(|tx| tx.wasm_table_index));
    let units: HashSet<WasmTableIndex> = ctx.fn_unit.units.values().map(|u| u.index).collect();
    dbg_assert!(units.len() == ctx.fn_unit.units.len());
    dbg_assert!(free.intersection(&units).next().is_none());
    dbg_assert!(used.intersection(&units).next().is_none());
    dbg_assert!(compiling.intersection(&units).next().is_none());
    dbg_assert!(staged.intersection(&units).next().is_none());
    dbg_assert!(free.intersection(&used).next().is_none());
    dbg_assert!(used.intersection(&compiling).next().is_none());
    dbg_assert!(free.intersection(&staged).next().is_none());
    dbg_assert!(used.intersection(&staged).next().is_none());
    dbg_assert!(compiling.intersection(&staged).next().is_none());
    dbg_assert!(
        free.len() + used.len() + compiling.len() + staged.len() + units.len()
            == (WASM_TABLE_SIZE - 1) as usize
    );

    let hidden: HashSet<WasmTableIndex> = ctx
        .pages
        .values()
        .flat_map(|info| info.hidden_wasm_table_indices.iter().copied())
        .collect();
    dbg_assert!(free.intersection(&hidden).next().is_none());
    dbg_assert!(hidden.is_subset(&used));
    dbg_assert!(hidden.intersection(&staged).next().is_none());

    #[cfg(debug_assertions)]
    for (wasm_table_index, pages) in &ctx.wasm_table_index_to_page {
        for page in pages {
            match ctx.pages.get(page) {
                Some(info) => dbg_assert!(
                    info.wasm_table_index == *wasm_table_index
                        || info.hidden_wasm_table_indices.contains(wasm_table_index)
                ),
                None => dbg_assert!(false),
            }
        }
    }

    match &ctx.compiling {
        Some((_, CompilingPageState::Compiling { pages })) => {
            dbg_assert!(pages.keys().all(|page| ctx.entry_points.contains_key(page)));
        },
        _ => {},
    }

    for i in 0..unsafe { cpu::valid_tlb_entries_count } {
        let page = unsafe { cpu::valid_tlb_entries[i as usize] };
        let entry = unsafe { cpu::tlb_data[page as usize] };
        if 0 != entry {
            let tlb_physical_page = Page::of_u32(
                (entry as u32 >> 12 ^ page as u32) - (unsafe { memory::mem8 } as u32 >> 12),
            );
            let meta = dispatch_meta_get(page as u32);
            let w = if meta != 0 {
                Some(WasmTableIndex(dispatch_meta_table_index(meta)))
            }
            else {
                None
            };
            let tlb_has_code = entry & cpu::TLB_HAS_CODE == cpu::TLB_HAS_CODE;
            let infos = ctx.pages.get(&tlb_physical_page);
            let entry_points = ctx.entry_points.get(&tlb_physical_page);
            dbg_assert!(tlb_has_code || !w.is_some());
            dbg_assert!(tlb_has_code || !infos.is_some());
            dbg_assert!(tlb_has_code || !entry_points.is_some());
            //dbg_assert!((w.is_some() || page.is_some() || entry_points.is_some()) == tlb_has_code); // XXX: check this
        }
    }
}

impl JitState {
    pub fn create_and_initialise() -> JitState {
        // don't assign 0 (XXX: Check)
        let wasm_table_indices = (1..=(WASM_TABLE_SIZE - 1) as u16).map(|x| WasmTableIndex(x));

        JitState {
            wasm_builder: WasmBuilder::new(),

            entry_points: HashMap::new(),
            pages: HashMap::new(),

            wasm_table_index_free_list: Vec::from_iter(wasm_table_indices),
            compiling: None,
            aot_staged: None,
            tier2_pages: HashSet::new(),
            tier2_page_touches: HashMap::new(),
            tier2_touch_clock: 0,
            tier2_candidates: HashMap::new(),
            tier2_blocked_pages: HashSet::new(),
            region_joins: HashMap::default(),
            region_join_done: HashSet::default(),
            fn_census: crate::fn_census::Census::new(),
            fn_unit: crate::fn_unit::Units::new(),

            #[cfg(debug_assertions)]
            wasm_table_index_to_page: HashMap::new(),
        }
    }
}

#[derive(PartialEq, Eq)]
pub enum BasicBlockType {
    Normal {
        next_block_addr: Option<u32>,
        jump_offset: i32,
        jump_offset_is_32: bool,
    },
    ConditionalJump {
        next_block_addr: Option<u32>,
        next_block_branch_taken_addr: Option<u32>,
        condition: u8,
        jump_offset: i32,
        jump_offset_is_32: bool,
    },
    // Set eip to an absolute value (ret, jmp r/m, call r/m)
    AbsoluteEip,
    Exit,
}

pub struct BasicBlock {
    pub addr: u32,
    pub virt_addr: i32,
    pub last_instruction_addr: u32,
    pub end_addr: u32,
    pub is_entry_block: bool,
    pub ty: BasicBlockType,
    pub has_sti: bool,
    pub number_of_instructions: u32,
    /// RET-target speculation (superblock lite): for an AbsoluteEip
    /// block that is a genuine RET of a small leaf function called from within this
    /// module, the (virt, phys) return addresses of its module-local call sites. The
    /// emitter turns each into `if eip == virt { target_block = <dispatcher idx>;
    /// br main_loop }` ahead of the jit_find_cache_entry_in_page helper call, so a
    /// leaf's return stays intra-module without the dispatch helper. Filled by the
    /// post-pass in jit_find_basic_blocks when JIT_RET_SPECULATION is on; empty
    /// otherwise. The compare guards correctness — a stale/wrong candidate simply
    /// falls through to the existing dispatch.
    pub ret_speculation: Vec<(i32, u32)>,
    /// Profile-guided indirect targets that were successfully joined to this module.
    /// Each pair is (runtime virtual EIP, physical dispatcher block). The emitter uses
    /// exact EIP compares and only accepts current top-level dispatcher entries. A stale
    /// profile therefore adds at worst a dead compare; an exact hit still dispatches the
    /// current bytes' validated block, never code retained from the profile's lifetime.
    pub indirect_local_dispatch: Vec<(i32, u32)>,
}

#[derive(Copy, Clone, PartialEq)]
pub struct CachedCode {
    pub wasm_table_index: WasmTableIndex,
    pub initial_state: u16,
}

impl CachedCode {
    pub const NONE: CachedCode = CachedCode {
        wasm_table_index: WasmTableIndex(0),
        initial_state: 0,
    };
}

#[derive(PartialEq)]
pub enum InstructionOperandDest {
    WasmLocal(WasmLocal),
    Other,
}
#[derive(PartialEq)]
pub enum InstructionOperand {
    WasmLocal(WasmLocal),
    Immediate(i32),
    Other,
}
impl Instruction {
    fn through_neutral(self) -> Instruction {
        let dest = |_: InstructionOperandDest| InstructionOperandDest::Other;
        let source = |s: InstructionOperand| match s {
            InstructionOperand::Immediate(i) => InstructionOperand::Immediate(i),
            _ => InstructionOperand::Other,
        };
        match self {
            Instruction::Cmp { dest: d, source: s, opsize } => {
                Instruction::Cmp { dest: dest(d), source: source(s), opsize }
            },
            Instruction::Sub { dest: d, source: s, opsize, is_dec } => {
                Instruction::Sub { dest: dest(d), source: source(s), opsize, is_dec }
            },
            Instruction::Add { dest: d, source: s, opsize, is_inc } => {
                Instruction::Add { dest: dest(d), source: source(s), opsize, is_inc }
            },
            Instruction::AdcSbb { dest: d, source: s, opsize } => {
                Instruction::AdcSbb { dest: dest(d), source: source(s), opsize }
            },
            Instruction::NonZeroShift { dest: d, opsize } => Instruction::NonZeroShift { dest: dest(d), opsize },
            Instruction::Bitwise { dest: d, opsize } => Instruction::Bitwise { dest: dest(d), opsize },
            Instruction::Other => Instruction::Other,
        }
    }
}

impl InstructionOperand {
    pub fn is_zero(&self) -> bool {
        match self {
            InstructionOperand::Immediate(0) => true,
            _ => false,
        }
    }
}
impl Into<InstructionOperand> for InstructionOperandDest {
    fn into(self: InstructionOperandDest) -> InstructionOperand {
        match self {
            InstructionOperandDest::WasmLocal(l) => InstructionOperand::WasmLocal(l),
            InstructionOperandDest::Other => InstructionOperand::Other,
        }
    }
}
pub enum Instruction {
    Cmp {
        dest: InstructionOperandDest,
        source: InstructionOperand,
        opsize: i32,
    },
    Sub {
        dest: InstructionOperandDest,
        source: InstructionOperand,
        opsize: i32,
        is_dec: bool,
    },
    Add {
        dest: InstructionOperandDest,
        source: InstructionOperand,
        opsize: i32,
        is_inc: bool,
    },
    AdcSbb {
        dest: InstructionOperandDest,
        #[allow(dead_code)]
        source: InstructionOperand,
        opsize: i32,
    },
    NonZeroShift {
        dest: InstructionOperandDest,
        opsize: i32,
    },
    Bitwise {
        dest: InstructionOperandDest,
        opsize: i32,
    },
    Other,
}

pub struct JitContext<'a> {
    pub cpu: &'a mut CpuContext,
    pub builder: &'a mut WasmBuilder,
    pub register_locals: &'a mut Vec<WasmLocal>,
    pub start_of_current_instruction: u32,
    pub exit_with_fault_label: Label,
    pub exit_label: Label,
    pub current_instruction: Instruction,
    pub previous_instruction: Instruction,
    pub fpu_simd_dirty_marked: bool,
    pub elide_current_flags: bool,
    pub instruction_counter: WasmLocal,
    /// Table slot of the generated module that owns this activation. Kept in the
    /// codegen context so instruction-specific early returns can attribute retired
    /// guest instructions just like the shared module epilogue.
    pub wasm_table_index: u16,
    /// Instructions of the current basic block from the one being emitted to the block end,
    /// inclusive (the block prologue credits them all up front). Packed into the SMC word of
    /// write slow paths so a self-modifying-code bail can un-count what did not retire.
    pub smc_instructions_remaining: u32,
    /// Emit the per-page-map store fast path for this unit.
    pub fastmem_writes: bool,
    pub x87_local_cache: [Option<X87LocalCacheSlot>; 8],
    pub push32_write_cache: Option<Push32WriteCache>,
    pub read_tlb_cache: Option<ReadTlbCache>,
    /// Scratch for the permission-bitmap read path: the wasm offset both arms converge on.
    /// One local for the whole unit rather than one per access — ten memory operands in a
    /// loop body meant ten locals and ten initialisers, which cost more than the probe saved.
    pub perm_map_off: Option<WasmLocal>,
    /// Runtime `(fpu_control_word & 0x300) == 0`, reused only while every
    /// consecutive guest instruction is relaxed x87 arithmetic.
    pub fpu_pc_cache: Option<WasmLocal>,
    pub fpu_pc_cache_kept: bool,
    pub cr0_fpu_ok: bool,
    pub cr0_killed: bool,
    pub block_last_instruction: u32,
    pub cf_in_flags: bool,
    pub cf_in_flags_next: bool,
    pub flags_mat_until: u32,
    /// Set true by any x87 relaxed wrapper that leaves the block-scoped st-local
    /// cache coherent (it either updated the touched slot or invalidated all
    /// slots). Reset to false before each instruction; if an x87 opcode
    /// (D8–DF) is compiled through a raw-helper path that did NOT set this, the
    /// emission loop invalidates the cache so a later relaxed op re-reads memory
    /// and re-checks the tag. Without this, helper-dispatched FPU ops (FISTP m64
    /// aka _ftol, FSQRT/FSIN/FCOS, FINCSTP/FDECSTP, FLD m80, FIADD-family, …)
    /// silently mutate the FPU stack / shift TOP behind stale cached values.
    pub x87_cache_kept: bool,
    pub x87_run_left: u32,
    pub gg: codegen::GgCtx<'a>,
}

pub struct X87LocalCacheSlot {
    pub bits: WasmLocalI64,
    pub valid: WasmLocal,
}

pub struct Push32WriteCache {
    pub page: WasmLocal,
    pub entry: WasmLocal,
    pub valid: WasmLocal,
}

pub struct ReadTlbCache {
    pub page: WasmLocal,
    pub entry: WasmLocal,
    pub valid: WasmLocal,
}

impl<'a> JitContext<'a> {
    pub fn reg(&self, i: u32) -> WasmLocal {
        match self.register_locals.get(i as usize) {
            Some(x) => x.unsafe_clone(),
            None => {
                dbg_assert!(false);
                unsafe { std::hint::unreachable_unchecked() }
            },
        }
    }
}

pub const JIT_INSTR_BLOCK_BOUNDARY_FLAG: u32 = 1 << 0;

pub fn is_near_end_of_page(address: u32) -> bool {
    address & 0xFFF >= 0x1000 - MAX_INSTRUCTION_LENGTH
}

// Classification of one x86 instruction for the dead-flag liveness walk. Safe by construction:
// the walk only ELIDES when it can prove flags dead, so anything not provably an `Overwrite` or a
// provably-clean `NeutralNoFault` is `Stop` — we never need to enumerate flag *readers* precisely.
#[derive(Copy, Clone, PartialEq)]
enum FlagClass {
    // Fully overwrites every lazy-tracked flag (CF/PF/AF/ZF/SF/OF) before reading any.
    // non_faulting = the instruction cannot fault before the overwrite (register-only form).
    Overwrite { non_faulting: bool },
    // Provably touches NO flags AND cannot fault (register-only mov/lea/movzx/movsx/nop) — safe to
    // skip over while walking forward to the next flag-overwriter.
    NeutralNoFault,
    // Everything else: reads a flag (Jcc/ADC/SBB/SETcc/CMOVcc/PUSHF/LAHF/…), modifies flags
    // partially (INC/DEC/shift/rotate/SAHF/POPF), can fault (any memory operand), or is
    // control-flow/unrecognized. Conservatively stops the walk WITHOUT eliding.
    Stop,
}

fn read_jit_u8(addr: u32) -> u8 { memory::read8(addr) as u8 }

fn skip_instruction_prefixes(mut addr: u32) -> u32 {
    loop {
        match read_jit_u8(addr) {
            0x26 | 0x2E | 0x36 | 0x3E | 0x64 | 0x65 | 0x66 | 0x67 | 0xF0 | 0xF2 | 0xF3 => {
                addr += 1;
            },
            _ => return addr,
        }
    }
}

fn cond_skip_at(addr: u32) -> bool {
    let opcode = read_jit_u8(addr);
    if !(0x70..=0x7F).contains(&opcode) || read_jit_u8(addr + 1) != 6 {
        return false;
    }
    let skipped = addr + 2;
    if Page::page_of(skipped + 6) != Page::page_of(addr) || is_near_end_of_page(skipped + 6) {
        return false;
    }
    matches!(read_jit_u8(skipped), 0xD8 | 0xDC) && read_jit_u8(skipped + 1) == 0x05
}

fn opcode_is_flag_neutral(addr: u32) -> bool {
    matches!(
        decode_jit_opcode(addr).0,
        0x88..=0x8B | 0x8D | 0xB0..=0xBF | 0xC6 | 0xC7 | 0x90 | 0x1B6 | 0x1B7 | 0x1BE | 0x1BF
    )
}

fn decode_jit_opcode(addr: u32) -> (u32, u32) {
    let opcode_addr = skip_instruction_prefixes(addr);
    let opcode = read_jit_u8(opcode_addr);
    if opcode == 0x0F {
        (0x100 | read_jit_u8(opcode_addr + 1) as u32, opcode_addr + 2)
    }
    else {
        (opcode as u32, opcode_addr + 1)
    }
}

fn group_alu_is_full_overwrite(group: u8) -> bool {
    matches!(group, 0 | 1 | 4 | 5 | 6 | 7)
}

fn classify_flag_class(addr: u32) -> FlagClass {
    let (opcode, operand_addr) = decode_jit_opcode(addr);
    // Read the byte after the opcode; only meaningful for opcodes that actually have a ModRM.
    // For no-ModRM opcodes (imm/reg-encoded/NOP) the branches below don't consult it.
    let modrm = read_jit_u8(operand_addr);
    let reg_only = modrm & 0xC0 == 0xC0;

    match opcode {
        // --- Full flag overwriters: ADD/OR/AND/SUB/XOR/CMP r/m<->reg, TEST r/m,reg ---
        // Register-only forms can't fault before overwriting flags; memory forms can.
        0x00..=0x03 | 0x08..=0x0B | 0x20..=0x23 | 0x28..=0x2B | 0x30..=0x33
        | 0x38..=0x3B | 0x84 | 0x85 => FlagClass::Overwrite { non_faulting: reg_only },

        // Accumulator-immediate ALU/TEST (no ModRM, no memory) — always non-faulting.
        0x04 | 0x05 | 0x0C | 0x0D | 0x24 | 0x25 | 0x2C | 0x2D | 0x34 | 0x35
        | 0x3C | 0x3D | 0xA8 | 0xA9 => FlagClass::Overwrite { non_faulting: true },

        // Group 1 ALU immediates: /0 ADD /1 OR /4 AND /5 SUB /6 XOR /7 CMP overwrite;
        // /2 ADC /3 SBB read CF → Stop.
        0x80 | 0x81 | 0x82 | 0x83 => {
            if group_alu_is_full_overwrite((modrm >> 3) & 7) {
                FlagClass::Overwrite { non_faulting: reg_only }
            }
            else {
                FlagClass::Stop
            }
        },

        // Group 3 /0 TEST imm overwrites; /2 NOT doesn't touch flags but other /n
        // (NEG/MUL/IMUL/DIV/IDIV) set them in special ways → Stop for everything but /0.
        0xF6 | 0xF7 => {
            if (modrm >> 3) & 7 == 0 {
                FlagClass::Overwrite { non_faulting: reg_only }
            }
            else {
                FlagClass::Stop
            }
        },

        // --- Flag-neutral, non-faulting (register-only forms only; memory forms can #PF) ---
        0x88 | 0x89 | 0x8A | 0x8B => if reg_only { FlagClass::NeutralNoFault } else { FlagClass::Stop }, // MOV r/m<->reg
        0x8D => FlagClass::NeutralNoFault,                                                               // LEA (no deref, no flags)
        0xB0..=0xBF => FlagClass::NeutralNoFault,                                                        // MOV reg, imm
        0xC6 | 0xC7 => if reg_only { FlagClass::NeutralNoFault } else { FlagClass::Stop },               // MOV r/m, imm
        0x90 => FlagClass::NeutralNoFault,                                                               // NOP
        0x1B6 | 0x1B7 | 0x1BE | 0x1BF => if reg_only { FlagClass::NeutralNoFault } else { FlagClass::Stop }, // MOVZX/MOVSX

        _ => FlagClass::Stop,
    }
}

fn instruction_end(cpu: &CpuContext, addr: u32) -> u32 {
    let mut step_cpu = cpu.clone();
    step_cpu.eip = addr;
    analysis::analyze_step(&mut step_cpu);
    step_cpu.eip
}

// How far to look ahead for the next flag-overwriter before giving up (bounded so compile time
// stays predictable; pointer-chase prologues rarely have long flag-neutral runs).
const FLAG_LIVENESS_WALK_LIMIT: u32 = 8;

// Continues the flag-liveness walk from `addr_in` (inside `block`, which ends at
// `block.end_addr`) onward. `origin_addr` is the address of the original flag-overwriting
// instruction we're trying to elide — fixed for the whole (possibly cross-block) walk, used only
// as a wraparound sanity guard, same as in the original single-block version.
//
// When the walk runs off the end of `block` still undecided, it does NOT stop there: the
// compiled module already knows this block's successor edge(s) exactly (BasicBlockType's
// next_block_addr / next_block_branch_taken_addr are resolved at compile time from the real CFG,
// not profiled/speculative), so we keep walking into the sole Normal successor. Only Normal
// reaches this point in practice: the block-discovery loop's only way to end a block WITHOUT a
// real control-flow instruction is the artificial merge-split for Normal (jit.rs, discovery loop
// — `basic_blocks.contains_key(&current_address)` cuts the block at a plain non-branching
// instruction because another path already made that address a block entry). ConditionalJump has
// no equivalent: it is only ever created from an actually-decoded Jcc (AnalysisType::Jump
// {condition: Some(_)}), so `block.last_instruction_addr` is always that Jcc — and since Jcc
// necessarily reads flags, classify_flag_class's Stop for it fires during the walk above, before
// `addr` can reach `block.end_addr`. So the ConditionalJump arm below is unreachable by
// construction, not just untested — see its comment.
fn flags_dead_from_addr(
    cpu: &CpuContext,
    origin_addr: u32,
    addr_in: u32,
    block: &BasicBlock,
    basic_blocks: &HashMap<u32, BasicBlock>,
    loop_heads: &HashSet<u32>,
    steps: &mut u32,
) -> bool {
    let mut addr = addr_in;
    while addr > origin_addr && addr < block.end_addr && *steps < FLAG_LIVENESS_WALK_LIMIT {
        match classify_flag_class(addr) {
            // A faulting overwriter could #PF before overwriting, and the fault frame would need the
            // (now elided) architectural flags — so only a non-faulting overwriter proves dead.
            FlagClass::Overwrite { non_faulting: true } => {
                if !codegen_dry_run() {
                    profiler::stat_increment_always(stat::DEAD_FLAG_ELIDED);
                }
                return true;
            },
            FlagClass::Overwrite { non_faulting: false } => return false,
            FlagClass::NeutralNoFault => {
                addr = instruction_end(cpu, addr);
                *steps += 1;
            },
            FlagClass::Stop => return false,
        }
    }

    if addr != block.end_addr || *steps >= FLAG_LIVENESS_WALK_LIMIT {
        // Either resolved to false already (Stop / faulting overwriter) or ran out of budget.
        return false;
    }

    match &block.ty {
        BasicBlockType::Normal { next_block_addr: Some(next), .. } => match basic_blocks.get(next) {
            // A loop head carries the loop-safety exit (JIT_USE_LOOP_SAFETY), which leaves the
            // MODULE before the successor's first instruction runs. The guest's flags are
            // architectural at that exit, so an overwriter beyond this edge does not make the
            // current instruction's flags dead — control can be gone before it ever runs. This
            // is the only exit a fallthrough edge can reach without executing an instruction;
            // every other module exit sits after a terminator, which the walk already stops on.
            Some(_) if loop_heads.contains(next) => false,
            Some(next_block) => flags_dead_from_addr(
                cpu, origin_addr, *next, next_block, basic_blocks, loop_heads, steps,
            ),
            // Successor isn't part of this compiled module (e.g. not yet discovered) — can't
            // prove anything about it, so don't elide.
            None => false,
        },
        BasicBlockType::ConditionalJump { .. } => {
            // Unreachable by construction (see the walk's doc comment above): a
            // ConditionalJump block always ends on a real Jcc, and Jcc always reads flags, so
            // the while-loop above always resolves via Stop before addr can reach
            // block.end_addr. Canary, not a load-bearing check — debug_assert! is compiled out
            // in release, zero cost. If block-discovery ever changes so a ConditionalJump block
            // can end elsewhere, this fires instead of silently mis-proving flags dead across a
            // branch we never actually evaluated.
            dbg_assert!(
                false,
                "flags_dead_from_addr: ConditionalJump reached block.end_addr — should be \
                 unreachable, its terminating Jcc always resolves via Stop first"
            );
            false
        },
        // AbsoluteEip / Exit (no statically known successor) or a partially-unresolved
        // Normal edge (e.g. target crosses into an unmapped page): stop here, same as the
        // original single-block behavior.
        _ => false,
    }
}

fn fault_mat_step(addr: u32) -> Option<(bool, u8)> {
    let (opcode, operand_addr) = decode_jit_opcode(addr);
    let modrm = read_jit_u8(operand_addr);
    let reg_only = modrm & 0xC0 == 0xC0;
    let r = modrm >> 3 & 7;
    let rm = modrm & 7;
    let b8 = |x: u8| 1u8 << (x & 3);
    let b32 = |x: u8| 1u8 << x;
    match opcode {
        0x88 => Some((!reg_only, if reg_only { b8(rm) } else { 0 })),
        0x89 => Some((!reg_only, if reg_only { b32(rm) } else { 0 })),
        0x8A => Some((!reg_only, b8(r))),
        0x8B => Some((!reg_only, b32(r))),
        0x8D if !reg_only => Some((false, b32(r))),
        0xB0..=0xB7 => Some((false, b8(opcode as u8 & 7))),
        0xB8..=0xBF => Some((false, b32(opcode as u8 & 7))),
        0xC6 if r == 0 => Some((!reg_only, if reg_only { b8(rm) } else { 0 })),
        0xC7 if r == 0 => Some((!reg_only, if reg_only { b32(rm) } else { 0 })),
        0x90 => Some((false, 0)),
        0x1B6 | 0x1B7 | 0x1BE | 0x1BF => Some((!reg_only, b32(r))),
        _ => None,
    }
}

fn flags_dead_through_faults(cpu: &CpuContext, current_addr: u32, block: &BasicBlock) -> Option<(u32, u8)> {
    if !matches!(classify_flag_class(current_addr), FlagClass::Overwrite { .. }) {
        return None;
    }
    let mut addr = instruction_end(cpu, current_addr);
    let mut clobber = 0u8;
    let mut faults = false;
    let mut steps = 0;
    while addr > current_addr && addr < block.end_addr && steps < FLAG_LIVENESS_WALK_LIMIT {
        if let FlagClass::Overwrite { non_faulting } = classify_flag_class(addr) {
            return if faults || !non_faulting { Some((addr, clobber)) } else { None };
        }
        let (f, w) = fault_mat_step(addr)?;
        faults |= f;
        clobber |= w;
        addr = instruction_end(cpu, addr);
        steps += 1;
    }
    None
}

fn read_jit_u32(addr: u32) -> u32 {
    read_jit_u8(addr) as u32
        | (read_jit_u8(addr + 1) as u32) << 8
        | (read_jit_u8(addr + 2) as u32) << 16
        | (read_jit_u8(addr + 3) as u32) << 24
}

fn flags_mat_recipe(ctx: &JitContext, addr: u32, clobber: u8) -> Option<PendingFlags> {
    use crate::wasmgen::wasm_builder::{FlagRecon, RECON_ADD, RECON_AND, RECON_SUB};
    if !ctx.cpu.state_flags.is_32() {
        return None;
    }
    #[derive(PartialEq, Clone, Copy)]
    enum K {
        Add,
        Sub,
        Cmp,
        Logic,
        Test,
    }
    let alu = |g: u8| match g {
        0 => Some(K::Add),
        1 | 4 | 6 => Some(K::Logic),
        5 => Some(K::Sub),
        7 => Some(K::Cmp),
        _ => None,
    };
    let op = read_jit_u8(addr);
    let modrm = read_jit_u8(addr + 1);
    let reg_only = modrm & 0xC0 == 0xC0;
    let (k, d, s_reg, imm): (K, u8, Option<u8>, i32) = match op {
        0x01 | 0x09 | 0x21 | 0x29 | 0x31 | 0x39 if reg_only => {
            (alu(op >> 3)?, modrm & 7, Some(modrm >> 3 & 7), 0)
        },
        0x85 if reg_only => (K::Test, modrm & 7, Some(modrm >> 3 & 7), 0),
        0x03 | 0x0B | 0x23 | 0x2B | 0x33 | 0x3B if reg_only => {
            (alu(op >> 3)?, modrm >> 3 & 7, Some(modrm & 7), 0)
        },
        0x05 | 0x0D | 0x25 | 0x2D | 0x35 | 0x3D => (alu(op >> 3)?, 0, None, read_jit_u32(addr + 1) as i32),
        0xA9 => (K::Test, 0, None, read_jit_u32(addr + 1) as i32),
        0x81 if reg_only => (alu(modrm >> 3 & 7)?, modrm & 7, None, read_jit_u32(addr + 2) as i32),
        0x83 if reg_only => (alu(modrm >> 3 & 7)?, modrm & 7, None, read_jit_u8(addr + 2) as i8 as i32),
        0xF7 if reg_only && modrm >> 3 & 7 == 0 => (K::Test, modrm & 7, None, read_jit_u32(addr + 2) as i32),
        _ => return None,
    };
    if clobber & (1 << d) != 0 {
        return None;
    }
    if let Some(s) = s_reg {
        if clobber & (1 << s) != 0 || s == d && (k == K::Add || k == K::Sub) {
            return None;
        }
    }
    let dl = ctx.register_locals[d as usize].idx();
    let src = |op: u8| -> (Option<(u8, u8)>, Option<(i32, u8)>) {
        match s_reg {
            Some(s) => (Some((ctx.register_locals[s as usize].idx(), op)), None),
            None => (None, Some((imm, op))),
        }
    };
    let plain = FlagRecon { a: dl, b: None, k: None };
    let with = |op: u8| {
        let (b, kk) = src(op);
        FlagRecon { a: dl, b, k: kk }
    };
    let logic_changed = cpu::FLAGS_ALL & !cpu::FLAG_CARRY & !cpu::FLAG_OVERFLOW & !cpu::FLAG_ADJUST;
    let logic_clear = cpu::FLAG_CARRY | cpu::FLAG_OVERFLOW | cpu::FLAG_ADJUST;
    Some(match k {
        K::Add => PendingFlags { op1: Some(with(RECON_SUB)), result: plain, size: cpu::OPSIZE_32, changed: cpu::FLAGS_ALL, clear: 0 },
        K::Sub => PendingFlags {
            op1: Some(with(RECON_ADD)),
            result: plain,
            size: cpu::OPSIZE_32,
            changed: cpu::FLAGS_ALL | cpu::FLAG_SUB,
            clear: 0,
        },
        K::Cmp => PendingFlags {
            op1: Some(plain),
            result: with(RECON_SUB),
            size: cpu::OPSIZE_32,
            changed: cpu::FLAGS_ALL | cpu::FLAG_SUB,
            clear: 0,
        },
        K::Logic => PendingFlags { op1: None, result: plain, size: cpu::OPSIZE_32, changed: logic_changed, clear: logic_clear },
        K::Test => PendingFlags {
            op1: None,
            result: if s_reg == Some(d) { plain } else { with(RECON_AND) },
            size: cpu::OPSIZE_32,
            changed: logic_changed,
            clear: logic_clear,
        },
    })
}

fn should_elide_current_flags(
    cpu: &CpuContext,
    current_addr: u32,
    block: &BasicBlock,
    basic_blocks: &HashMap<u32, BasicBlock>,
    loop_heads: &HashSet<u32>,
) -> bool {
    if !dead_flag_elision_enabled() {
        return false;
    }
    // The current instruction must itself fully overwrite the flags — only then is there a flag
    // computation to skip (the elision-aware emitters fire on these opcodes).
    if !matches!(classify_flag_class(current_addr), FlagClass::Overwrite { .. }) {
        return false;
    }
    if !codegen_dry_run() {
        profiler::stat_increment_always(stat::DEAD_FLAG_ELISION_CANDIDATE);
    }

    // Walk forward, skipping flag-neutral non-faulting instructions, until the flags are proven
    // dead (a non-faulting full overwriter reached first) or possibly-live (a reader / partial /
    // faulting / control-flow instruction, a dead end at module scope, or the step limit).
    let addr = instruction_end(cpu, current_addr);
    let mut steps = 0;
    flags_dead_from_addr(cpu, current_addr, addr, block, basic_blocks, loop_heads, &mut steps)
}

pub fn jit_find_cache_entry(phys_address: u32, state_flags: CachedStateFlags) -> CachedCode {
    // TODO: dedup with jit_find_cache_entry_in_page?
    // NOTE: This is currently only used for invariant/missed-entry-point checking
    let ctx = get_jit_state();

    match ctx.pages.get(&Page::page_of(phys_address)) {
        Some(PageInfo {
            wasm_table_index,
            state_flags: s,
            entry_points,
            hidden_wasm_table_indices: _,
        }) => {
            if *s == state_flags {
                let page_offset = phys_address as u16 & 0xFFF;
                if let Some(&(_, initial_state)) =
                    entry_points.iter().find(|(p, _)| p == &page_offset)
                {
                    return CachedCode {
                        wasm_table_index: *wasm_table_index,
                        initial_state,
                    };
                }
            }
        },
        None => {},
    }

    return CachedCode::NONE;
}

#[no_mangle]
pub fn jit_find_cache_entry_in_page(
    virt_address: u32,
    wasm_table_index: WasmTableIndex,
    state_flags: u32,
) -> i32 {
    // TODO: generate code for this
    profiler::stat_increment(stat::INDIRECT_JUMP);
    if dispatch_stats_enabled() {
        profiler::stat_increment_always(stat::ABSEIP_DISPATCH);
    }

    let state_flags = CachedStateFlags::of_u32(state_flags);

    // DOD SoA lookup (no pointer chase; stale-generation units self-deopt on entry).
    let meta = dispatch_meta_get(virt_address >> 12);
    if meta != 0
        && dispatch_meta_state_flags(meta) == state_flags.to_u32()
        && dispatch_meta_table_index(meta) == wasm_table_index.to_u16()
    {
        let unit_state = dispatch_state_lookup(meta, virt_address);
        if unit_state != u16::MAX {
            return unit_state.into();
        }
    }

    profiler::stat_increment(stat::INDIRECT_JUMP_NO_ENTRY);

    // Block-chaining: an indirect jmp/call (AbsoluteEip) whose target is not in this
    // module → real exit to main_loop. eip was computed at runtime, so not statically chainable.
    if dispatch_stats_enabled() {
        profiler::stat_increment_always(stat::MODULE_EXIT_INDIRECT);
    }

    return -1;
}

/// Account a CHAINED module entry.
///
/// A chained edge jumps module→module without passing through `cycle_internal`, the only
/// place `jit_tier2_note_execution` runs, so without this a large share of module entries is
/// invisible to the diagnostic `MODULE_ENTRY_TOTALS` census.
///
/// Retired-instruction promotion is accounted separately by the generated activation exit
/// (or folded into the cross-module chain lookup helpers) and queued for the next safe drain.
#[inline]
unsafe fn chain_note_execution(packed: i32) {
    // Stride sampling. The accounting itself is two scattered 64K-array read-modify-writes
    // plus a u64 add, and it runs on EVERY chained dispatch — ~20M/s in a vtable-dispatch
    // title, which measured as 1.5% of the whole worker thread purely to feed a counter.
    // The entry census is diagnostic rather than a promotion signal. Sampling makes
    // MODULE_ENTRY_TOTALS approximate as a per-slot execution weight (dbg.jitTierStats),
    // quantized to the stride but still unbiased. Stride 1 restores exact census data.
    let tick = CHAIN_NOTE_TICK.wrapping_add(1);
    CHAIN_NOTE_TICK = tick;
    if tick & CHAIN_NOTE_MASK != 0 {
        return;
    }

    let idx = (packed >> 16) - cpu::WASM_TABLE_OFFSET as i32;
    if idx < 0 || idx > u16::MAX as i32 {
        return;
    }
    let credit = CHAIN_NOTE_MASK + 1;
    TIER2_CHAIN_ENTRIES += credit as u64;
    if !JIT_CHAIN_TIER2_ACCOUNTING {
        return;
    }
    tier2_count_entry_by(idx as u16, credit);
}

/// Direct known-successor chaining. The generated caller has already committed
/// registers, EIP, and its local instruction count before entering this helper.
/// A hit returns the packed (table_slot << 16 | unit_state) target convention;
/// every miss preserves the stock module-exit path.
#[no_mangle]
pub unsafe fn jit_find_cache_entry_for_chaining(
    state_flags: u32,
    current_wasm_table_index: u32,
    retired: u32,
) -> i32 {
    // Chained activations do not pass cycle_internal, so credit this activation
    // before either the tail-call or fallback exit. The caller resets its local
    // counter immediately after this call, preventing a miss from double-counting.
    tier2_note_retired_gated(current_wasm_table_index, retired);

    // Match do_many_cycles_native's full hypercall quantum. In particular,
    // limit==0 is the urgent-exit signal and must never be chained past.
    let limit = hypercall::read_cycle_limit();
    let elapsed = (*global_pointers::instruction_counter)
        .wrapping_sub(cpu::jit_cycle_start_instruction_counter);
    if limit == 0 || elapsed >= limit || *global_pointers::in_hlt {
        if dispatch_stats_enabled() {
            profiler::stat_increment_always(stat::MODULE_EXIT_CHAINABLE);
            profiler::stat_increment_always(stat::MODULE_CHAIN_BUDGET_EXIT);
        }
        return -1;
    }

    let virt_address = *global_pointers::instruction_pointer as u32;
    let state_flags = CachedStateFlags::of_u32(state_flags);
    let meta = dispatch_meta_get(virt_address >> 12);
    if meta != 0 && dispatch_meta_state_flags(meta) == state_flags.to_u32() {
        let unit_state = dispatch_state_lookup(meta, virt_address);
        if unit_state != u16::MAX {
            // Keep the optional wrong-entry detector effective on this new
            // dispatch path. Production mode is a zero-lock straight DOD lookup.
            let verified = if !wrong_entry_verify_enabled() {
                true
            }
            else {
                match cpu::translate_address_read_no_side_effects(virt_address as i32) {
                    Ok(phys) => jit_verify_dispatch_entry(
                        phys,
                        state_flags,
                        dispatch_meta_table_index(meta),
                        unit_state,
                        virt_address,
                        true,
                    ),
                    Err(()) => false,
                }
            };
            if verified || !wrong_entry_refuse() {
                if dispatch_stats_enabled() {
                    profiler::stat_increment_always(stat::MODULE_CHAINED_EDGE);
                }
                let table_slot =
                    dispatch_meta_table_index(meta) as i32 + cpu::WASM_TABLE_OFFSET as i32;
                let packed = table_slot << 16 | unit_state as i32;
                chain_note_execution(packed);
                return packed;
            }
        }
    }

    if dispatch_stats_enabled() {
        profiler::stat_increment_always(stat::MODULE_EXIT_CHAINABLE);
        profiler::stat_increment_always(stat::MODULE_CHAIN_MISS);
    }
    -1
}

/// RET/AbsoluteEip dynamic chaining: budget-guarded tlb_code lookup at the runtime eip,
/// returning the packed (table_slot << 16 | unit_state) target convention, with its own
/// RET_CHAIN_HIT/RET_CHAIN_MISS stats.
#[no_mangle]
pub unsafe fn jit_find_cache_entry_for_dynamic_chaining(
    state_flags: u32,
    current_wasm_table_index: u32,
    retired: u32,
) -> i32 {
    // This helper already sits on every successful/failed dynamic chain attempt. Fold
    // retired accounting into it instead of adding a second cross-module wasm call to
    // the hottest edge. The generated caller resets its local counter after this call.
    tier2_note_retired_gated(current_wasm_table_index, retired);
    // same quantum as do_many_cycles_native (limit==0 urgent exit and in_hlt still bail) —
    // this is what keeps the async-park/spin-loop invariant: an urgent
    // exit request zeroes the budget, so we never chain past it.
    let limit = hypercall::read_cycle_limit();
    let elapsed = (*global_pointers::instruction_counter)
        .wrapping_sub(cpu::jit_cycle_start_instruction_counter);

    if limit == 0 || elapsed >= limit || *global_pointers::in_hlt {
        if dispatch_stats_enabled() {
            profiler::stat_increment_always(stat::RET_CHAIN_MISS);
            profiler::stat_increment_always(stat::RET_CHAIN_BUDGET);
        }
        return -1;
    }

    let virt_address = *global_pointers::instruction_pointer as u32;

    // B1b: direct-mapped memo probe. An entry is valid only if its epoch is current —
    // any table-slot free or code-TLB eviction since the fill bumps the epoch and
    // invalidates everything (see RET_CACHE).
    let cache_idx = ret_cache_index(virt_address);
    let cached = RET_CACHE[cache_idx];
    if cached.eip == virt_address
        && cached.flags == state_flags
        && cached.packed >= 0
        && cached.epoch == RET_CACHE_EPOCH
    {
        // Wrong-entry detector (idx 24; OFF by default): a memo hit bypasses
        // DISPATCH_META entirely, so verify the cached packed target against a fresh
        // meta resolution; overwrite staleness (live older module) is counted as
        // stale-live and is benign — same guest bytes.
        if !wrong_entry_verify_enabled() {
            if dispatch_stats_enabled() {
                profiler::stat_increment_always(stat::RET_CHAIN_HIT);
                profiler::stat_increment_always(stat::RET_MEMO_HIT);
            }
            chain_note_execution(cached.packed);
            return cached.packed;
        }
        let meta = dispatch_meta_get(virt_address >> 12);
        let fresh = if meta != 0
            && dispatch_meta_state_flags(meta) == state_flags
        {
            let st = dispatch_state_lookup(meta, virt_address);
            if st != u16::MAX {
                (dispatch_meta_table_index(meta) as i32 + cpu::WASM_TABLE_OFFSET as i32) << 16
                    | st as i32
            }
            else {
                -1
            }
        }
        else {
            -1
        };
        if fresh == cached.packed {
            if dispatch_stats_enabled() {
                profiler::stat_increment_always(stat::RET_CHAIN_HIT);
            }
            chain_note_execution(cached.packed);
            return cached.packed;
        }
        RET_MEMO_MISMATCH += 1;
        // Classify the stale target: a LIVE module (primary or hidden) is benign
        // overwrite-staleness — same guest bytes, older module. A dead/recycled slot
        // is genuine wrong-code dispatch.
        let stale_idx = ((cached.packed >> 16) - cpu::WASM_TABLE_OFFSET as i32) as u16;
        let target = WasmTableIndex(stale_idx);
        let live = {
            let ctx = get_jit_state();
            ctx.pages.values().any(|info| {
                info.wasm_table_index == target
                    || info.hidden_wasm_table_indices.contains(&target)
            })
        };
        if live {
            RET_MEMO_STALE_LIVE += 1;
        }
        else {
            RET_MEMO_STALE_DEAD += 1;
        }
        if RET_MEMO_MISMATCH <= 8 {
            wrong_entry_ring_push([virt_address, cached.packed as u32, fresh as u32, 2]);
        }
        dbg_log!(
            "RET-MEMO-MISMATCH eip={:x} cached={:x} fresh={:x} staleTargetLive={}",
            virt_address,
            cached.packed,
            fresh,
            live
        );
        if !wrong_entry_refuse() {
            // Passive: preserve stock behavior exactly — dispatch the stale target.
            if dispatch_stats_enabled() {
                profiler::stat_increment_always(stat::RET_CHAIN_HIT);
            }
            chain_note_execution(cached.packed);
            return cached.packed;
        }
        RET_CACHE[cache_idx].packed = -1;
    }

    if dispatch_stats_enabled() {
        // Conflict vs cold: a CURRENT-epoch entry for another eip is a slot the memo owned
        // and lost (capacity/conflict); anything else never held a usable entry.
        profiler::stat_increment_always(if cached.packed >= 0 && cached.epoch == RET_CACHE_EPOCH {
            stat::RET_MEMO_ALIAS
        }
        else {
            stat::RET_MEMO_COLD
        });
    }

    let raw_state_flags = state_flags;
    let state_flags = CachedStateFlags::of_u32(state_flags);

    // DOD SoA lookup (no pointer chase). Generation staleness is handled by the
    // unit's own prologue guard (self-deopt on entry), and a deopt/free bumps
    // RET_CACHE_EPOCH via free_wasm_table_index — so unlike the old Box walk, the
    // memo may now cache EVERY unit: there is no lookup-time generation check left
    // for it to skip.
    let meta = dispatch_meta_get(virt_address >> 12);
    if meta != 0 && dispatch_meta_state_flags(meta) == state_flags.to_u32() {
        let unit_state = dispatch_state_lookup(meta, virt_address);
        if unit_state != u16::MAX {
            // Wrong-entry detector (idx 24; OFF by default): re-verify the meta-resolved
            // target against ctx.pages before tail-calling into it.
            let verified = if !wrong_entry_verify_enabled() {
                true
            }
            else {
                match cpu::translate_address_read_no_side_effects(virt_address as i32) {
                    Ok(phys) => jit_verify_dispatch_entry(
                        phys,
                        state_flags,
                        dispatch_meta_table_index(meta),
                        unit_state,
                        virt_address,
                        true,
                    ),
                    Err(()) => false,
                }
            };
            if verified || !wrong_entry_refuse() {
                if dispatch_stats_enabled() {
                    profiler::stat_increment_always(stat::RET_CHAIN_HIT);
                    profiler::stat_increment_always(stat::RET_META_HIT);
                }

                let table_slot =
                    dispatch_meta_table_index(meta) as i32 + cpu::WASM_TABLE_OFFSET as i32;
                let packed = table_slot << 16 | unit_state as i32;
                RET_CACHE[cache_idx] = RetMemo {
                    eip: virt_address,
                    flags: raw_state_flags,
                    packed,
                    epoch: RET_CACHE_EPOCH,
                };
                chain_note_execution(packed);
                return packed;
            }
        }
    }

    if dispatch_stats_enabled() {
        profiler::stat_increment_always(stat::RET_CHAIN_MISS);
    }
    -1
}

pub type FixedHasher = std::hash::BuildHasherDefault<std::collections::hash_map::DefaultHasher>;

struct JoinBudget {
    enabled: bool,
    // pages admitted past the page cap by hot-edge joins
    extra: u32,
    // pages admitted by hot-edge joins at all
    pages: u32,
}
static mut LAST_COMPILE_JOINED_PAGES: Vec<Page> = Vec::new();

// Set only while a function unit is being walked and emitted: the walk stays on these pages,
// takes no entry points from the page JIT, and the emitter leaves through plain exits.
static mut UNIT_WALK_PAGES: Option<HashSet<Page, FixedHasher>> = None;
fn unit_walk_pages() -> Option<&'static HashSet<Page, FixedHasher>> {
    unsafe { (*std::ptr::addr_of!(UNIT_WALK_PAGES)).as_ref() }
}

fn jit_find_basic_blocks(
    ctx: &mut JitState,
    entry_points: HashSet<i32>,
    cpu: CpuContext,
    seed: bool,
) -> Vec<BasicBlock> {
    fn follow_jump(
        virt_target: i32,
        ctx: &mut JitState,
        pages: &mut HashSet<Page>,
        page_blacklist: &mut HashSet<Page>,
        max_pages: u32,
        marked_as_entry: &mut HashSet<i32>,
        to_visit_stack: &mut Vec<i32>,
        from: Option<Page>,
        join: &mut JoinBudget,
    ) -> Option<u32> {
        if !page_tails_enabled() && is_near_end_of_page(virt_target as u32) {
            return None;
        }
        let phys_target = match cpu::translate_address_read_no_side_effects(virt_target) {
            Err(()) => {
                dbg_log!("Not analysing {:x} (page not mapped)", virt_target);
                return None;
            },
            Ok(t) => t,
        };

        let phys_page = Page::page_of(phys_target);

        if let Some(allowed) = unit_walk_pages() {
            if !allowed.contains(&phys_page) {
                return None;
            }
            if pages.is_empty() {
                marked_as_entry.insert(virt_target);
            }
            pages.insert(phys_page);
            to_visit_stack.push(virt_target);
            return Some(phys_target);
        }

        // Never GROW a module INTO the thunk/callback/spin bucket (REGION_EXCLUDE_*):
        // stub pages are full of OUT traps and must stay standalone modules. This must
        // gate EVERY growth edge, not just profiled indirect targets — direct IAT-style
        // CALLs into stubs reached CALLBACK_STUB pages once the tier-2 page budget grew
        // past the default (fatal 0x3003).
        // `!pages.is_empty()` is load-bearing: the INITIAL entry points are seeded
        // through follow_jump with an empty page set — gating those blocks stub-page
        // modules from compiling at all (their dispatch then hits `unreachable` at the
        // stub EIP on the first execution, deterministic at boot).
        if !pages.is_empty()
            && region_target_excluded(virt_target as u32)
            && !pages.contains(&phys_page)
        {
            return None;
        }

        // A hot-edge join admits the page past the blacklist (it is compiled elsewhere) and past
        // the page cap, up to its own budget.
        let joining = join.enabled && hot_edge_regions_enabled()
            && !pages.contains(&phys_page)
            && from.map_or(false, |f| {
                ctx.region_joins.get(&f).map_or(false, |targets| targets.contains(&phys_page))
            })
            && (pages.len() < max_pages as usize || join.extra < unsafe { HOT_EDGE_EXTRA_PAGES });

        // `>=` (not `==`): a proper ceiling. Equivalent to the original for the
        // single-cap default path (growth is monotonic), but required so the cap
        // holds when region formation seeds the page set above the base cap.
        if !joining
            && (!pages.contains(&phys_page) && pages.len() as u32 >= max_pages
                || page_blacklist.contains(&phys_page))
        {
            return None;
        }

        if !pages.contains(&phys_page) {
            // page seen for the first time, handle entry points
            if let Some((hotness, entry_points)) = ctx.entry_points.get_mut(&phys_page) {
                let existing_entry_points = match ctx.pages.get(&phys_page) {
                    Some(PageInfo { entry_points, .. }) => {
                        HashSet::from_iter(entry_points.iter().map(|x| x.0))
                    },
                    None => HashSet::new(),
                };

                if !joining
                    && entry_points
                        .iter()
                        .all(|entry_point| existing_entry_points.contains(entry_point))
                {
                    page_blacklist.insert(phys_page);
                    return None;
                }

                // XXX: Remove this paragraph
                //let old_length = entry_points.len();
                //entry_points.extend(existing_entry_points);
                //dbg_assert!(
                //    entry_points.union(&existing_entry_points).count() == entry_points.len()
                //);

                *hotness = 0;

                for &addr_low in entry_points.iter() {
                    let addr = virt_target & !0xFFF | addr_low as i32;
                    to_visit_stack.push(addr);
                    marked_as_entry.insert(addr);
                }
            }
            else {
                // no entry points: ignore this page?
                page_blacklist.insert(phys_page);
                return None;
            }

            if joining {
                if pages.len() as u32 >= max_pages {
                    join.extra += 1;
                }
                join.pages += 1;
                unsafe { (*std::ptr::addr_of_mut!(LAST_COMPILE_JOINED_PAGES)).push(phys_page) };
            }
            pages.insert(phys_page);
            dbg_assert!(pages.len() as u32 <= max_pages + join.extra);
        }

        to_visit_stack.push(virt_target);
        Some(phys_target)
    }

    let mut to_visit_stack: Vec<i32> = Vec::new();
    let mut marked_as_entry: HashSet<i32> = HashSet::new();
    let mut basic_blocks: BTreeMap<u32, BasicBlock> = BTreeMap::new();
    let mut pages: HashSet<Page> = HashSet::new();
    let mut page_blacklist = HashSet::new();

    // B3 hotness tiering: a compilation whose entry lands on a tier-2-promoted page
    // gets the expanded budgets (more pages per module + deeper RET-speculation).
    let tier2 = !seed && ctx.tier2_pages.len() > 0
        && entry_points.iter().any(|&virt| {
            match cpu::translate_address_read_no_side_effects(virt) {
                Ok(phys) => ctx.tier2_pages.contains(&Page::page_of(phys)),
                Err(()) => false,
            }
        });

    // 16-bit doesn't work correctly, most likely due to instruction pointer wrap-around
    // When indirect regions are on, use the (larger) region page budget as the
    // compilation-wide cap so dispatchers can absorb hot targets. Non-dispatcher
    // modules rarely reach it (hot direct-jump chains are short); it stays far
    // below the global-MAX_PAGES=48 setting that OOM'd V8.
    let max_pages = if cpu.state_flags.is_32() && !seed {
        let base = if unsafe { JIT_INDIRECT_REGIONS } {
            unsafe { MAX_PAGES.max(JIT_INDIRECT_REGION_MAX_PAGES) }
        } else {
            unsafe { MAX_PAGES }
        };
        if tier2 { base.max(unsafe { TIER2_MAX_PAGES }) } else { base }
    } else {
        1
    };

    let mut join = JoinBudget { enabled: !seed, extra: 0, pages: 0 };
    unsafe { (*std::ptr::addr_of_mut!(LAST_COMPILE_JOINED_PAGES)).clear() };

    for virt_addr in entry_points {
        let ok = follow_jump(
            virt_addr,
            ctx,
            &mut pages,
            &mut page_blacklist,
            max_pages,
            &mut marked_as_entry,
            &mut to_visit_stack,
            None,
            &mut join,
        );
        dbg_assert!(ok.is_some());
        dbg_assert!(marked_as_entry.contains(&virt_addr));
    }

    let tails = page_tails_enabled();

    while let Some(to_visit) = to_visit_stack.pop() {
        let phys_addr = match cpu::translate_address_read_no_side_effects(to_visit) {
            Err(()) => {
                dbg_log!("Not analysing {:x} (page not mapped)", to_visit);
                continue;
            },
            Ok(phys_addr) => phys_addr,
        };

        if basic_blocks.contains_key(&phys_addr) {
            continue;
        }

        if !tails && is_near_end_of_page(phys_addr) {
            // Empty basic block, don't insert
            profiler::stat_increment(stat::COMPILE_CUT_OFF_AT_END_OF_PAGE);
            continue;
        }

        let mut current_address = phys_addr;
        let mut current_block = BasicBlock {
            addr: current_address,
            virt_addr: to_visit,
            last_instruction_addr: 0,
            end_addr: 0,
            ty: BasicBlockType::Exit,
            is_entry_block: false,
            has_sti: false,
            number_of_instructions: 0,
            ret_speculation: Vec::new(),
            indirect_local_dispatch: Vec::new(),
        };
        loop {
            let addr_before_instruction = current_address;
            let mut cpu = &mut CpuContext {
                eip: current_address,
                ..cpu
            };
            let analysis = if tails {
                match analyze_step_within_page(&mut cpu) {
                    Some(analysis) => analysis,
                    None => {
                        let straddle_virt = (to_visit & !0xFFF) + (addr_before_instruction & 0xFFF) as i32;
                        let next_page = Page::page_of(addr_before_instruction + 0x1000);
                        let straddle = if page_straddle_enabled() && cpu.state_flags.is_32() {
                            straddle_analysis(addr_before_instruction, straddle_virt, &cpu)
                                .filter(|_| {
                                    !page_blacklist.contains(&next_page)
                                        && (pages.contains(&next_page) || (pages.len() as u32) < max_pages)
                                })
                        }
                        else {
                            None
                        };
                        match straddle {
                            Some(end) if current_block.number_of_instructions == 0 => {
                                pages.insert(next_page);
                                current_block.number_of_instructions = 1;
                                current_block.last_instruction_addr = addr_before_instruction;
                                current_block.end_addr = end;
                                let end_virt = straddle_virt + (end - addr_before_instruction) as i32;
                                current_block.ty = BasicBlockType::Normal {
                                    next_block_addr: follow_jump(
                                        end_virt,
                                        ctx,
                                        &mut pages,
                                        &mut page_blacklist,
                                        max_pages,
                                        &mut marked_as_entry,
                                        &mut to_visit_stack,
                                        Some(Page::page_of(phys_addr)),
                                        &mut join,
                                    ),
                                    jump_offset: 0,
                                    jump_offset_is_32: true,
                                };
                            },
                            Some(_) => {
                                to_visit_stack.push(straddle_virt);
                                current_block.ty = BasicBlockType::Normal {
                                    next_block_addr: Some(addr_before_instruction),
                                    jump_offset: 0,
                                    jump_offset_is_32: true,
                                };
                            },
                            None => {
                                // Straddles the page end: the block ends before it, the interpreter
                                // runs it with the real two-page fetch.
                                profiler::stat_increment(stat::COMPILE_CUT_OFF_AT_END_OF_PAGE);
                            },
                        }
                        break;
                    },
                }
            }
            else {
                analysis::analyze_step(&mut cpu)
            };
            let has_next_instruction = !analysis.no_next_instruction;
            current_address = cpu.eip;

            // False only in page-tail mode, for an instruction ending exactly at the page end:
            // what follows it is on another page and must not be analysed as part of this one.
            let next_on_page =
                Page::page_of(current_address) == Page::page_of(addr_before_instruction);
            dbg_assert!(Page::page_of(current_address - 1) == Page::page_of(addr_before_instruction));
            let current_virt_addr = (to_visit & !0xFFF)
                + page_offset_of_end(addr_before_instruction, current_address);

            if analysis.ty == AnalysisType::STI
                && (is_near_end_of_page(current_address) || !next_on_page)
            {
                // cut off before the STI so that it is handled by interpreted mode
                profiler::stat_increment(stat::COMPILE_CUT_OFF_AT_END_OF_PAGE);
                break;
            }

            current_block.number_of_instructions += 1;
            current_block.last_instruction_addr = addr_before_instruction;
            current_block.end_addr = current_address;

            match analysis.ty {
                AnalysisType::Normal | AnalysisType::STI => {
                    dbg_assert!(has_next_instruction);
                    dbg_assert!(!analysis.absolute_jump);

                    if current_block.has_sti {
                        // Convert next instruction after STI (i.e., the current instruction) into block boundary

                        if next_on_page {
                            marked_as_entry.insert(current_virt_addr);
                            to_visit_stack.push(current_virt_addr);
                        }

                        break;
                    }

                    if analysis.ty == AnalysisType::STI {
                        dbg_assert!(
                            !is_near_end_of_page(current_address),
                            "should be handled above"
                        );

                        current_block.has_sti = true;
                    }
                    else {
                        // Only split non-STI blocks (one instruction needs to run after STI before
                        // handle_irqs may be called)

                        if next_on_page && basic_blocks.contains_key(&current_address) {
                            dbg_assert!(tails || !is_near_end_of_page(current_address));
                            current_block.ty = BasicBlockType::Normal {
                                next_block_addr: Some(current_address),
                                jump_offset: 0,
                                jump_offset_is_32: true,
                            };
                            break;
                        }
                    }
                },
                AnalysisType::Jump {
                    condition: Some(_),
                    ..
                } if cond_skip_enabled()
                    && next_on_page
                    && cond_skip_at(addr_before_instruction) => {},
                AnalysisType::Jump {
                    offset,
                    is_32,
                    condition: Some(condition),
                } => {
                    dbg_assert!(!analysis.absolute_jump);
                    // conditional jump: continue at next and continue at jump target

                    let jump_target = if is_32 {
                        current_virt_addr + offset
                    }
                    else {
                        cpu.cs_offset as i32
                            + (current_virt_addr - cpu.cs_offset as i32 + offset & 0xFFFF)
                    };

                    dbg_assert!(has_next_instruction);
                    if next_on_page {
                        to_visit_stack.push(current_virt_addr);
                    }

                    let next_block_addr = if !next_on_page
                        || !tails && is_near_end_of_page(current_address)
                    {
                        None
                    }
                    else {
                        Some(current_address)
                    };

                    current_block.ty = BasicBlockType::ConditionalJump {
                        next_block_addr,
                        next_block_branch_taken_addr: follow_jump(
                            jump_target,
                            ctx,
                            &mut pages,
                            &mut page_blacklist,
                            max_pages,
                            &mut marked_as_entry,
                            &mut to_visit_stack,
                            Some(Page::page_of(phys_addr)),
                            &mut join,
                        ),
                        condition,
                        jump_offset: offset,
                        jump_offset_is_32: is_32,
                    };

                    break;
                },
                AnalysisType::Jump {
                    offset,
                    is_32,
                    condition: None,
                } => {
                    dbg_assert!(!analysis.absolute_jump);
                    // non-conditional jump: continue at jump target

                    let jump_target = if is_32 {
                        current_virt_addr + offset
                    }
                    else {
                        cpu.cs_offset as i32
                            + (current_virt_addr - cpu.cs_offset as i32 + offset & 0xFFFF)
                    };

                    if has_next_instruction && next_on_page {
                        // Execution will eventually come back to the next instruction (CALL)
                        marked_as_entry.insert(current_virt_addr);
                        to_visit_stack.push(current_virt_addr);
                    }

                    if has_next_instruction
                        && is_32
                        && cpu.ssize_32()
                        && cpu.cs_offset == 0
                        && memory::read8(addr_before_instruction) == 0xE8
                        && unsafe { ftol_call_site_candidate(jump_target) }
                    {
                        let next_block_addr = if !next_on_page
                            || !tails && is_near_end_of_page(current_address)
                        {
                            None
                        }
                        else {
                            Some(current_address)
                        };
                        current_block.ty = BasicBlockType::ConditionalJump {
                            next_block_addr,
                            next_block_branch_taken_addr: follow_jump(
                                jump_target,
                                ctx,
                                &mut pages,
                                &mut page_blacklist,
                                max_pages,
                                &mut marked_as_entry,
                                &mut to_visit_stack,
                                Some(Page::page_of(phys_addr)),
                                &mut join,
                            ),
                            condition: FTOL_CALL_CONDITION,
                            jump_offset: offset,
                            jump_offset_is_32: is_32,
                        };
                        break;
                    }

                    if has_next_instruction
                        && is_32
                        && cpu.ssize_32()
                        && cpu.cs_offset == 0
                        && memory::read8(addr_before_instruction) == 0xE8
                        && unsafe { delphi_call_site_candidate(jump_target) }
                    {
                        let next_block_addr = if !next_on_page
                            || !tails && is_near_end_of_page(current_address)
                        {
                            None
                        }
                        else {
                            Some(current_address)
                        };
                        current_block.ty = BasicBlockType::ConditionalJump {
                            next_block_addr,
                            next_block_branch_taken_addr: follow_jump(
                                jump_target,
                                ctx,
                                &mut pages,
                                &mut page_blacklist,
                                max_pages,
                                &mut marked_as_entry,
                                &mut to_visit_stack,
                                Some(Page::page_of(phys_addr)),
                                &mut join,
                            ),
                            condition: DELPHI_CALL_CONDITION,
                            jump_offset: offset,
                            jump_offset_is_32: is_32,
                        };
                        break;
                    }

                    if has_next_instruction
                        && is_32
                        && cpu.ssize_32()
                        && cpu.cs_offset == 0
                        && memory::read8(addr_before_instruction) == 0xE8
                        && unsafe { wbuf_call_site_candidate(jump_target) }
                    {
                        let next_block_addr = if !next_on_page
                            || !tails && is_near_end_of_page(current_address)
                        {
                            None
                        }
                        else {
                            Some(current_address)
                        };
                        current_block.ty = BasicBlockType::ConditionalJump {
                            next_block_addr,
                            next_block_branch_taken_addr: follow_jump(
                                jump_target,
                                ctx,
                                &mut pages,
                                &mut page_blacklist,
                                max_pages,
                                &mut marked_as_entry,
                                &mut to_visit_stack,
                                Some(Page::page_of(phys_addr)),
                                &mut join,
                            ),
                            condition: WBUF_CALL_CONDITION,
                            jump_offset: offset,
                            jump_offset_is_32: is_32,
                        };
                        break;
                    }

                    current_block.ty = BasicBlockType::Normal {
                        next_block_addr: follow_jump(
                            jump_target,
                            ctx,
                            &mut pages,
                            &mut page_blacklist,
                            max_pages,
                            &mut marked_as_entry,
                            &mut to_visit_stack,
                            Some(Page::page_of(phys_addr)),
                            &mut join,
                        ),
                        jump_offset: offset,
                        jump_offset_is_32: is_32,
                    };

                    break;
                },
                AnalysisType::BlockBoundary
                    if out_direct_enabled()
                        && has_next_instruction
                        && next_on_page
                        && !analysis.absolute_jump
                        && (tails || !is_near_end_of_page(current_address))
                        && read_jit_u8(addr_before_instruction) == 0xEF
                        && cpu.state_flags.is_32() =>
                {
                    marked_as_entry.insert(current_virt_addr);
                    to_visit_stack.push(current_virt_addr);
                    current_block.ty = BasicBlockType::Normal {
                        next_block_addr: Some(current_address),
                        jump_offset: 0,
                        jump_offset_is_32: true,
                    };
                    break;
                },
                AnalysisType::BlockBoundary => {
                    // a block boundary but not a jump, get out

                    if has_next_instruction && next_on_page {
                        // block boundary, but execution will eventually come back
                        // to the next instruction. Create a new basic block
                        // starting at the next instruction and register it as an
                        // entry point
                        marked_as_entry.insert(current_virt_addr);
                        to_visit_stack.push(current_virt_addr);
                    }

                    if analysis.absolute_jump {
                        current_block.ty = BasicBlockType::AbsoluteEip;

                        // Tier-2R: grow the region across this indirect
                        // edge using profiled targets. Targets that join the
                        // region are marked as entries so the runtime
                        // jit_find_cache_entry_in_page re-dispatch stays
                        // intra-module instead of exiting to main_loop.
                        if unsafe { JIT_INDIRECT_REGIONS } && unit_walk_pages().is_none() {
                            let targets = trace_profiler::hot_indirect_targets(
                                addr_before_instruction,
                                JIT_INDIRECT_REGION_MAX_TARGETS,
                                unsafe { JIT_INDIRECT_REGION_MIN_SHARE } as u64,
                            );
                            // max_pages already carries the region budget (set at
                            // the top of jit_find_basic_blocks when regions are on).
                            // Targets are hottest-first, so the cap keeps the
                            // most-executed cases when it binds.
                            for target in targets {
                                if region_target_excluded(target) {
                                    // Thunk/callback/spin bucket — stub pages full of
                                    // OUT traps must never join a guest superblock.
                                    continue;
                                }
                                // Profiled eips are RAW runtime values: they can be
                                // stale (recorded before the page was overwritten) or
                                // land mid-instruction relative to the CURRENT bytes.
                                // Seeding such an offset as a dispatcher entry makes
                                // the runtime dispatch ENTER a misdecoded block —
                                // wrong ModRM/base → stores through garbage/NULL
                                // pointers at random guest sites. Direct edges
                                // only ever mark interpreter-registered boundaries;
                                // hold profiled targets to the same standard: the
                                // exact offset must be a registered entry point of
                                // its page (hot indirect targets are, via the
                                // module-exit hotness path). Conservative: an
                                // unregistered target just doesn't grow the region.
                                let registered = cpu::translate_address_read_no_side_effects(
                                    target as i32,
                                )
                                .ok()
                                .map_or(false, |phys| {
                                    ctx.entry_points
                                        .get(&Page::page_of(phys))
                                        .map_or(false, |(_, eps)| {
                                            eps.contains(&(phys as u16 & 0xFFF))
                                        })
                                });
                                if !registered {
                                    continue;
                                }
                                if let Some(phys_target) = follow_jump(
                                    target as i32,
                                    ctx,
                                    &mut pages,
                                    &mut page_blacklist,
                                    max_pages,
                                    &mut marked_as_entry,
                                    &mut to_visit_stack,
                                    Some(Page::page_of(phys_addr)),
                                    &mut join,
                                )
                                {
                                    marked_as_entry.insert(target as i32);
                                    // `targets` is hottest-first. Keep region growth broad,
                                    // but cap the inline compare chain independently so a
                                    // polymorphic site cannot bloat every generated module.
                                    if current_block.indirect_local_dispatch.len()
                                        < JIT_INDIRECT_REGION_PIC_TARGETS
                                    {
                                        let candidate = (target as i32, phys_target);
                                        if !current_block.indirect_local_dispatch.contains(&candidate) {
                                            current_block.indirect_local_dispatch.push(candidate);
                                        }
                                    }
                                }
                            }
                        }
                    }

                    break;
                },
            }

            if !next_on_page
                && tails
                && page_fallthrough_enabled()
                && has_next_instruction
                && cpu.state_flags.is_32()
                && matches!(analysis.ty, AnalysisType::Normal)
            {
                current_block.ty = BasicBlockType::Normal {
                    next_block_addr: follow_jump(
                        current_virt_addr,
                        ctx,
                        &mut pages,
                        &mut page_blacklist,
                        max_pages,
                        &mut marked_as_entry,
                        &mut to_visit_stack,
                        Some(Page::page_of(phys_addr)),
                        &mut join,
                    ),
                    jump_offset: 0,
                    jump_offset_is_32: true,
                };
                break;
            }

            if !next_on_page || !tails && is_near_end_of_page(current_address) {
                profiler::stat_increment(stat::COMPILE_CUT_OFF_AT_END_OF_PAGE);
                break;
            }
        }

        if current_block.number_of_instructions == 0 {
            // Empty basic block, don't insert (only happens when STI is found near end of page)
            continue;
        }

        let previous_block = basic_blocks
            .range(..current_block.addr)
            .next_back()
            .filter(|(_, previous_block)| !previous_block.has_sti)
            .map(|(_, previous_block)| previous_block);

        if let Some(previous_block) = previous_block {
            if current_block.addr < previous_block.end_addr {
                // If this block overlaps with the previous block, re-analyze the previous block
                to_visit_stack.push(previous_block.virt_addr);

                let addr = previous_block.addr;
                let old_block = basic_blocks.remove(&addr);
                dbg_assert!(old_block.is_some());

                // Note that this does not ensure the invariant that two consecutive blocks don't
                // overlay. For that, we also need to check the following block.
            }
        }

        dbg_assert!(current_block.addr < current_block.end_addr);
        dbg_assert!(current_block.addr <= current_block.last_instruction_addr);
        dbg_assert!(current_block.last_instruction_addr < current_block.end_addr);

        basic_blocks.insert(current_block.addr, current_block);
    }

    dbg_assert!(pages.len() as u32 <= max_pages + join.extra);

    for block in basic_blocks.values_mut() {
        if marked_as_entry.contains(&block.virt_addr) {
            block.is_entry_block = true;
        }
    }

    // delete edges pointing to blocks that were dropped (currently only due to STI near the end of a page)
    let known_addresses: HashSet<u32> = basic_blocks.keys().copied().collect();
    for block in basic_blocks.values_mut() {
        match &mut block.ty {
            BasicBlockType::Normal {
                next_block_addr, ..
            } => {
                if next_block_addr.map_or(false, |a| !known_addresses.contains(&a)) {
                    *next_block_addr = None;
                }
            },
            BasicBlockType::ConditionalJump {
                next_block_addr,
                next_block_branch_taken_addr,
                ..
            } => {
                if next_block_addr.map_or(false, |a| !known_addresses.contains(&a)) {
                    *next_block_addr = None;
                }
                if next_block_branch_taken_addr.map_or(false, |a| !known_addresses.contains(&a)) {
                    *next_block_branch_taken_addr = None;
                }
            },
            BasicBlockType::Exit | BasicBlockType::AbsoluteEip => {},
        }
    }

    // RET-target speculation post-pass. For every module-local
    // call site (a Normal block whose jump target isn't its fall-through AND whose
    // fall-through was registered as an entry — the CALL discovery shape at the
    // Jump{condition:None} arm above), walk the callee's blocks within a bounded
    // instruction budget. If every path ends in a genuine RET (opcode C3/C2 — an
    // AbsoluteEip block can also be jmp/call r/m, which must NOT be speculated as a
    // return) with no nested calls/STI/module-exits, annotate those RET blocks with
    // the call site's return address. Wrong or stale candidates are harmless: the
    // emitter guards each with an eip compare and falls through to the normal
    // dispatch. A page dirtied under this module frees the whole module (multi-page
    // sweep in free_wasm_module), annotations included — no new SMC surface.
    if ret_speculation_enabled() && unit_walk_pages().is_none() {
        let fall_through_virt =
            |b: &BasicBlock| (b.virt_addr & !0xFFF) + page_offset_of_end(b.addr, b.end_addr);

        let mut call_sites: Vec<(u32, i32, u32)> = Vec::new();
        for block in basic_blocks.values() {
            if let BasicBlockType::Normal { next_block_addr: Some(target), .. } = block.ty {
                if target != block.end_addr
                    && marked_as_entry.contains(&fall_through_virt(block))
                    && basic_blocks.contains_key(&block.end_addr)
                {
                    call_sites.push((target, fall_through_virt(block), block.end_addr));
                }
            }
        }

        let mut annotations: Vec<(u32, (i32, u32))> = Vec::new();
        for &(callee, ret_virt, ret_phys) in &call_sites {
            let mut visited: HashSet<u32> = HashSet::new();
            let mut stack = vec![callee];
            let mut instr_budget = unsafe {
                if tier2 { JIT_TIER2_RET_SPEC_MAX_INSTR } else { JIT_RET_SPEC_MAX_INSTR }
            };
            let mut rets: Vec<u32> = Vec::new();
            let mut ok = true;
            while let Some(addr) = stack.pop() {
                if !visited.insert(addr) {
                    continue;
                }
                let b = match basic_blocks.get(&addr) {
                    Some(b) => b,
                    None => {
                        ok = false;
                        break;
                    },
                };
                if b.has_sti {
                    ok = false;
                    break;
                }
                match instr_budget.checked_sub(b.number_of_instructions) {
                    Some(rest) => instr_budget = rest,
                    None => {
                        ok = false;
                        break;
                    },
                }
                match &b.ty {
                    BasicBlockType::AbsoluteEip => {
                        let opcode = memory::read8(b.last_instruction_addr) as u8;
                        if opcode == 0xC3 || opcode == 0xC2 {
                            rets.push(b.addr);
                        }
                        else {
                            ok = false;
                            break;
                        }
                    },
                    BasicBlockType::Normal { next_block_addr: Some(t), .. } => {
                        // A nested call returns INTO the callee, not to our site —
                        // its RETs must not be annotated with our return address.
                        if *t != b.end_addr && marked_as_entry.contains(&fall_through_virt(b)) {
                            ok = false;
                            break;
                        }
                        stack.push(*t);
                    },
                    BasicBlockType::Normal { next_block_addr: None, .. }
                    | BasicBlockType::Exit => {
                        ok = false;
                        break;
                    },
                    BasicBlockType::ConditionalJump {
                        next_block_addr,
                        next_block_branch_taken_addr,
                        ..
                    } => {
                        match (next_block_addr, next_block_branch_taken_addr) {
                            (Some(n), Some(t)) => {
                                stack.push(*n);
                                stack.push(*t);
                            },
                            _ => {
                                ok = false;
                                break;
                            },
                        }
                    },
                }
            }
            if ok {
                for ret_addr in rets {
                    annotations.push((ret_addr, (ret_virt, ret_phys)));
                }
            }
        }

        for (ret_addr, cand) in annotations {
            if let Some(b) = basic_blocks.get_mut(&ret_addr) {
                if b.ret_speculation.len() < RET_SPEC_MAX_CANDIDATES
                    && !b.ret_speculation.contains(&cand)
                {
                    b.ret_speculation.push(cand);
                }
            }
        }
    }

    let basic_blocks: Vec<BasicBlock> = basic_blocks.into_iter().map(|(_, block)| block).collect();

    for i in 0..basic_blocks.len() - 1 {
        let next_block_addr = basic_blocks[i + 1].addr;
        let next_block_end_addr = basic_blocks[i + 1].end_addr;
        let next_block_is_entry = basic_blocks[i + 1].is_entry_block;
        let block = &basic_blocks[i];
        dbg_assert!(block.addr < next_block_addr);
        if next_block_addr < block.end_addr {
            dbg_log!(
                "Overlapping first=[from={:x} to={:x} is_entry={}] second=[from={:x} to={:x} is_entry={}]",
                block.addr,
                block.end_addr,
                block.is_entry_block as u8,
                next_block_addr,
                next_block_end_addr,
                next_block_is_entry as u8
            );
        }
    }

    basic_blocks
}

#[no_mangle]
#[cfg(debug_assertions)]
pub fn jit_force_generate_unsafe(virt_addr: i32) {
    dbg_assert!(
        !is_near_end_of_page(virt_addr as u32),
        "cannot force compile near end of page"
    );
    jit_increase_hotness_and_maybe_compile(
        virt_addr,
        cpu::translate_address_read(virt_addr).unwrap(),
        cpu::get_seg_cs() as u32,
        cpu::get_state_flags(),
        get_jit_threshold(),
    );
    dbg_assert!(get_jit_state().compiling.is_some());
}

#[inline(never)]
fn jit_analyze_and_generate(
    ctx: &mut JitState,
    virt_entry_point: i32,
    phys_entry_point: u32,
    cs_offset: u32,
    state_flags: CachedStateFlags,
    seed: bool,
) {
    let page = Page::page_of(phys_entry_point);

    dbg_assert!(ctx.compiling.is_none());

    let (_, entry_points) = match ctx.entry_points.get(&page) {
        None => return,
        Some(entry_points) => entry_points,
    };

    let existing_entry_points = match ctx.pages.get(&page) {
        Some(PageInfo { entry_points, .. }) => HashSet::from_iter(entry_points.iter().map(|x| x.0)),
        None => HashSet::new(),
    };

    if entry_points
        .iter()
        .all(|entry_point| existing_entry_points.contains(entry_point))
    {
        profiler::stat_increment(stat::COMPILE_SKIPPED_NO_NEW_ENTRY_POINTS);
        return;
    }

    // XXX: check and remove
    //let old_length = entry_points.len();
    //entry_points.extend(existing_entry_points);
    //dbg_log!(
    //    "{} + {} = {}",
    //    entry_points.len(),
    //    existing_entry_points.len(),
    //    entry_points.union(&existing_entry_points).count()
    //);
    //dbg_assert!(entry_points.union(&existing_entry_points).count() == entry_points.len());

    profiler::stat_increment(stat::COMPILE);

    let cpu = CpuContext {
        eip: 0,
        prefixes: 0,
        cs_offset,
        state_flags,
    };

    dbg_assert!(
        cpu::translate_address_read_no_side_effects(virt_entry_point).unwrap() == phys_entry_point
    );
    let virt_page = Page::page_of(virt_entry_point as u32);
    let entry_points: HashSet<i32> = entry_points
        .iter()
        .map(|e| virt_page.to_address() as i32 | *e as i32)
        .collect();
    let basic_blocks = jit_find_basic_blocks(ctx, entry_points, cpu.clone(), seed);

    let mut pages = HashSet::new();

    for b in basic_blocks.iter() {
        // Remove this assertion once page-crossing jit is enabled
        dbg_assert!(Page::page_of(b.addr) == Page::page_of(b.end_addr - 1));
        pages.insert(Page::page_of(b.addr));
    }

    let print = false;

    for b in basic_blocks.iter() {
        if !print {
            break;
        }
        let last_instruction_opcode = memory::read32s(b.last_instruction_addr);
        let op = opstats::decode(last_instruction_opcode as u32);
        dbg_log!(
            "BB: 0x{:x} {}{:02x} {} {}",
            b.addr,
            if op.is_0f { "0f" } else { "" },
            op.opcode,
            if b.is_entry_block { "entry" } else { "noentry" },
            match &b.ty {
                BasicBlockType::ConditionalJump {
                    next_block_addr: Some(next_block_addr),
                    next_block_branch_taken_addr: Some(next_block_branch_taken_addr),
                    ..
                } => format!(
                    "0x{:x} 0x{:x}",
                    next_block_addr, next_block_branch_taken_addr
                ),
                BasicBlockType::ConditionalJump {
                    next_block_addr: None,
                    next_block_branch_taken_addr: Some(next_block_branch_taken_addr),
                    ..
                } => format!("0x{:x}", next_block_branch_taken_addr),
                BasicBlockType::ConditionalJump {
                    next_block_addr: Some(next_block_addr),
                    next_block_branch_taken_addr: None,
                    ..
                } => format!("0x{:x}", next_block_addr),
                BasicBlockType::ConditionalJump {
                    next_block_addr: None,
                    next_block_branch_taken_addr: None,
                    ..
                } => format!(""),
                BasicBlockType::Normal {
                    next_block_addr: Some(next_block_addr),
                    ..
                } => format!("0x{:x}", next_block_addr),
                BasicBlockType::Normal {
                    next_block_addr: None,
                    ..
                } => format!(""),
                BasicBlockType::Exit => format!(""),
                BasicBlockType::AbsoluteEip => format!(""),
            }
        );
    }

    let graph = control_flow::make_graph(&basic_blocks);
    let mut structure = control_flow::loopify(&graph);

    if print {
        dbg_log!("before blockify:");
        for group in &structure {
            dbg_log!("=> Group");
            group.print(0);
        }
    }

    control_flow::blockify(&mut structure, &graph);

    if cfg!(debug_assertions) {
        control_flow::assert_invariants(&structure);
    }

    if print {
        dbg_log!("after blockify:");
        for group in &structure {
            dbg_log!("=> Group");
            group.print(0);
        }
    }

    if ctx.wasm_table_index_free_list.is_empty() {
        dbg_log!("wasm_table_index_free_list empty, clearing cache");

        // When no free slots are available, delete all cached modules. We could increase the
        // size of the table, but this way the initial size acts as an upper bound for the
        // number of wasm modules that we generate, which we want anyway to avoid getting our
        // tab killed by browsers due to memory constraints.
        jit_clear_cache(ctx);

        profiler::stat_increment(stat::INVALIDATE_ALL_MODULES_NO_FREE_WASM_INDICES);

        dbg_log!(
            "after jit_clear_cache: {} free",
            ctx.wasm_table_index_free_list.len(),
        );

        // This assertion can fail if all entries are pending (not possible unless
        // WASM_TABLE_SIZE is set very low)
        dbg_assert!(!ctx.wasm_table_index_free_list.is_empty());
    }

    // allocate an index in the wasm table
    let wasm_table_index = ctx
        .wasm_table_index_free_list
        .pop()
        .expect("allocate wasm table index");
    dbg_assert!(wasm_table_index != WasmTableIndex(0));

    dbg_assert!(!pages.is_empty());
    // The effective cap can exceed the global MAX_PAGES when indirect regions or
    // tier-2 budgets are active (see max_pages in jit_find_basic_blocks) — assert
    // against the widest configured budget, not the base knob.
    dbg_assert!(
        pages.len()
            <= unsafe {
                MAX_PAGES
                    .max(JIT_INDIRECT_REGION_MAX_PAGES)
                    .max(TIER2_MAX_PAGES)
                    + HOT_EDGE_EXTRA_PAGES
            } as usize
    );

    let basic_block_by_addr: HashMap<u32, BasicBlock> =
        basic_blocks.into_iter().map(|b| (b.addr, b)).collect();

    let entries = if guard_groups_for(state_flags) {
        jit_generate_module_guard_groups(
            structure,
            &basic_block_by_addr,
            cpu,
            &mut ctx.wasm_builder,
            wasm_table_index,
            state_flags,
        )
    }
    else {
        jit_generate_module(
            structure,
            &basic_block_by_addr,
            cpu,
            &mut ctx.wasm_builder,
            wasm_table_index,
            state_flags,
            codegen::GgMode::Off,
            None,
        )
        .0
    };
    unsafe { X87_ENTRY_IN = None };
    dbg_assert!(!entries.is_empty());

    let mut page_info = HashMap::new();
    for &(addr, state) in &entries {
        let code = page_info
            .entry(Page::page_of(addr))
            .or_insert_with(|| PageInfo {
                wasm_table_index,
                state_flags,
                entry_points: Vec::new(),
                hidden_wasm_table_indices: Vec::new(),
            });
        code.entry_points.push((addr as u16 & 0xFFF, state));
    }
    // Invalidation completeness: EVERY page the module compiled code from must be
    // findable by jit_dirty_page, or a write to it leaves a STALE module running old
    // code. page_info above only covers pages that materialized a dispatcher entry;
    // entry blocks can be dropped by overlap elimination or near-end-of-page cutoffs
    // while non-entry blocks from the page remain. Register the rest with an empty
    // entry list — set_tlb_code leaves their state_table all-miss (u16::MAX), so the
    // only effect is that free_wasm_module's page sweep covers them.
    for &p in &pages {
        page_info.entry(p).or_insert_with(|| PageInfo {
            wasm_table_index,
            state_flags,
            entry_points: Vec::new(),
            hidden_wasm_table_indices: Vec::new(),
        });
    }

    profiler::stat_increment_by(
        stat::COMPILE_WASM_TOTAL_BYTES,
        ctx.wasm_builder.get_output_len() as u64,
    );
    if hot_edge_regions_enabled() {
        let bytes = ctx.wasm_builder.get_output_len() as u64;
        let joined = unsafe { (*std::ptr::addr_of!(LAST_COMPILE_JOINED_PAGES)).len() as u64 };
        unsafe {
            HOT_EDGE_STATS[5] += 1;
            HOT_EDGE_STATS[6] += bytes;
            if joined > 0 {
                HOT_EDGE_STATS[3] += 1;
                HOT_EDGE_STATS[4] += bytes;
                HOT_EDGE_STATS[8] += joined;
            }
        }
    }
    profiler::stat_increment_by(stat::COMPILE_PAGE, pages.len() as u64);

    for &p in &pages {
        ctx.entry_points
            .entry(p)
            .or_insert_with(|| (0, HashSet::new()));
    }

    cpu::tlb_set_has_code_multiple(&pages, true);

    dbg_assert!(ctx.compiling.is_none());
    ctx.compiling = Some((
        wasm_table_index,
        CompilingPageState::Compiling { pages: page_info },
    ));

    let phys_addr = page.to_address();

    // will call codegen_finalize_finished asynchronously when finished
    codegen_finalize(
        wasm_table_index,
        phys_addr,
        state_flags,
        ctx.wasm_builder.get_output_ptr() as u32,
        ctx.wasm_builder.get_output_len(),
    );

    check_jit_state_invariants(ctx);
}

// [wasm_table_index, phys_addr, error_kind, recovery_status]
static mut CODEGEN_FINALIZE_FAILURE_LAST: [u32; 4] = [0; 4];
static mut CODEGEN_FINALIZE_FAILURE_COUNT: u32 = 0;

#[no_mangle]
pub fn codegen_get_finalize_failure_count() -> u32 {
    unsafe { CODEGEN_FINALIZE_FAILURE_COUNT }
}

const AOT_TX_MAX_PAGES: usize = 256;
const AOT_TX_MAX_ENTRIES_PER_PAGE: usize = 4096;
const AOT_TX_MAX_ENTRIES: usize = 65_536;

struct AotStagedPage {
    page: Page,
    info: PageInfo,
    expected_entries: usize,
}

struct AotTransaction {
    wasm_table_index: WasmTableIndex,
    expected_pages: usize,
    pages: Vec<AotStagedPage>,
    building: Option<AotStagedPage>,
    entry_total: usize,
    ready: bool,
    #[cfg(debug_assertions)]
    debug_pages: HashSet<Page>,
}

#[no_mangle]
pub fn codegen_get_finalize_failure_info(i: u32) -> u32 {
    unsafe {
        (&*std::ptr::addr_of!(CODEGEN_FINALIZE_FAILURE_LAST))
            .get(i as usize)
            .copied()
            .unwrap_or(0)
    }
}

#[no_mangle]
pub fn codegen_is_compiling() -> u32 {
    let ctx = get_jit_state();
    ctx.compiling.is_some() as u32
}

#[no_mangle]
pub fn codegen_finalize_failed(
    wasm_table_index: WasmTableIndex,
    phys_addr: u32,
    error_kind: u32,
) -> u32 {
    let mut ctx = get_jit_state();
    let recovery_status = if ctx.compiling.is_none() {
        1
    }
    else if ctx.compiling.as_ref().unwrap().0 != wasm_table_index {
        2
    }
    else {
        let (pending_wasm_table_index, state) = ctx.compiling.take().unwrap();
        dbg_assert!(pending_wasm_table_index == wasm_table_index);
        if let CompilingPageState::Unit = state {
            ctx.fn_unit.pending = None;
            crate::fn_unit::stat_add(crate::fn_unit::S_COMPILE_FAILED, 1.0);
        }
        free_wasm_table_index(&mut ctx, pending_wasm_table_index);
        check_jit_state_invariants(&mut ctx);
        0
    };

    unsafe {
        CODEGEN_FINALIZE_FAILURE_COUNT = CODEGEN_FINALIZE_FAILURE_COUNT.wrapping_add(1);
        CODEGEN_FINALIZE_FAILURE_LAST = [
            wasm_table_index.to_u16() as u32,
            phys_addr,
            error_kind,
            recovery_status,
        ];
    }

    recovery_status
}

#[no_mangle]
pub fn codegen_finalize_finished(
    wasm_table_index: WasmTableIndex,
    phys_addr: u32,
    state_flags: CachedStateFlags,
) {
    let mut ctx = get_jit_state();

    dbg_assert!(wasm_table_index != WasmTableIndex(0));

    dbg_log!(
        "Finished compiling for page at {:x}",
        Page::page_of(phys_addr).to_address()
    );

    let pages = match mem::replace(&mut ctx.compiling, None) {
        None => {
            dbg_assert!(false);
            return;
        },
        Some((in_progress_wasm_table_index, CompilingPageState::Unit)) => {
            dbg_assert!(wasm_table_index == in_progress_wasm_table_index);
            fn_unit_finished(&mut ctx, wasm_table_index);
            check_jit_state_invariants(&mut ctx);
            return;
        },
        Some((in_progress_wasm_table_index, CompilingPageState::CompilingWritten)) => {
            dbg_assert!(wasm_table_index == in_progress_wasm_table_index);

            profiler::stat_increment(stat::INVALIDATE_MODULE_WRITTEN_WHILE_COMPILED);
            free_wasm_table_index(&mut ctx, wasm_table_index);
            check_jit_state_invariants(&mut ctx);
            return;
        },
        Some((in_progress_wasm_table_index, CompilingPageState::Compiling { pages })) => {
            dbg_assert!(wasm_table_index == in_progress_wasm_table_index);
            dbg_assert!(!pages.is_empty());
            pages
        },
    };

    for i in 0..unsafe { cpu::valid_tlb_entries_count } {
        let page = unsafe { cpu::valid_tlb_entries[i as usize] };
        let entry = unsafe { cpu::tlb_data[page as usize] };
        if 0 != entry {
            let tlb_physical_page = Page::of_u32(
                (entry as u32 >> 12 ^ page as u32) - (unsafe { memory::mem8 } as u32 >> 12),
            );
            if let Some(info) = pages.get(&tlb_physical_page) {
                set_tlb_code(
                    Page::of_u32(page as u32),
                    wasm_table_index,
                    &info.entry_points,
                    state_flags,
                );
            }
        }
    }

    #[cfg(debug_assertions)]
    if CHECK_JIT_STATE_INVARIANTS {
        ctx.wasm_table_index_to_page
            .insert(wasm_table_index, pages.keys().copied().collect());
    }

    let mut check_for_unused_wasm_table_index = HashSet::new();

    for (page, mut info) in pages {
        if let Some(old_entry) = ctx.pages.remove(&page) {
            info.hidden_wasm_table_indices
                .extend(old_entry.hidden_wasm_table_indices);
            info.hidden_wasm_table_indices
                .push(old_entry.wasm_table_index);
            check_for_unused_wasm_table_index.insert(old_entry.wasm_table_index);
        }
        ctx.pages.insert(page, info);
    }

    let unused: Vec<&WasmTableIndex> = check_for_unused_wasm_table_index
        .iter()
        .filter(|&&i| ctx.pages.values().all(|page| page.wasm_table_index != i))
        .collect();

    for &index in unused {
        for p in ctx.pages.values_mut() {
            p.hidden_wasm_table_indices.retain(|&w| w != index);
        }

        dbg_log!("unused after overwrite {}", index.to_u16());
        profiler::stat_increment(stat::INVALIDATE_MODULE_UNUSED_AFTER_OVERWRITE);
        free_wasm_table_index(&mut ctx, index);
    }

    check_jit_state_invariants(&mut ctx);
}

// ─── AOT units (MS-A stage 1) ────────────────────────────────────────────────
//
// An AOT unit PRETENDS TO BE A JIT MODULE: it is published into exactly the structures
// codegen_finalize_finished publishes into, so dispatch, tier-2, SMC invalidation
// (jit_dirty_page via the TLB HAS_CODE bit) and free_wasm_table_index all treat it like
// any other module. Only the SOURCE OF THE MODULE BYTES differs — which is the whole
// design principle of the track (ms-aot-design.md §4.1).
//
// The caller (JS) owns instantiation: it compiles the bytes with the SAME `jit_imports`
// object the live path uses, writes the exported `f` into wasm_table[index + 1024], and
// only then registers here. Content binding (§5.1 — the sha of the page AFTER relocation,
// IAT patching and hle-lib patches) is verified caller-side against guest memory, which
// keeps the Rust surface at what the RFC asked for: registration, nothing else.
//
// The staged builder never reads caller memory and never truncates caller-provided values.
// A successful `prepare_finish` means all validation and recoverable allocation are complete;
// `commit` can therefore move the complete unit into ctx.pages without a fallible step.
const AOT_TX_OK: u32 = 0;
const AOT_TX_BAD_STATE: u32 = 1;
const AOT_TX_BAD_INDEX: u32 = 2;
const AOT_TX_SLOT_UNAVAILABLE: u32 = 3;
const AOT_TX_FINGERPRINT_MISMATCH: u32 = 4;
const AOT_TX_BAD_PAGE_COUNT: u32 = 5;
const AOT_TX_BAD_PAGE: u32 = 6;
const AOT_TX_PAGE_OWNED: u32 = 7;
const AOT_TX_BAD_FLAGS: u32 = 8;
const AOT_TX_BAD_ENTRY: u32 = 9;
const AOT_TX_NO_ENTRIES: u32 = 10;
const AOT_TX_CAPACITY: u32 = 11;

#[inline]
fn aot_tx_release(ctx: &mut JitState, tx: AotTransaction) {
    let index = tx.wasm_table_index;
    drop(tx);
    free_wasm_table_index(ctx, index);
}

#[no_mangle]
pub fn jit_aot_tx_begin(wasm_table_index: u32, page_count: u32, fp_lo: u32, fp_hi: u32) -> u32 {
    let mut ctx = get_jit_state();
    if ctx.aot_staged.is_some() { return AOT_TX_BAD_STATE; }
    if wasm_table_index == 0 || wasm_table_index >= WASM_TABLE_SIZE as u32 { return AOT_TX_BAD_INDEX; }
    if page_count == 0 || page_count as usize > AOT_TX_MAX_PAGES { return AOT_TX_BAD_PAGE_COUNT; }
    let fingerprint = jit_codegen_fingerprint();
    if fp_lo != fingerprint as u32 || fp_hi != (fingerprint >> 32) as u32 {
        return AOT_TX_FINGERPRINT_MISMATCH;
    }
    let index = WasmTableIndex(wasm_table_index as u16);
    if ctx.compiling.as_ref().map_or(false, |(i, _)| *i == index)
        || ctx.pages.values().any(|info| info.wasm_table_index == index || info.hidden_wasm_table_indices.contains(&index))
    {
        return AOT_TX_SLOT_UNAVAILABLE;
    }
    let free_at = match ctx.wasm_table_index_free_list.iter().position(|&i| i == index) {
        Some(position) => position,
        None => return AOT_TX_SLOT_UNAVAILABLE,
    };
    let count = page_count as usize;
    // AOT code is already compiled and uses global-only retired accounting: it has no
    // relocatable table-slot constant and therefore cannot request live-JIT promotion.
    // Keep AOT ownership out of the replaceable live tier-2 set; otherwise OFF was not
    // strict and an old AOT unit became an unintended LRU victim when the set filled.
    let mut pages = Vec::new();
    #[cfg(debug_assertions)]
    let mut debug_pages = HashSet::new();
    #[allow(unused_mut)]
    let mut reserve_failed = pages.try_reserve_exact(count).is_err()
        || ctx.pages.try_reserve(count).is_err();
    #[cfg(debug_assertions)]
    {
        reserve_failed = reserve_failed
            || ctx.wasm_table_index_to_page.try_reserve(1).is_err()
            || debug_pages.try_reserve(count).is_err();
    }
    if reserve_failed {
        return AOT_TX_CAPACITY;
    }
    ctx.wasm_table_index_free_list.swap_remove(free_at);
    ctx.aot_staged = Some(AotTransaction {
        wasm_table_index: index,
        expected_pages: count,
        pages,
        building: None,
        entry_total: 0,
        ready: false,
        #[cfg(debug_assertions)]
        debug_pages,
    });
    check_jit_state_invariants(&mut ctx);
    AOT_TX_OK
}

#[no_mangle]
pub fn jit_aot_tx_page_begin(phys_addr: u32, state_flags: u32, entry_count: u32) -> u32 {
    let mut ctx = get_jit_state();
    let ram = unsafe { *global_pointers::memory_size };
    if phys_addr & 0xFFF != 0 || phys_addr > ram || ram - phys_addr < 0x1000 { return AOT_TX_BAD_PAGE; }
    if state_flags & !0x0F != 0 { return AOT_TX_BAD_FLAGS; }
    let page = Page::page_of(phys_addr);
    if ctx.pages.contains_key(&page) { return AOT_TX_PAGE_OWNED; }
    let tx = match ctx.aot_staged.as_mut() { Some(tx) if !tx.ready => tx, _ => return AOT_TX_BAD_STATE };
    if tx.building.is_some() || tx.pages.len() >= tx.expected_pages { return AOT_TX_BAD_STATE; }
    let count = entry_count as usize;
    if count > AOT_TX_MAX_ENTRIES_PER_PAGE || tx.entry_total.saturating_add(count) > AOT_TX_MAX_ENTRIES {
        return AOT_TX_BAD_ENTRY;
    }
    if tx.pages.iter().any(|p| p.page == page) { return AOT_TX_PAGE_OWNED; }
    let mut entries = Vec::new();
    if entries.try_reserve_exact(count).is_err() { return AOT_TX_CAPACITY; }
    tx.building = Some(AotStagedPage {
        page,
        info: PageInfo {
            wasm_table_index: tx.wasm_table_index,
            hidden_wasm_table_indices: vec![],
            entry_points: entries,
            state_flags: CachedStateFlags::of_u32(state_flags),
        },
        expected_entries: count,
    });
    AOT_TX_OK
}

#[no_mangle]
pub fn jit_aot_tx_entry_push(page_offset: u32, initial_state: u32) -> u32 {
    let mut ctx = get_jit_state();
    let tx = match ctx.aot_staged.as_mut() { Some(tx) if !tx.ready => tx, _ => return AOT_TX_BAD_STATE };
    let page = match tx.building.as_mut() { Some(page) => page, None => return AOT_TX_BAD_STATE };
    if page_offset > 0xFFF || initial_state > u16::MAX as u32 || page.info.entry_points.len() >= page.expected_entries {
        return AOT_TX_BAD_ENTRY;
    }
    page.info.entry_points.push((page_offset as u16, initial_state as u16));
    AOT_TX_OK
}

#[no_mangle]
pub fn jit_aot_tx_page_finish() -> u32 {
    let mut ctx = get_jit_state();
    let tx = match ctx.aot_staged.as_mut() { Some(tx) if !tx.ready => tx, _ => return AOT_TX_BAD_STATE };
    let page = match tx.building.take() { Some(page) => page, None => return AOT_TX_BAD_STATE };
    if page.info.entry_points.len() != page.expected_entries {
        tx.building = Some(page);
        return AOT_TX_BAD_ENTRY;
    }
    tx.entry_total += page.info.entry_points.len();
    #[cfg(debug_assertions)]
    { tx.debug_pages.insert(page.page); }
    tx.pages.push(page);
    AOT_TX_OK
}

#[no_mangle]
pub fn jit_aot_tx_prepare_finish() -> u32 {
    let mut ctx = get_jit_state();
    let tx = match ctx.aot_staged.as_mut() { Some(tx) if !tx.ready => tx, _ => return AOT_TX_BAD_STATE };
    if tx.building.is_some() || tx.pages.len() != tx.expected_pages { return AOT_TX_BAD_STATE; }
    if tx.entry_total == 0 { return AOT_TX_NO_ENTRIES; }
    tx.ready = true;
    AOT_TX_OK
}

#[no_mangle]
pub fn jit_aot_tx_abort() -> u32 {
    let mut ctx = get_jit_state();
    match ctx.aot_staged.take() {
        Some(tx) => {
            aot_tx_release(&mut ctx, tx);
            check_jit_state_invariants(&mut ctx);
            AOT_TX_OK
        },
        None => AOT_TX_BAD_STATE,
    }
}

#[no_mangle]
pub fn jit_aot_tx_commit() -> u32 {
    let mut ctx = get_jit_state();
    if !ctx.aot_staged.as_ref().map_or(false, |tx| tx.ready) { return AOT_TX_BAD_STATE; }
    let tx = ctx.aot_staged.take().unwrap();
    #[cfg(debug_assertions)]
    let index = tx.wasm_table_index;
    let page_count = tx.pages.len();
    #[cfg(debug_assertions)]
    let debug_pages = tx.debug_pages;
    for staged in tx.pages {
        let page = staged.page;
        ctx.pages.insert(page, staged.info);
    }
    #[cfg(debug_assertions)]
    { ctx.wasm_table_index_to_page.insert(index, debug_pages); }
    unsafe { AOT_REGISTERED = AOT_REGISTERED.wrapping_add(page_count as u32); }
    check_jit_state_invariants(&mut ctx);
    AOT_TX_OK
}

#[no_mangle]
pub fn jit_aot_tx_staged_index() -> u32 {
    get_jit_state().aot_staged.as_ref().map_or(0xFFFF, |tx| tx.wasm_table_index.to_u16() as u32)
}

#[no_mangle]
pub fn jit_aot_free_table_index_count() -> u32 { get_jit_state().wasm_table_index_free_list.len() as u32 }

/// Retired compatibility export. Exact-slot reservation belongs exclusively to
/// `jit_aot_tx_begin`; this refuses without changing ownership.
#[no_mangle]
pub fn jit_aot_alloc_table_index() -> u32 {
    // Retired: exact-slot ownership belongs exclusively to jit_aot_tx_begin.
    0xFFFF
}

/// Retired compatibility export. `jit_aot_tx_abort` is the only release path.
#[no_mangle]
pub fn jit_aot_free_table_index(wasm_table_index: u32) {
    let _ = wasm_table_index;
    // Retired: abort is the only way to release a transaction reservation.
}

/// Retired compatibility export. Per-page publication is refused to preserve atomic units.
#[no_mangle]
pub fn jit_register_aot_module(wasm_table_index: u32, phys_addr: u32, state_flags: u32) -> u32 {
    let _ = (wasm_table_index, phys_addr, state_flags);
    // Retired: per-page publication would violate unit atomicity.
    AOT_TX_BAD_STATE
}

/// Drop every TLB entry so the next access to a registered page rebuilds it — and
/// `update_tlb_code` then stamps dispatch meta FROM `ctx.pages`, i.e. correct by
/// construction.
///
/// Both obvious alternatives are wrong. Stamping eagerly at registration (what the compile
/// path does) hands a virtual page a module compiled for a different one, since an AOT unit is
/// published long after the mapping it was built under. Not stamping at all is worse in a
/// quieter way: a page already in the TLB never gets meta, so dispatch never enters the unit
/// while `ctx.pages` still names it the page's owner — the JIT will not compile it either, and
/// the guest runs that code INTERPRETED.
///
/// Call once after a batch of registrations, not per unit.
#[no_mangle]
pub fn jit_aot_flush_tlb() { unsafe { cpu::full_clear_tlb() } }

static mut AOT_REGISTERED: u32 = 0;

#[no_mangle]
pub fn jit_aot_registered_count() -> u32 { unsafe { AOT_REGISTERED } }

// Readback of a live page's publication record — this is what lets a RECORDING pass
// capture what a replay pass must reproduce (entry points are computed in Rust and are
// otherwise invisible to the JS side that owns the module bytes).
#[no_mangle]
pub fn jit_aot_page_table_index(phys_addr: u32) -> u32 {
    match get_jit_state().pages.get(&Page::page_of(phys_addr)) {
        Some(info) => info.wasm_table_index.to_u16() as u32,
        None => 0xFFFF,
    }
}

#[no_mangle]
pub fn jit_aot_page_state_flags(phys_addr: u32) -> u32 {
    match get_jit_state().pages.get(&Page::page_of(phys_addr)) {
        Some(info) => info.state_flags.to_u32(),
        None => 0xFFFF_FFFF,
    }
}

// A compiled module usually spans SEVERAL pages (MAX_PAGES), and every one of them is
// published with its own entry-point list pointing at the same table index. Capturing only
// the entry page would leave the rest to be recompiled separately — two modules covering
// overlapping code. These two let the caller enumerate a module's full page set.
#[no_mangle]
pub fn jit_aot_module_page_count(wasm_table_index: u32) -> u32 {
    let idx = WasmTableIndex(wasm_table_index as u16);
    get_jit_state()
        .pages
        .iter()
        .filter(|(_, info)| info.wasm_table_index == idx)
        .count() as u32
}

/// n-th page address of the module in `wasm_table_index`; 0xFFFF_FFFF when out of range.
#[no_mangle]
pub fn jit_aot_module_page_at(wasm_table_index: u32, n: u32) -> u32 {
    let idx = WasmTableIndex(wasm_table_index as u16);
    match get_jit_state()
        .pages
        .iter()
        .filter(|(_, info)| info.wasm_table_index == idx)
        .nth(n as usize)
    {
        Some((page, _)) => page.to_address(),
        None => 0xFFFF_FFFF,
    }
}

#[no_mangle]
pub fn jit_aot_page_entry_count(phys_addr: u32) -> u32 {
    match get_jit_state().pages.get(&Page::page_of(phys_addr)) {
        Some(info) => info.entry_points.len() as u32,
        None => 0,
    }
}

/// i-th entry point as (page_offset << 16) | initial_state; 0xFFFF_FFFF when out of range.
#[no_mangle]
pub fn jit_aot_page_entry_at(phys_addr: u32, i: u32) -> u32 {
    match get_jit_state().pages.get(&Page::page_of(phys_addr)) {
        Some(info) => match info.entry_points.get(i as usize) {
            Some(&(off, state)) => ((off as u32) << 16) | state as u32,
            None => 0xFFFF_FFFF,
        },
        None => 0xFFFF_FFFF,
    }
}

pub fn update_tlb_code(virt_page: Page, phys_page: Page) {
    let ctx = get_jit_state();

    match ctx.pages.get(&phys_page) {
        Some(PageInfo {
            wasm_table_index,
            entry_points,
            state_flags,
            hidden_wasm_table_indices: _,
        }) => set_tlb_code(virt_page, *wasm_table_index, entry_points, *state_flags),
        None => cpu::clear_tlb_code(virt_page.to_u32() as i32),
    };
}

// Publish a page's dispatch entries into the DOD SoA (see DISPATCH_META above).
// The per-unit fastmem generation is intentionally NOT stored: the unit's own
// prologue guard self-deopts a stale unit on entry (see the SoA header comment).
pub fn set_tlb_code(
    virt_page: Page,
    wasm_table_index: WasmTableIndex,
    entries: &Vec<(u16, u16)>,
    state_flags: CachedStateFlags,
) {
    dispatch_meta_set(virt_page, wasm_table_index, entries, state_flags);
}

// Inline the sampled entry census on direct chains. Keeping the sampling branch inside the
// generated module is important: calling `chain_note_execution` at every direct edge erased
// the whole dispatch saving on real workloads. The uncommon sampled edge still updates the
// same counters, with the same runtime-tunable stride/accounting policy.
fn gen_direct_chain_entry_accounting(ctx: &mut JitContext, table_index: &WasmLocal) {
    let tick_addr = std::ptr::addr_of!(CHAIN_NOTE_TICK) as u32;
    let mask_addr = std::ptr::addr_of!(CHAIN_NOTE_MASK) as u32;
    let chain_entries_addr = std::ptr::addr_of!(TIER2_CHAIN_ENTRIES) as u32;
    let accounting_addr = std::ptr::addr_of!(JIT_CHAIN_TIER2_ACCOUNTING) as u32;
    let module_entries_addr = std::ptr::addr_of!(MODULE_ENTRY_TOTALS) as u32;

    ctx.builder.const_i32(tick_addr as i32);
    ctx.builder.load_fixed_i32(tick_addr);
    ctx.builder.const_i32(1);
    ctx.builder.add_i32();
    let tick = ctx.builder.tee_new_local();
    ctx.builder.store_aligned_i32(0);

    ctx.builder.get_local(&tick);
    ctx.builder.load_fixed_i32(mask_addr);
    ctx.builder.and_i32();
    ctx.builder.eqz_i32();
    ctx.builder.if_void();

    // TIER2_CHAIN_ENTRIES += mask + 1
    ctx.builder.const_i32(chain_entries_addr as i32);
    ctx.builder.load_fixed_i64(chain_entries_addr);
    ctx.builder.load_fixed_i32(mask_addr);
    ctx.builder.const_i32(1);
    ctx.builder.add_i32();
    ctx.builder.extend_unsigned_i32_to_i64();
    ctx.builder.add_i64();
    ctx.builder.store_aligned_i64(0);

    ctx.builder.load_fixed_u8(accounting_addr);
    ctx.builder.if_void();
    // MODULE_ENTRY_TOTALS[table_index] += mask + 1
    ctx.builder.const_i32(module_entries_addr as i32);
    ctx.builder.get_local(table_index);
    ctx.builder.const_i32(4);
    ctx.builder.mul_i32();
    ctx.builder.add_i32();
    let entry_addr = ctx.builder.set_new_local();
    ctx.builder.get_local(&entry_addr);
    ctx.builder.get_local(&entry_addr);
    ctx.builder.load_aligned_i32(0);
    ctx.builder.load_fixed_i32(mask_addr);
    ctx.builder.const_i32(1);
    ctx.builder.add_i32();
    ctx.builder.add_i32();
    ctx.builder.store_aligned_i32(0);
    ctx.builder.free_local(entry_addr);
    ctx.builder.block_end();

    ctx.builder.block_end();
    ctx.builder.free_local(tick);
}

// Leave the chain periodically so cycle_internal can safely reform the source
// after all chained activations have returned. A chain hit never leaves a tag.
fn gen_sample_cross_page_call(ctx: &mut JitContext, last_instruction_addr: u32) {
    let tick_addr = std::ptr::addr_of!(HOT_EDGE_TICK) as u32;
    ctx.builder.const_i32(tick_addr as i32);
    ctx.builder.load_fixed_i32(tick_addr);
    ctx.builder.const_i32(1);
    ctx.builder.add_i32();
    let tick = ctx.builder.tee_new_local();
    ctx.builder.store_aligned_i32(0);

    // Rotate the sample phase so alternating call sites can both be observed.
    ctx.builder.get_local(&tick);
    ctx.builder.get_local(&tick);
    ctx.builder.const_i32(HOT_EDGE_SAMPLE_SHIFT as i32);
    ctx.builder.shr_u_i32();
    ctx.builder.xor_i32();
    ctx.builder.const_i32((1 << HOT_EDGE_SAMPLE_SHIFT) - 1);
    ctx.builder.and_i32();
    ctx.builder.eqz_i32();
    ctx.builder.free_local(tick);
    ctx.builder.if_void();
        let src = (Page::page_of(last_instruction_addr).to_u32() + 1) | HOT_EDGE_PRESAMPLED;
        ctx.builder.const_i32(hot_edge_exit_src_addr() as i32);
        ctx.builder.const_i32(src as i32);
        ctx.builder.store_aligned_i32(0);
        codegen::gen_dispatch_stat_increment(ctx.builder, stat::MODULE_EXIT_CHAINABLE);
        codegen::gen_debug_track_jit_exit(ctx.builder, last_instruction_addr);
        ctx.builder.br(ctx.exit_label);
    ctx.builder.block_end();
}

// Statically-chainable direct-jump exit. With idx 4 disabled this is byte-for-byte the
// stock module exit. With idx 4 enabled, commit architectural state and tail-call a live
// compiled successor; any budget/lookup/validation miss falls through to the same exit.
// The production hit path is entirely generated wasm: fixed-memory budget guards plus a
// DOD meta/slab lookup. The meta word is the generation guard — freeing/recycling a module
// clears or republishes it before its table slot can be reused.
fn gen_chain_or_exit_to_known_successor(
    ctx: &mut JitContext,
    state_flags: CachedStateFlags,
    last_instruction_addr: u32,
) {
    if !block_chaining_enabled() || unit_walk_pages().is_some() {
        if hot_edge_regions_enabled() && unit_walk_pages().is_none() {
            // Tag the exit with its source page for cycle_internal's hot-edge sampler. Only on
            // this unchained exit: a chained one never returns to cycle_internal, and a tag it
            // left behind would pair this source with some later module's exit eip.
            ctx.builder.const_i32(hot_edge_exit_src_addr() as i32);
            ctx.builder.const_i32(Page::page_of(last_instruction_addr).to_u32() as i32 + 1);
            ctx.builder.store_aligned_i32(0);
        }
        codegen::gen_dispatch_stat_increment(ctx.builder, stat::MODULE_EXIT_CHAINABLE);
        codegen::gen_sample_exit_site(ctx.builder, last_instruction_addr);
        ctx.builder.br(ctx.exit_label);
        return;
    }

    codegen::gen_move_registers_from_locals_to_memory(ctx);
    codegen::gen_update_instruction_counter(ctx);

    // Diagnostic wrong-entry verification deliberately remains in Rust: it walks the
    // authoritative page map and is never part of the production (mode 0) hot path.
    ctx.builder.load_fixed_i32(std::ptr::addr_of!(WRONG_ENTRY_REFUSE) as u32);
    ctx.builder.if_void();
        ctx.builder.const_i32(state_flags.to_u32() as i32);
        ctx.builder.const_i32(ctx.wasm_table_index as i32);
        ctx.builder.get_local(&ctx.instruction_counter);
        ctx.builder.call_fn3_ret("jit_find_cache_entry_for_chaining");
        let packed_target = ctx.builder.tee_new_local();
        ctx.builder.const_i32(0);
        ctx.builder.set_local(&ctx.instruction_counter);
        ctx.builder.get_local(&packed_target);
        ctx.builder.const_i32(0);
        ctx.builder.ge_i32();
        ctx.builder.if_void();
            ctx.builder.get_local(&packed_target);
            ctx.builder.const_i32(0xFFFF);
            ctx.builder.and_i32();
            ctx.builder.get_local(&packed_target);
            ctx.builder.const_i32(16);
            ctx.builder.shr_u_i32();
            ctx.builder.return_call_indirect_fn1();
        ctx.builder.block_end();
        ctx.builder.free_local(packed_target);
        codegen::gen_debug_track_jit_exit(ctx.builder, last_instruction_addr);
        ctx.builder.br(ctx.exit_label);
    ctx.builder.block_end();

    // The helper-free path credits this activation once before either tail-call or exit.
    gen_tier2_note_retired(ctx);
    ctx.builder.const_i32(0);
    ctx.builder.set_local(&ctx.instruction_counter);

    let attempt = ctx.builder.block_void();

    // cycle_limit == 0 means either the legacy uninitialised default (HC disabled) or an
    // urgent scheduler exit (HC enabled). Preserve read_cycle_limit() exactly.
    let hp = unsafe { hypercall::hp_ptr() as u32 };
    ctx.builder.load_fixed_i32(hp);
    let limit = ctx.builder.set_new_local();
    ctx.builder.get_local(&limit);
    ctx.builder.eqz_i32();
    ctx.builder.if_void();
        ctx.builder.load_fixed_i32(hp + 0x008);
        ctx.builder.if_void();
            codegen::gen_dispatch_stat_increment(ctx.builder, stat::MODULE_EXIT_CHAINABLE);
            codegen::gen_dispatch_stat_increment(ctx.builder, stat::MODULE_CHAIN_BUDGET_EXIT);
            ctx.builder.br(attempt);
        ctx.builder.block_end();
        ctx.builder.const_i32(100_003);
        ctx.builder.set_local(&limit);
    ctx.builder.block_end();

    ctx.builder.load_fixed_i32(global_pointers::instruction_counter as u32);
    ctx.builder.load_fixed_i32(std::ptr::addr_of!(cpu::jit_cycle_start_instruction_counter) as u32);
    ctx.builder.sub_i32();
    ctx.builder.get_local(&limit);
    ctx.builder.geu_i32();
    ctx.builder.if_void();
        codegen::gen_dispatch_stat_increment(ctx.builder, stat::MODULE_EXIT_CHAINABLE);
        codegen::gen_dispatch_stat_increment(ctx.builder, stat::MODULE_CHAIN_BUDGET_EXIT);
        ctx.builder.br(attempt);
    ctx.builder.block_end();
    ctx.builder.load_fixed_u8(global_pointers::in_hlt as u32);
    ctx.builder.if_void();
        codegen::gen_dispatch_stat_increment(ctx.builder, stat::MODULE_EXIT_CHAINABLE);
        codegen::gen_dispatch_stat_increment(ctx.builder, stat::MODULE_CHAIN_BUDGET_EXIT);
        ctx.builder.br(attempt);
    ctx.builder.block_end();
    ctx.builder.free_local(limit);

    let lookup = ctx.builder.block_void();
    ctx.builder.load_fixed_i32(global_pointers::instruction_pointer as u32);
    let eip = ctx.builder.set_new_local();
    ctx.builder.const_i32(std::ptr::addr_of!(DISPATCH_META) as u32 as i32);
    ctx.builder.get_local(&eip);
    ctx.builder.const_i32(12);
    ctx.builder.shr_u_i32();
    ctx.builder.const_i32(8);
    ctx.builder.mul_i32();
    ctx.builder.add_i32();
    ctx.builder.load_aligned_i64(0);
    let meta = ctx.builder.set_new_local_i64();

    ctx.builder.get_local_i64(&meta);
    ctx.builder.const_i64(0);
    ctx.builder.eq_i64();
    ctx.builder.br_if(lookup);
    ctx.builder.get_local_i64(&meta);
    ctx.builder.const_i64(32);
    ctx.builder.shr_u_i64();
    ctx.builder.wrap_i64_to_i32();
    ctx.builder.const_i32(state_flags.to_u32() as i32);
    ctx.builder.ne_i32();
    ctx.builder.br_if(lookup);

    ctx.builder.get_local_i64(&meta);
    ctx.builder.const_i64(16);
    ctx.builder.shr_u_i64();
    ctx.builder.wrap_i64_to_i32();
    ctx.builder.const_i32(0xFFFF);
    ctx.builder.and_i32();
    let table_index = ctx.builder.set_new_local();

    ctx.builder.const_i32(std::ptr::addr_of!(DISPATCH_SLABS) as u32 as i32);
    ctx.builder.get_local_i64(&meta);
    ctx.builder.wrap_i64_to_i32();
    ctx.builder.const_i32(0xFFFF);
    ctx.builder.and_i32();
    ctx.builder.const_i32(0x2000);
    ctx.builder.mul_i32();
    ctx.builder.add_i32();
    ctx.builder.get_local(&eip);
    ctx.builder.const_i32(0xFFF);
    ctx.builder.and_i32();
    ctx.builder.const_i32(2);
    ctx.builder.mul_i32();
    ctx.builder.add_i32();
    ctx.builder.load_aligned_u16(0);
    let state_cell = ctx.builder.tee_new_local();
    ctx.builder.eqz_i32();
    ctx.builder.br_if(lookup);

    gen_direct_chain_entry_accounting(ctx, &table_index);
    codegen::gen_dispatch_stat_increment(ctx.builder, stat::MODULE_CHAINED_EDGE);
    ctx.builder.get_local(&state_cell);
    ctx.builder.const_i32(1);
    ctx.builder.sub_i32();
    ctx.builder.get_local(&table_index);
    ctx.builder.const_i32(cpu::WASM_TABLE_OFFSET as i32);
    ctx.builder.add_i32();
    ctx.builder.return_call_indirect_fn1();

    ctx.builder.block_end();
    codegen::gen_dispatch_stat_increment(ctx.builder, stat::MODULE_EXIT_CHAINABLE);
    codegen::gen_dispatch_stat_increment(ctx.builder, stat::MODULE_CHAIN_MISS);
    ctx.builder.block_end();

    ctx.builder.free_local(state_cell);
    ctx.builder.free_local(table_index);
    ctx.builder.free_local_i64(meta);
    ctx.builder.free_local(eip);
    codegen::gen_debug_track_jit_exit(ctx.builder, last_instruction_addr);
    ctx.builder.br(ctx.exit_label);
}

/// Attribute this activation's local guest-instruction count to its module at a real
/// module exit. Cross-module chain exits fold the same operation into their existing
/// lookup helper to avoid a second wasm call on the hottest edge.
fn gen_ret_memo_inline_probe(
    ctx: &mut JitContext,
    state_flags: CachedStateFlags,
    site: Option<IndirectSiteProbe>,
) {
    if (site.is_none() && !unsafe { JIT_RET_MEMO_INLINE }) || unsafe { JIT_TIER2_THRESHOLD } != 0 {
        return;
    }
    let miss = ctx.builder.block_void();

    ctx.builder.load_fixed_u8(std::ptr::addr_of!(TIER2_UNGATED) as u32);
    ctx.builder.br_if(miss);
    ctx.builder.load_fixed_i32(std::ptr::addr_of!(WRONG_ENTRY_REFUSE) as u32);
    ctx.builder.br_if(miss);
    if site.is_none() {
        ctx.builder.load_fixed_u8(std::ptr::addr_of!(RET_CACHE_HASH_MIX) as u32);
        ctx.builder.br_if(miss);
    }

    let hp = unsafe { hypercall::hp_ptr() as u32 };
    ctx.builder.load_fixed_i32(hp);
    let limit = ctx.builder.set_new_local();
    ctx.builder.get_local(&limit);
    ctx.builder.eqz_i32();
    ctx.builder.if_void();
        ctx.builder.load_fixed_i32(hp + 0x008);
        ctx.builder.br_if(miss);
        ctx.builder.const_i32(100_003);
        ctx.builder.set_local(&limit);
    ctx.builder.block_end();
    ctx.builder.load_fixed_i32(global_pointers::instruction_counter as u32);
    ctx.builder.load_fixed_i32(std::ptr::addr_of!(cpu::jit_cycle_start_instruction_counter) as u32);
    ctx.builder.sub_i32();
    ctx.builder.get_local(&limit);
    ctx.builder.geu_i32();
    ctx.builder.br_if(miss);
    ctx.builder.free_local(limit);
    ctx.builder.load_fixed_u8(global_pointers::in_hlt as u32);
    ctx.builder.br_if(miss);

    let packed = if let Some(site) = site {
        ctx.builder.load_fixed_i32(site.address + 8);
        codegen::gen_get_eip(ctx.builder);
        ctx.builder.ne_i32();
        ctx.builder.br_if(miss);
        ctx.builder.load_fixed_i64(site.address);
        ctx.builder.const_i64(site.tag);
        ctx.builder.ne_i64();
        ctx.builder.br_if(miss);
        ctx.builder.load_fixed_i32(site.address + 12);
        ctx.builder.load_fixed_i32(std::ptr::addr_of!(RET_CACHE_EPOCH) as u32);
        ctx.builder.ne_i32();
        ctx.builder.br_if(miss);
        ctx.builder.load_fixed_i32(site.address + 16);
        ctx.builder.set_new_local()
    }
    else {
        ctx.builder.const_i32(std::ptr::addr_of!(RET_CACHE) as u32 as i32);
        ctx.builder.load_fixed_i32(global_pointers::instruction_pointer as u32);
        let eip = ctx.builder.tee_new_local();
        ctx.builder.const_i32(2);
        ctx.builder.shr_u_i32();
        ctx.builder.load_fixed_i32(std::ptr::addr_of!(RET_CACHE_MASK) as u32);
        ctx.builder.and_i32();
        ctx.builder.const_i32(std::mem::size_of::<RetMemo>() as i32);
        ctx.builder.mul_i32();
        ctx.builder.add_i32();
        let entry = ctx.builder.set_new_local();

        ctx.builder.get_local(&entry);
        ctx.builder.load_aligned_i32(0);
        ctx.builder.get_local(&eip);
        ctx.builder.ne_i32();
        ctx.builder.br_if(miss);
        ctx.builder.free_local(eip);
        ctx.builder.get_local(&entry);
        ctx.builder.load_aligned_i32(4);
        ctx.builder.const_i32(state_flags.to_u32() as i32);
        ctx.builder.ne_i32();
        ctx.builder.br_if(miss);
        ctx.builder.get_local(&entry);
        ctx.builder.load_aligned_i32(12);
        ctx.builder.load_fixed_i32(std::ptr::addr_of!(RET_CACHE_EPOCH) as u32);
        ctx.builder.ne_i32();
        ctx.builder.br_if(miss);
        ctx.builder.get_local(&entry);
        ctx.builder.load_aligned_i32(8);
        let packed = ctx.builder.tee_new_local();
        ctx.builder.const_i32(0);
        ctx.builder.lt_i32();
        ctx.builder.br_if(miss);
        ctx.builder.free_local(entry);
        packed
    };

    ctx.builder.get_local(&packed);
    ctx.builder.const_i32(16);
    ctx.builder.shr_u_i32();
    ctx.builder.const_i32(cpu::WASM_TABLE_OFFSET as i32);
    ctx.builder.sub_i32();
    let table_index = ctx.builder.set_new_local();
    gen_direct_chain_entry_accounting(ctx, &table_index);
    ctx.builder.free_local(table_index);
    codegen::gen_dispatch_stat_increment(ctx.builder, stat::RET_CHAIN_HIT);
    codegen::gen_dispatch_stat_increment(ctx.builder, if site.is_some() {
        stat::INDIRECT_SITE_CACHE_HIT
    }
    else {
        stat::RET_MEMO_HIT
    });

    ctx.builder.get_local(&packed);
    ctx.builder.const_i32(0xFFFF);
    ctx.builder.and_i32();
    ctx.builder.get_local(&packed);
    ctx.builder.const_i32(16);
    ctx.builder.shr_u_i32();
    ctx.builder.return_call_indirect_fn1();
    ctx.builder.free_local(packed);

    ctx.builder.block_end();
}

pub fn gen_tier2_note_retired(ctx: &mut JitContext) {
    if unsafe { JIT_TIER2_THRESHOLD } == 0 {
        return;
    }
    ctx.builder.const_i32(ctx.wasm_table_index as i32);
    ctx.builder.get_local(&ctx.instruction_counter);
    ctx.builder.call_fn2("jit_tier2_note_retired");
}

fn structure_entry_blocks(structure: &[WasmStructure]) -> Vec<u32> {
    let mut nodes = structure;
    loop {
        match nodes.first() {
            Some(WasmStructure::Dispatcher(e)) => return e.clone(),
            Some(WasmStructure::Block(children)) => nodes = children,
            _ => return Vec::new(),
        }
    }
}

/// Dry run (record) -> plan -> emit; the emitted module is kept only if its pass recorded the
/// same stream as the dry run, otherwise the module is generated again with groups off.
fn jit_generate_module_guard_groups(
    structure: Vec<WasmStructure>,
    basic_blocks: &HashMap<u32, BasicBlock>,
    cpu: CpuContext,
    builder: &mut WasmBuilder,
    wasm_table_index: WasmTableIndex,
    state_flags: CachedStateFlags,
) -> Vec<(u32, u16)> {
    let entry_set: HashSet<u32> = structure_entry_blocks(&structure).into_iter().collect();
    let blocks: Vec<analysis::GgBlock> = basic_blocks
        .values()
        .map(|b| {
            let succs = if b.has_sti {
                Vec::new()
            }
            else {
                match b.ty {
                    BasicBlockType::Normal { next_block_addr, .. } => next_block_addr.into_iter().collect(),
                    BasicBlockType::ConditionalJump {
                        next_block_addr,
                        next_block_branch_taken_addr,
                        ..
                    } => next_block_addr.into_iter().chain(next_block_branch_taken_addr).collect(),
                    BasicBlockType::AbsoluteEip | BasicBlockType::Exit => Vec::new(),
                }
            };
            analysis::GgBlock {
                addr: b.addr,
                succs,
                entry: b.is_entry_block || entry_set.contains(&b.addr),
            }
        })
        .collect();

    unsafe { X87_ENTRY_FACTS.clear() };
    unsafe { CODEGEN_DRY_RUN = true };
    let (_, recorded_ok) = jit_generate_module(
        structure.clone(),
        basic_blocks,
        cpu.clone(),
        builder,
        wasm_table_index,
        state_flags,
        codegen::GgMode::Record,
        None,
    );
    unsafe { CODEGEN_DRY_RUN = false };
    if x87_entry_state_enabled() {
        x87_entry_compute(basic_blocks, &entry_set);
    }
    let log = std::mem::take(&mut builder.gg.log);
    gg_stat_add(0, 1);
    for ev in &log {
        if let analysis::GgEvent::Access { desc, top, .. } = ev {
            gg_stat_add(8, 1);
            gg_stat_add(9, desc.is_some() as u64);
            gg_stat_add(10, *top as u64);
        }
    }
    let plan = if recorded_ok {
        let (max_extent, max_slots) = unsafe { (GG_MAX_EXTENT, GG_MAX_SLOTS as u8) };
        Some(analysis::gg_plan(log, &blocks, max_extent, max_slots))
    }
    else {
        None
    };
    if let Some(plan) = plan.as_ref() {
        if !plan.converged {
            gg_stat_add(7, 1);
        }
        if plan.bail > 0 {
            gg_stat_add(11 + plan.bail as usize, 1);
        }
        gg_stat_add(5, plan.dropped_extent as u64);
        gg_stat_add(6, plan.dropped_slots as u64);
    }
    match plan {
        Some(plan) if plan.members > 0 => {
            let (entries, ok) = jit_generate_module(
                structure.clone(),
                basic_blocks,
                cpu.clone(),
                builder,
                wasm_table_index,
                state_flags,
                codegen::GgMode::Emit,
                Some(&plan),
            );
            let same = ok && builder.gg.log == plan.log;
            builder.gg.log.clear();
            if unsafe { GG_TRACE } {
                gg_trace_plan(&plan, same);
            }
            if same {
                gg_stat_add(1, 1);
                gg_stat_add(3, plan.anchors as u64);
                gg_stat_add(4, plan.members as u64);
                return entries;
            }
            gg_stat_add(if ok { 2 } else { 11 }, 1);
        },
        _ => {},
    }
    jit_generate_module(
        structure,
        basic_blocks,
        cpu,
        builder,
        wasm_table_index,
        state_flags,
        codegen::GgMode::Off,
        None,
    )
    .0
}

/// Returns the dispatcher entries and, for a guard-group pass, whether that pass is usable
/// (always true with groups off).
fn jit_generate_module(
    structure: Vec<WasmStructure>,
    basic_blocks: &HashMap<u32, BasicBlock>,
    mut cpu: CpuContext,
    builder: &mut WasmBuilder,
    wasm_table_index: WasmTableIndex,
    state_flags: CachedStateFlags,
    gg_mode: codegen::GgMode,
    gg_plan: Option<&analysis::GgPlan>,
) -> (Vec<(u32, u16)>, bool) {
    builder.reset();
    jit_block_map::begin_module();
    builder.branch_hint_mask = branch_hint_mask();
    builder.branch_hint_offset_fuzz = unsafe { JIT_BRANCH_HINT_OFFSET_FUZZ };

    let mut register_locals: Vec<WasmLocal> = (0..8)
        .map(|i| {
            builder.load_fixed_i32(global_pointers::get_reg32_offset(i));
            builder.set_new_local()
        })
        .collect();

    builder.const_i32(0);
    let instruction_counter = builder.set_new_local();

    let mut gg = codegen::GgCtx::off();
    if gg_mode != codegen::GgMode::Off {
        let base = register_locals[0].idx();
        let consecutive = register_locals.iter().enumerate().all(|(i, l)| l.idx() == base + i as u8);
        gg.mode = gg_mode;
        gg.plan = gg_plan;
        gg.debug = unsafe { GG_DEBUG };
        if !consecutive {
            gg.mismatch = true;
            gg.mode = codegen::GgMode::Off;
        }
        else {
            builder.gg.begin(base, gg_mode == codegen::GgMode::Record);
            if let Some(plan) = gg_plan {
                if builder.local_count() as u32 + plan.slots as u32 > 160 {
                    gg.mismatch = true;
                }
                else {
                    for _ in 0..plan.slots {
                        gg.slots.push(builder.new_local_uninit());
                    }
                }
            }
        }
    }

    if unsafe { JIT_SMC_EXIT_LOCAL && JIT_SMC_EXIT } {
        builder.const_i32(0);
        let l = builder.set_new_local();
        builder.smc_local = Some(l.idx());
        std::mem::forget(l);
    }

    if unsafe { JIT_X87_TOP_LOCAL } && crate::softfloat::is_fpu_relaxed() {
        builder.const_i32(0);
        let l = builder.set_new_local();
        builder.x87_top_local = Some(l.idx());
        builder.x87_top_ready = false;
        std::mem::forget(l);
    }

    // Flag-locals (idx 21): lazy-flag tuple lives in wasm locals for the whole
    // module — initialized from the memory globals here, spilled back at every
    // exit epilogue and around every non-whitelisted helper call (builder funnel).
    if flag_locals_enabled() || flag_locals_auto_enabled() && !module_has_x87(basic_blocks, &cpu) {
        let addrs: [u32; 5] = [
            global_pointers::last_op1 as u32,
            global_pointers::last_result as u32,
            global_pointers::last_op_size as u32,
            global_pointers::flags_changed as u32,
            global_pointers::flags as u32,
        ];
        let mut locals = [(0u8, 0u32); 5];
        for (i, &addr) in addrs.iter().enumerate() {
            builder.load_fixed_i32(addr);
            let l = builder.set_new_local();
            locals[i] = (l.idx(), addr);
            std::mem::forget(l); // whole-module lifetime; freed via free_flag_locals
        }
        builder.flag_locals = Some(locals);
    }

    let exit_label = builder.block_void();
    let exit_with_fault_label = builder.block_void();
    let main_loop_label = builder.loop_void();
    if unsafe { JIT_USE_LOOP_SAFETY } {
        builder.get_local(&instruction_counter);
        builder.const_i32(cpu::LOOP_COUNTER);
        builder.geu_i32();
        if cfg!(feature = "profiler") || exit_site_sampling_enabled() {
            builder.if_void();
            codegen::gen_debug_track_jit_exit(builder, 0);
            builder.br(exit_label);
            builder.block_end();
        }
        else {
            builder.br_if(exit_label);
        }
    }
    let brtable_default = builder.block_void();

    let ctx = &mut JitContext {
        cpu: &mut cpu,
        builder,
        register_locals: &mut register_locals,
        start_of_current_instruction: 0,
        exit_with_fault_label,
        exit_label,
        current_instruction: Instruction::Other,
        previous_instruction: Instruction::Other,
        fpu_simd_dirty_marked: false,
        elide_current_flags: false,
        instruction_counter,
        wasm_table_index: wasm_table_index.to_u16(),
        smc_instructions_remaining: 0,
        fastmem_writes: fastmem_writes_compile_enabled(state_flags),
        x87_local_cache: std::array::from_fn(|_| None),
        push32_write_cache: None,
        read_tlb_cache: None,
        perm_map_off: None,
        fpu_pc_cache: None,
        fpu_pc_cache_kept: false,
        cr0_fpu_ok: false,
        cr0_killed: false,
        block_last_instruction: 0,
        cf_in_flags: false,
        cf_in_flags_next: false,
        flags_mat_until: 0,
        x87_cache_kept: false,
        x87_run_left: 0,
        gg,
    };

    let entry_blocks = {
        let mut nodes = &structure;
        let result;
        loop {
            match &nodes[0] {
                WasmStructure::Dispatcher(e) => {
                    result = e.clone();
                    break;
                },
                WasmStructure::Loop { .. } => {
                    dbg_assert!(false);
                },
                WasmStructure::BasicBlock(_) => {
                    dbg_assert!(false);
                },
                // Note: We could use these blocks as entry points, which will yield
                // more entries for free, but it requires adding those to the dispatcher
                // It's to be investigated if this yields a performance improvement
                // See also the comment at the bottom of this function when creating entry
                // points
                WasmStructure::Block(children) => {
                    nodes = children;
                },
            }
        }
        result
    };

    let mut index_for_addr = HashMap::new();
    for (i, &addr) in entry_blocks.iter().enumerate() {
        dbg_assert!(i < 0x10000);
        index_for_addr.insert(addr, i as u16);
    }
    for b in basic_blocks.values() {
        if !index_for_addr.contains_key(&b.addr) {
            let i = index_for_addr.len();
            dbg_assert!(i < 0x10000);
            index_for_addr.insert(b.addr, i as u16);
        }
    }

    let mut label_for_addr: HashMap<u32, (Label, Option<u16>)> = HashMap::new();

    enum Work {
        WasmStructure(WasmStructure),
        BlockEnd {
            label: Label,
            targets: Vec<u32>,
            olds: HashMap<u32, (Label, Option<u16>)>,
        },
        LoopEnd {
            label: Label,
            entries: Vec<u32>,
            olds: HashMap<u32, (Label, Option<u16>)>,
        },
    }
    // Every address a `WasmStructure::Loop` can be entered at. The loop-safety exit is emitted
    // there, so a fallthrough edge into one can leave the module with the guest's flags visible —
    // which is what makes an overwriter past that edge no proof of deadness.
    let loop_heads = {
        fn collect(s: &WasmStructure, out: &mut HashSet<u32>) {
            match s {
                WasmStructure::Loop(children) => {
                    out.extend(children.first().unwrap().head());
                    for c in children {
                        collect(c, out);
                    }
                },
                WasmStructure::Block(children) => {
                    for c in children {
                        collect(c, out);
                    }
                },
                WasmStructure::BasicBlock(_) | WasmStructure::Dispatcher(_) => {},
            }
        }
        let mut out = HashSet::new();
        for s in &structure {
            collect(s, &mut out);
        }
        out
    };

    let mut work: VecDeque<Work> = structure
        .into_iter()
        .map(|x| Work::WasmStructure(x))
        .collect();

    while let Some(block) = work.pop_front() {
        jit_block_map::mark(ctx.builder.instruction_body_length(), match &block {
            Work::WasmStructure(WasmStructure::BasicBlock(addr)) => basic_blocks.get(addr),
            _ => None,
        });
        let next_addr: Option<Vec<u32>> = work.iter().find_map(|x| match x {
            Work::WasmStructure(l) => Some(l.head().collect()),
            _ => None,
        });
        let target_block = &ctx.builder.arg_local_initial_state.unsafe_clone();

        match block {
            Work::WasmStructure(WasmStructure::BasicBlock(addr)) => {
                let block = basic_blocks.get(&addr).unwrap();
                jit_generate_basic_block(ctx, block, basic_blocks, &loop_heads);

                if block.has_sti {
                    match block.ty {
                        BasicBlockType::ConditionalJump {
                            condition,
                            jump_offset,
                            jump_offset_is_32,
                            ..
                        } => {
                            codegen::gen_set_eip_low_bits(
                                ctx.builder,
                                page_offset_of_end(block.addr, block.end_addr),
                            );
                            codegen::gen_condition_fn(ctx, condition);
                            ctx.builder.if_void();
                            if jump_offset_is_32 {
                                codegen::gen_relative_jump(ctx.builder, jump_offset);
                            }
                            else {
                                codegen::gen_jmp_rel16(ctx.builder, jump_offset as u16);
                            }
                            ctx.builder.block_end();
                        },
                        BasicBlockType::Normal {
                            jump_offset,
                            jump_offset_is_32,
                            ..
                        } => {
                            if jump_offset_is_32 {
                                codegen::gen_set_eip_low_bits_and_jump_rel32(
                                    ctx.builder,
                                    page_offset_of_end(block.addr, block.end_addr),
                                    jump_offset,
                                );
                            }
                            else {
                                codegen::gen_set_eip_low_bits(
                                    ctx.builder,
                                    page_offset_of_end(block.addr, block.end_addr),
                                );
                                codegen::gen_jmp_rel16(ctx.builder, jump_offset as u16);
                            }
                        },
                        BasicBlockType::Exit => {},
                        BasicBlockType::AbsoluteEip => {},
                    };
                    codegen::gen_debug_track_jit_exit(ctx.builder, block.last_instruction_addr);
                    // STI forces a module exit (one instruction must run before handle_irqs).
                    // Not a chainable dispatch — count as dynamic.
                    codegen::gen_dispatch_stat_increment(ctx.builder, stat::MODULE_EXIT_DYNAMIC);
                    codegen::gen_move_registers_from_locals_to_memory(ctx);
                    codegen::gen_fn0_const(ctx.builder, "handle_irqs");
                    gen_tier2_note_retired(ctx);
                    codegen::gen_update_instruction_counter(ctx);
                    ctx.builder.return_();
                    continue;
                }

                match &block.ty {
                    BasicBlockType::Exit => {
                        // Exit this function
                        codegen::gen_debug_track_jit_exit(ctx.builder, block.last_instruction_addr);
                        codegen::gen_profiler_stat_increment(ctx.builder, stat::DIRECT_EXIT);
                        // Terminating instruction set eip at runtime (ret/int/iret/far jmp)
                        codegen::gen_dispatch_stat_increment(ctx.builder, stat::MODULE_EXIT_DYNAMIC);
                        ctx.builder.br(ctx.exit_label);
                    },
                    BasicBlockType::AbsoluteEip => {
                        // Indirect-target histogram for watched pages.
                        // Records (terminal instruction addr, runtime eip) via an import
                        // into the generated module; emitted only when the page is watched.
                        if trace_profiler::is_page_watched(Page::page_of(block.addr)) {
                            ctx.builder.const_i32(block.last_instruction_addr as i32);
                            codegen::gen_get_eip(ctx.builder);
                            ctx.builder.call_fn2("trace2_record_indirect");
                        }
                        // Module-local PIC: both statically discovered RET candidates and
                        // profiled indirect-region targets compare the exact runtime EIP and
                        // re-enter this module's dispatcher directly. Candidates must be
                        // top-dispatcher entries (index < entry_blocks.len()); anything else
                        // is skipped defensively. A miss falls through byte-for-byte to the
                        // stock in-page resolver and dynamic-chain path below.
                        let mut emitted_local_targets = HashSet::new();
                        for &(cand_virt, cand_phys) in block
                            .ret_speculation
                            .iter()
                            .chain(block.indirect_local_dispatch.iter())
                        {
                            if !emitted_local_targets.insert((cand_virt, cand_phys)) {
                                continue;
                            }
                            if let Some(&idx) = index_for_addr.get(&cand_phys) {
                                if (idx as usize) < entry_blocks.len() {
                                    codegen::gen_get_eip(ctx.builder);
                                    ctx.builder.const_i32(cand_virt);
                                    ctx.builder.eq_i32();
                                    ctx.builder.if_void();
                                    // A joined region can return to a different guest page.
                                    // The EIP comparison alone cannot validate its mapping.
                                    if hot_call_regions_enabled()
                                        && Page::page_of(cand_phys) != Page::page_of(block.addr)
                                    {
                                        codegen::gen_page_switch_check(
                                            ctx, cand_phys, block.last_instruction_addr,
                                        );
                                    }
                                    ctx.builder.const_i32(idx.into());
                                    ctx.builder.set_local(target_block);
                                    ctx.builder.br(main_loop_label);
                                    ctx.builder.block_end();
                                }
                            }
                        }

                        // Helper-free in-module DOD lookup. AbsoluteEip is reached by every
                        // guest RET and indirect call/jump; crossing the Wasm module boundary
                        // merely to perform two linear-memory loads dominated polymorphic
                        // workloads. This is the same generation-safe meta/slab lookup used by
                        // gen_chain_or_exit_to_known_successor, specialized to this module.
                        codegen::gen_profiler_stat_increment(ctx.builder, stat::INDIRECT_JUMP);
                        codegen::gen_dispatch_stat_increment(ctx.builder, stat::ABSEIP_DISPATCH);
                        let in_page_miss = ctx.builder.block_void();
                        codegen::gen_get_eip(ctx.builder);
                        let indirect_eip = ctx.builder.set_new_local();
                        ctx.builder.const_i32(std::ptr::addr_of!(DISPATCH_META) as u32 as i32);
                        ctx.builder.get_local(&indirect_eip);
                        ctx.builder.const_i32(12);
                        ctx.builder.shr_u_i32();
                        ctx.builder.const_i32(8);
                        ctx.builder.mul_i32();
                        ctx.builder.add_i32();
                        ctx.builder.load_aligned_i64(0);
                        let dispatch_meta = ctx.builder.set_new_local_i64();

                        ctx.builder.get_local_i64(&dispatch_meta);
                        ctx.builder.const_i64(0);
                        ctx.builder.eq_i64();
                        ctx.builder.br_if(in_page_miss);
                        ctx.builder.get_local_i64(&dispatch_meta);
                        ctx.builder.const_i64(32);
                        ctx.builder.shr_u_i64();
                        ctx.builder.wrap_i64_to_i32();
                        ctx.builder.const_i32(state_flags.to_u32() as i32);
                        ctx.builder.ne_i32();
                        ctx.builder.br_if(in_page_miss);
                        ctx.builder.get_local_i64(&dispatch_meta);
                        ctx.builder.const_i64(16);
                        ctx.builder.shr_u_i64();
                        ctx.builder.wrap_i64_to_i32();
                        ctx.builder.const_i32(0xFFFF);
                        ctx.builder.and_i32();
                        ctx.builder.const_i32(wasm_table_index.to_u16() as i32);
                        ctx.builder.ne_i32();
                        ctx.builder.br_if(in_page_miss);

                        ctx.builder.const_i32(std::ptr::addr_of!(DISPATCH_SLABS) as u32 as i32);
                        ctx.builder.get_local_i64(&dispatch_meta);
                        ctx.builder.wrap_i64_to_i32();
                        ctx.builder.const_i32(0xFFFF);
                        ctx.builder.and_i32();
                        ctx.builder.const_i32(0x2000);
                        ctx.builder.mul_i32();
                        ctx.builder.add_i32();
                        ctx.builder.get_local(&indirect_eip);
                        ctx.builder.const_i32(0xFFF);
                        ctx.builder.and_i32();
                        ctx.builder.const_i32(2);
                        ctx.builder.mul_i32();
                        ctx.builder.add_i32();
                        ctx.builder.load_aligned_u16(0);
                        let dispatch_cell = ctx.builder.tee_new_local();
                        ctx.builder.eqz_i32();
                        ctx.builder.br_if(in_page_miss);
                        ctx.builder.get_local(&dispatch_cell);
                        ctx.builder.const_i32(1);
                        ctx.builder.sub_i32();
                        ctx.builder.set_local(target_block);
                        ctx.builder.br(main_loop_label);
                        ctx.builder.block_end();
                        ctx.builder.free_local(dispatch_cell);
                        ctx.builder.free_local_i64(dispatch_meta);
                        ctx.builder.free_local(indirect_eip);

                        codegen::gen_profiler_stat_increment(ctx.builder, stat::INDIRECT_JUMP_NO_ENTRY);
                        codegen::gen_dispatch_stat_increment(ctx.builder, stat::MODULE_EXIT_INDIRECT);

                        // RET/indirect dynamic chaining: the in-module
                        // re-dispatch missed, but the runtime eip may hit ANOTHER compiled
                        // module — tail-call straight into it instead of round-tripping
                        // through main_loop. Same flush + packed-slot convention as
                        // gen_chain_or_exit_to_known_successor; on a chain miss we fall
                        // through to the plain module exit (the register flush is idempotent
                        // and the instruction counter was zeroed after flushing, so the
                        // epilogue's second flush/add is harmless).
                        if ret_chaining_enabled() && unit_walk_pages().is_none() {
                            codegen::gen_move_registers_from_locals_to_memory(ctx);
                            codegen::gen_update_instruction_counter(ctx);

                            let site = if unsafe { JIT_INDIRECT_SITE_CACHE && JIT_TIER2_THRESHOLD == 0 } {
                                Some(IndirectSiteProbe::new(block.last_instruction_addr, state_flags))
                            }
                            else {
                                None
                            };
                            gen_ret_memo_inline_probe(ctx, state_flags, site);

                            ctx.builder.const_i32(state_flags.to_u32() as i32);
                            ctx.builder.const_i32(ctx.wasm_table_index as i32);
                            ctx.builder.get_local(&ctx.instruction_counter);
                            ctx.builder
                                .call_fn3_ret("jit_find_cache_entry_for_dynamic_chaining");
                            let packed_target = ctx.builder.tee_new_local();

                            ctx.builder.const_i32(0);
                            ctx.builder.set_local(&ctx.instruction_counter);

                            ctx.builder.get_local(&packed_target);
                            ctx.builder.const_i32(0);
                            ctx.builder.ge_i32();
                            ctx.builder.if_void();
                            if let Some(site) = site {
                                site.gen_fill(ctx.builder, &packed_target);
                            }
                            ctx.builder.get_local(&packed_target);
                            ctx.builder.const_i32(0xFFFF);
                            ctx.builder.and_i32();
                            ctx.builder.get_local(&packed_target);
                            ctx.builder.const_i32(16);
                            ctx.builder.shr_u_i32();
                            ctx.builder.return_call_indirect_fn1();
                            ctx.builder.block_end();
                            ctx.builder.free_local(packed_target);
                        }

                        codegen::gen_debug_track_jit_exit(ctx.builder, block.last_instruction_addr);
                        ctx.builder.br(ctx.exit_label);
                    },
                    &BasicBlockType::Normal {
                        next_block_addr: None,
                        jump_offset,
                        jump_offset_is_32,
                    } => {
                        if jump_offset_is_32 {
                            codegen::gen_set_eip_low_bits_and_jump_rel32(
                                ctx.builder,
                                page_offset_of_end(block.addr, block.end_addr),
                                jump_offset,
                            );
                        }
                        else {
                            codegen::gen_set_eip_low_bits(
                                ctx.builder,
                                page_offset_of_end(block.addr, block.end_addr),
                            );
                            codegen::gen_jmp_rel16(ctx.builder, jump_offset as u16);
                        }

                        codegen::gen_profiler_stat_increment(ctx.builder, stat::DIRECT_EXIT);
                        if hot_call_regions_enabled()
                            && state_flags.is_32()
                            && jump_offset_is_32
                            && read_jit_u8(block.last_instruction_addr) == 0xE8
                            && !(0..0x1000).contains(
                                &page_offset_of_end(block.addr, block.end_addr).wrapping_add(jump_offset),
                            )
                        {
                            gen_sample_cross_page_call(ctx, block.last_instruction_addr);
                        }
                        // Direct unconditional JMP or CALL whose target is outside this module —
                        // successor eip is a compile-time constant (jump_offset). Chainable.
                        gen_chain_or_exit_to_known_successor(
                            ctx,
                            state_flags,
                            block.last_instruction_addr,
                        );
                    },
                    &BasicBlockType::Normal {
                        next_block_addr: Some(next_block_addr),
                        jump_offset,
                        jump_offset_is_32,
                    } => {
                        // Unconditional jump to next basic block
                        // - All instructions that don't change eip
                        // - Unconditional jumps

                        if Page::page_of(next_block_addr) != Page::page_of(block.addr) {
                            if jump_offset_is_32 {
                                codegen::gen_set_eip_low_bits_and_jump_rel32(
                                    ctx.builder,
                                    page_offset_of_end(block.addr, block.end_addr),
                                    jump_offset,
                                );
                            }
                            else {
                                codegen::gen_set_eip_low_bits(
                                    ctx.builder,
                                    page_offset_of_end(block.addr, block.end_addr),
                                );
                                codegen::gen_jmp_rel16(ctx.builder, jump_offset as u16);
                            }

                            codegen::gen_profiler_stat_increment(
                                ctx.builder,
                                stat::NORMAL_PAGE_CHANGE,
                            );

                            codegen::gen_page_switch_check(
                                ctx,
                                next_block_addr,
                                block.last_instruction_addr,
                            );

                            #[cfg(debug_assertions)]
                            codegen::gen_fn2_const(
                                ctx.builder,
                                "check_page_switch",
                                block.addr,
                                next_block_addr,
                            );
                        }

                        if next_addr
                            .as_ref()
                            .map_or(false, |n| n.contains(&next_block_addr))
                        {
                            // Blocks are consecutive
                            if next_addr.unwrap().len() > 1 {
                                let target_index = *index_for_addr.get(&next_block_addr).unwrap();
                                if cfg!(feature = "profiler") {
                                    ctx.builder.const_i32(target_index.into());
                                    ctx.builder.call_fn1("debug_set_dispatcher_target");
                                }
                                ctx.builder.const_i32(target_index.into());
                                ctx.builder.set_local(target_block);
                                codegen::gen_profiler_stat_increment(
                                    ctx.builder,
                                    stat::NORMAL_FALLTHRU_WITH_TARGET_BLOCK,
                                );
                            }
                            else {
                                codegen::gen_profiler_stat_increment(
                                    ctx.builder,
                                    stat::NORMAL_FALLTHRU,
                                );
                            }
                        }
                        else {
                            let &(br, target_index) = label_for_addr.get(&next_block_addr).unwrap();
                            if let Some(target_index) = target_index {
                                if cfg!(feature = "profiler") {
                                    ctx.builder.const_i32(target_index.into());
                                    ctx.builder.call_fn1("debug_set_dispatcher_target");
                                }
                                ctx.builder.const_i32(target_index.into());
                                ctx.builder.set_local(target_block);
                                codegen::gen_profiler_stat_increment(
                                    ctx.builder,
                                    stat::NORMAL_BRANCH_WITH_TARGET_BLOCK,
                                );
                            }
                            else {
                                codegen::gen_profiler_stat_increment(
                                    ctx.builder,
                                    stat::NORMAL_BRANCH,
                                );
                            }
                            ctx.builder.br(br);
                        }
                    },
                    &BasicBlockType::ConditionalJump {
                        next_block_addr,
                        next_block_branch_taken_addr,
                        condition,
                        jump_offset,
                        jump_offset_is_32,
                    } => {
                        // Conditional jump to next basic block
                        // - jnz, jc, loop, jcxz, etc.

                        // Generate:
                        // (1) condition()
                        // (2) br_if()
                        // (3) br()
                        // Except:
                        // If we need to update eip in case (2), it's replaced by if { update_eip(); br() }
                        // If case (3) can fall through to the next basic block, the branch is eliminated
                        // Dispatcher target writes can be generated in either case
                        // Condition may be inverted if it helps generate a fallthrough instead of the second branch

                        codegen::gen_profiler_stat_increment(ctx.builder, stat::CONDITIONAL_JUMP);

                        #[derive(PartialEq)]
                        enum Case {
                            BranchTaken,
                            BranchNotTaken,
                        }

                        let mut handle_case = |case: Case, is_first| {
                            // first case generates condition and *has* to branch away,
                            // second case branches unconditionally or falls through

                            if is_first {
                                if case == Case::BranchNotTaken {
                                    codegen::gen_condition_fn_negated(ctx, condition);
                                }
                                else {
                                    codegen::gen_condition_fn(ctx, condition);
                                }
                            }

                            let next_block_addr = if case == Case::BranchTaken {
                                next_block_branch_taken_addr
                            }
                            else {
                                next_block_addr
                            };

                            if let Some(next_block_addr) = next_block_addr {
                                if Page::page_of(next_block_addr) != Page::page_of(block.addr) {
                                    dbg_assert!(case == Case::BranchTaken); // currently not possible in other case
                                    if is_first {
                                        ctx.builder.if_i32();
                                    }
                                    if jump_offset_is_32 {
                                        codegen::gen_set_eip_low_bits_and_jump_rel32(
                                            ctx.builder,
                                            page_offset_of_end(block.addr, block.end_addr),
                                            jump_offset,
                                        );
                                    }
                                    else {
                                        codegen::gen_set_eip_low_bits(
                                            ctx.builder,
                                            page_offset_of_end(block.addr, block.end_addr),
                                        );
                                        codegen::gen_jmp_rel16(ctx.builder, jump_offset as u16);
                                    }

                                    codegen::gen_profiler_stat_increment(
                                        ctx.builder,
                                        stat::CONDITIONAL_JUMP_PAGE_CHANGE,
                                    );
                                    codegen::gen_page_switch_check(
                                        ctx,
                                        next_block_addr,
                                        block.last_instruction_addr,
                                    );

                                    #[cfg(debug_assertions)]
                                    codegen::gen_fn2_const(
                                        ctx.builder,
                                        "check_page_switch",
                                        block.addr,
                                        next_block_addr,
                                    );

                                    if is_first {
                                        ctx.builder.const_i32(1);
                                        ctx.builder.else_();
                                        ctx.builder.const_i32(0);
                                        ctx.builder.block_end();
                                    }
                                }

                                if next_addr
                                    .as_ref()
                                    .map_or(false, |n| n.contains(&next_block_addr))
                                {
                                    // blocks are consecutive

                                    // fallthrough, has to be second
                                    dbg_assert!(!is_first);

                                    if next_addr.as_ref().unwrap().len() > 1 {
                                        let target_index =
                                            *index_for_addr.get(&next_block_addr).unwrap();
                                        if cfg!(feature = "profiler") {
                                            ctx.builder.const_i32(target_index.into());
                                            ctx.builder.call_fn1("debug_set_dispatcher_target");
                                        }
                                        ctx.builder.const_i32(target_index.into());
                                        ctx.builder.set_local(target_block);
                                        codegen::gen_profiler_stat_increment(
                                            ctx.builder,
                                            stat::CONDITIONAL_JUMP_FALLTHRU_WITH_TARGET_BLOCK,
                                        );
                                    }
                                    else {
                                        codegen::gen_profiler_stat_increment(
                                            ctx.builder,
                                            stat::CONDITIONAL_JUMP_FALLTHRU,
                                        );
                                    }
                                }
                                else {
                                    let &(br, target_index) =
                                        label_for_addr.get(&next_block_addr).unwrap();
                                    if let Some(target_index) = target_index {
                                        if cfg!(feature = "profiler") {
                                            // Note: Currently called unconditionally, even if the
                                            // br_if below doesn't branch
                                            ctx.builder.const_i32(target_index.into());
                                            ctx.builder.call_fn1("debug_set_dispatcher_target");
                                        }
                                        ctx.builder.const_i32(target_index.into());
                                        ctx.builder.set_local(target_block);
                                    }

                                    if is_first {
                                        if cfg!(feature = "profiler") {
                                            ctx.builder.if_void();
                                            codegen::gen_profiler_stat_increment(
                                                ctx.builder,
                                                if target_index.is_some() {
                                                    stat::CONDITIONAL_JUMP_BRANCH_WITH_TARGET_BLOCK
                                                }
                                                else {
                                                    stat::CONDITIONAL_JUMP_BRANCH
                                                },
                                            );
                                            ctx.builder.br(br);
                                            ctx.builder.block_end();
                                        }
                                        else {
                                            ctx.builder.br_if(br);
                                        }
                                    }
                                    else {
                                        codegen::gen_profiler_stat_increment(
                                            ctx.builder,
                                            if target_index.is_some() {
                                                stat::CONDITIONAL_JUMP_BRANCH_WITH_TARGET_BLOCK
                                            }
                                            else {
                                                stat::CONDITIONAL_JUMP_BRANCH
                                            },
                                        );
                                        ctx.builder.br(br);
                                    }
                                }
                            }
                            else {
                                // target is outside of this module, update eip and exit
                                if is_first {
                                    ctx.builder.if_void();
                                }

                                if case == Case::BranchTaken {
                                    if jump_offset_is_32 {
                                        codegen::gen_set_eip_low_bits_and_jump_rel32(
                                            ctx.builder,
                                            page_offset_of_end(block.addr, block.end_addr),
                                            jump_offset,
                                        );
                                    }
                                    else {
                                        codegen::gen_set_eip_low_bits(
                                            ctx.builder,
                                            page_offset_of_end(block.addr, block.end_addr),
                                        );
                                        codegen::gen_jmp_rel16(ctx.builder, jump_offset as u16);
                                    }
                                }
                                else {
                                    codegen::gen_set_eip_low_bits(
                                        ctx.builder,
                                        page_offset_of_end(block.addr, block.end_addr),
                                    );
                                }

                                codegen::gen_profiler_stat_increment(
                                    ctx.builder,
                                    stat::CONDITIONAL_JUMP_EXIT,
                                );
                                // Conditional JMP leaving the module — successor eip is a
                                // compile-time constant (taken=jump_offset, not-taken=end_addr). Chainable.
                                gen_chain_or_exit_to_known_successor(
                                    ctx,
                                    state_flags,
                                    block.last_instruction_addr,
                                );

                                if is_first {
                                    ctx.builder.block_end();
                                }
                            }
                        };

                        let branch_taken_is_fallthrough = next_block_branch_taken_addr
                            .map_or(false, |addr| {
                                next_addr.as_ref().map_or(false, |n| n.contains(&addr))
                            });
                        let branch_not_taken_is_fallthrough = next_block_addr
                            .map_or(false, |addr| {
                                next_addr.as_ref().map_or(false, |n| n.contains(&addr))
                            });

                        if branch_not_taken_is_fallthrough && branch_taken_is_fallthrough {
                            let next_block_addr = next_block_addr.unwrap();
                            let next_block_branch_taken_addr =
                                next_block_branch_taken_addr.unwrap();

                            dbg_log!(
                                "Conditional control flow: fallthrough in both cases, page_switch={} next_is_multi={}",
                                Page::page_of(next_block_branch_taken_addr)
                                    != Page::page_of(block.addr),
                                next_addr.as_ref().unwrap().len() > 1,
                            );

                            dbg_assert!(
                                Page::page_of(next_block_addr) == Page::page_of(block.addr)
                            ); // currently not possible

                            if Page::page_of(next_block_branch_taken_addr)
                                != Page::page_of(block.addr)
                            {
                                codegen::gen_condition_fn(ctx, condition);
                                ctx.builder.if_void();

                                if jump_offset_is_32 {
                                    codegen::gen_set_eip_low_bits_and_jump_rel32(
                                        ctx.builder,
                                        page_offset_of_end(block.addr, block.end_addr),
                                        jump_offset,
                                    );
                                }
                                else {
                                    codegen::gen_set_eip_low_bits(
                                        ctx.builder,
                                        page_offset_of_end(block.addr, block.end_addr),
                                    );
                                    codegen::gen_jmp_rel16(ctx.builder, jump_offset as u16);
                                }

                                codegen::gen_profiler_stat_increment(
                                    ctx.builder,
                                    stat::CONDITIONAL_JUMP_PAGE_CHANGE,
                                );
                                codegen::gen_page_switch_check(
                                    ctx,
                                    next_block_branch_taken_addr,
                                    block.last_instruction_addr,
                                );

                                #[cfg(debug_assertions)]
                                codegen::gen_fn2_const(
                                    ctx.builder,
                                    "check_page_switch",
                                    block.addr,
                                    next_block_branch_taken_addr,
                                );

                                dbg_assert!(next_addr.unwrap().len() > 1);

                                let target_index_taken =
                                    *index_for_addr.get(&next_block_branch_taken_addr).unwrap();
                                let target_index_not_taken =
                                    *index_for_addr.get(&next_block_addr).unwrap();

                                ctx.builder.const_i32(target_index_taken.into());
                                ctx.builder.set_local(target_block);

                                ctx.builder.else_();
                                ctx.builder.const_i32(target_index_not_taken.into());
                                ctx.builder.set_local(target_block);

                                ctx.builder.block_end();
                            }
                            else if next_addr.unwrap().len() > 1 {
                                let target_index_taken =
                                    *index_for_addr.get(&next_block_branch_taken_addr).unwrap();
                                let target_index_not_taken =
                                    *index_for_addr.get(&next_block_addr).unwrap();

                                codegen::gen_condition_fn(ctx, condition);
                                ctx.builder.if_i32();
                                ctx.builder.const_i32(target_index_taken.into());
                                ctx.builder.else_();
                                ctx.builder.const_i32(target_index_not_taken.into());
                                ctx.builder.block_end();
                                ctx.builder.set_local(target_block);
                            }
                        }
                        else if branch_taken_is_fallthrough {
                            handle_case(Case::BranchNotTaken, true);
                            handle_case(Case::BranchTaken, false);
                        }
                        else {
                            handle_case(Case::BranchTaken, true);
                            handle_case(Case::BranchNotTaken, false);
                        }
                    },
                }
            },
            Work::WasmStructure(WasmStructure::Dispatcher(entries)) => {
                profiler::stat_increment(stat::COMPILE_DISPATCHER);

                if cfg!(feature = "profiler") {
                    ctx.builder.get_local(target_block);
                    ctx.builder.const_i32(index_for_addr.len() as i32);
                    ctx.builder.call_fn2("check_dispatcher_target");
                }

                if entries.len() > BRTABLE_CUTOFF {
                    // generate a brtable
                    codegen::gen_profiler_stat_increment(ctx.builder, stat::DISPATCHER_LARGE);
                    let mut cases = Vec::new();
                    for &addr in &entries {
                        let &(label, target_index) = label_for_addr.get(&addr).unwrap();
                        let &index = index_for_addr.get(&addr).unwrap();
                        dbg_assert!(target_index.is_none() || target_index == Some(index));
                        while index as usize >= cases.len() {
                            cases.push(brtable_default);
                        }
                        cases[index as usize] = label;
                    }
                    ctx.builder.get_local(target_block);
                    ctx.builder.brtable(brtable_default, &mut cases.iter());
                }
                else {
                    // generate a if target == block.addr then br block.label ...
                    codegen::gen_profiler_stat_increment(ctx.builder, stat::DISPATCHER_SMALL);
                    let nexts: HashSet<u32> = next_addr
                        .as_ref()
                        .map_or(HashSet::new(), |nexts| nexts.iter().copied().collect());
                    for &addr in &entries {
                        if nexts.contains(&addr) {
                            continue;
                        }
                        let index = *index_for_addr.get(&addr).unwrap();
                        let &(label, _) = label_for_addr.get(&addr).unwrap();
                        ctx.builder.get_local(target_block);
                        ctx.builder.const_i32(index.into());
                        ctx.builder.eq_i32();
                        ctx.builder.br_if(label);
                    }
                }
            },
            Work::WasmStructure(WasmStructure::Loop(children)) => {
                profiler::stat_increment(stat::COMPILE_WASM_LOOP);

                let entries: Vec<u32> = children[0].head().collect();
                let label = ctx.builder.loop_void();
                codegen::gen_profiler_stat_increment(ctx.builder, stat::LOOP);

                if entries.len() == 1 && loop_eip_lazy_enabled() && !cfg!(feature = "profiler") {
                    let addr = entries[0];
                    profiler::stat_increment(stat::COMPILE_WITH_LOOP_SAFETY);
                    if unsafe { JIT_USE_LOOP_SAFETY } {
                        ctx.builder.get_local(&ctx.instruction_counter);
                        ctx.builder.const_i32(cpu::LOOP_COUNTER);
                        ctx.builder.geu_i32();
                        ctx.builder.if_void();
                        codegen::gen_set_eip_low_bits(ctx.builder, addr as i32 & 0xFFF);
                        ctx.builder.br(exit_label);
                        ctx.builder.block_end();
                    }
                }
                else if entries.len() == 1 {
                    let addr = entries[0];
                    codegen::gen_set_eip_low_bits(ctx.builder, addr as i32 & 0xFFF);
                    profiler::stat_increment(stat::COMPILE_WITH_LOOP_SAFETY);
                    codegen::gen_profiler_stat_increment(ctx.builder, stat::LOOP_SAFETY);
                    if unsafe { JIT_USE_LOOP_SAFETY } {
                        ctx.builder.get_local(&ctx.instruction_counter);
                        ctx.builder.const_i32(cpu::LOOP_COUNTER);
                        ctx.builder.geu_i32();
                        if cfg!(feature = "profiler") || exit_site_sampling_enabled() {
                            ctx.builder.if_void();
                            codegen::gen_debug_track_jit_exit(ctx.builder, addr);
                            ctx.builder.br(exit_label);
                            ctx.builder.block_end();
                        }
                        else {
                            ctx.builder.br_if(exit_label);
                        }
                    }
                }
                else if unsafe { JIT_USE_LOOP_SAFETY && JIT_MULTI_ENTRY_LOOP_SAFETY } {
                    ctx.builder.get_local(&ctx.instruction_counter);
                    ctx.builder.const_i32(cpu::LOOP_COUNTER);
                    ctx.builder.geu_i32();
                    ctx.builder.if_void();
                    for &addr in entries.iter() {
                        let index = *index_for_addr.get(&addr).unwrap();
                        ctx.builder.get_local(target_block);
                        ctx.builder.const_i32(index.into());
                        ctx.builder.eq_i32();
                        ctx.builder.if_void();
                        codegen::gen_set_eip_low_bits(ctx.builder, addr as i32 & 0xFFF);
                        ctx.builder.br(exit_label);
                        ctx.builder.block_end();
                    }
                    ctx.builder.block_end();
                }

                let mut olds = HashMap::new();
                for &target in entries.iter() {
                    let index = if entries.len() == 1 {
                        None
                    }
                    else {
                        Some(*index_for_addr.get(&target).unwrap())
                    };
                    let old = label_for_addr.insert(target, (label, index));
                    if let Some(old) = old {
                        olds.insert(target, old);
                    }
                }

                work.push_front(Work::LoopEnd {
                    label,
                    entries,
                    olds,
                });
                for c in children.into_iter().rev() {
                    work.push_front(Work::WasmStructure(c));
                }
            },
            Work::LoopEnd {
                label,
                entries,
                olds,
            } => {
                for target in entries {
                    let old = label_for_addr.remove(&target);
                    dbg_assert!(old.map(|(l, _)| l) == Some(label));
                }
                for (target, old) in olds {
                    let old = label_for_addr.insert(target, old);
                    dbg_assert!(old.is_none());
                }

                ctx.builder.block_end();
            },
            Work::WasmStructure(WasmStructure::Block(children)) => {
                profiler::stat_increment(stat::COMPILE_WASM_BLOCK);

                let targets = next_addr.clone().unwrap();
                let label = ctx.builder.block_void();
                let mut olds = HashMap::new();
                for &target in targets.iter() {
                    let index = if targets.len() == 1 {
                        None
                    }
                    else {
                        Some(*index_for_addr.get(&target).unwrap())
                    };
                    let old = label_for_addr.insert(target, (label, index));
                    if let Some(old) = old {
                        olds.insert(target, old);
                    }
                }

                work.push_front(Work::BlockEnd {
                    label,
                    targets,
                    olds,
                });
                for c in children.into_iter().rev() {
                    work.push_front(Work::WasmStructure(c));
                }
            },
            Work::BlockEnd {
                label,
                targets,
                olds,
            } => {
                for target in targets {
                    let old = label_for_addr.remove(&target);
                    dbg_assert!(old.map(|(l, _)| l) == Some(label));
                }
                for (target, old) in olds {
                    let old = label_for_addr.insert(target, old);
                    dbg_assert!(old.is_none());
                }

                ctx.builder.block_end();
            },
        }
    }

    dbg_assert!(label_for_addr.is_empty());
    jit_block_map::mark(ctx.builder.instruction_body_length(), None);

    {
        ctx.builder.block_end(); // default case for the brtable
        // A dispatch index with no matching case is a STALE dispatch — a recycled
        // wasm_table_index whose old tlb_code state_table wasn't swept yet, or a
        // racing invalidation mid-slice. Every path that can land here (module
        // entry, in-page re-dispatch, ret-speculation) has already materialized
        // the runtime instruction_pointer, so the recoverable move is a clean
        // module exit: the interpreter re-resolves the eip through the normal
        // cache path (worst case: recompile). `unreachable` turned this race
        // into a fatal wasm trap. Debug builds still flag it via check_dispatcher_target.
        codegen::gen_sample_exit_site(ctx.builder, 0);
        ctx.builder.br(ctx.exit_label);
    }
    {
        ctx.builder.block_end(); // main loop
    }
    {
        // exit-with-fault case
        ctx.builder.block_end();
        codegen::gen_move_registers_from_locals_to_memory(ctx);
        codegen::gen_fn0_const(ctx.builder, "trigger_fault_end_jit");
        gen_tier2_note_retired(ctx);
        codegen::gen_update_instruction_counter(ctx);
        ctx.builder.return_();
    }
    {
        // exit
        ctx.builder.block_end();
        codegen::gen_move_registers_from_locals_to_memory(ctx);
        gen_tier2_note_retired(ctx);
        codegen::gen_update_instruction_counter(ctx);
    }

    for local in ctx.register_locals.drain(..) {
        ctx.builder.free_local(local);
    }
    ctx.builder
        .free_local(ctx.instruction_counter.unsafe_clone());
    ctx.builder.free_flag_locals();
    for frame in ctx.gg.slots.drain(..) {
        ctx.builder.free_local(frame);
    }
    let gg_usable = !ctx.gg.mismatch;
    ctx.builder.gg.end();

    if unsafe { JIT_FUNCTION_NAMES } {
        // `g<entry addr, 8 hex>@t<wasm table index>`. The ADDRESS is authoritative (table
        // slots are recycled — 28 were observed under more than one code offset); the table
        // index is the cross-check that joins a frame to a `bottleship.hotblocks` row.
        // Entry blocks are sorted, so the name is stable for a given module shape.
        let primary = entry_blocks.iter().copied().min().unwrap_or(0);
        let name = &mut ctx.builder.function_name;
        name.clear();
        name.push(b'g');
        for i in (0..8).rev() {
            name.push(b"0123456789abcdef"[((primary >> (i * 4)) & 0xF) as usize]);
        }
        name.extend(b"@t");
        let mut n = wasm_table_index.to_u16();
        let start = name.len();
        loop {
            name.push(b'0' + (n % 10) as u8);
            n /= 10;
            if n == 0 {
                break;
            }
        }
        name[start..].reverse();
    }

    jit_block_map::end_module(ctx.builder.instruction_body_length());
    ctx.builder.finish();

    let entries = Vec::from_iter(entry_blocks.iter().map(|addr| {
        let block = basic_blocks.get(&addr).unwrap();
        let index = *index_for_addr.get(&addr).unwrap();

        profiler::stat_increment(stat::COMPILE_ENTRY_POINT);

        dbg_assert!(block.addr < block.end_addr);
        // Note: We also insert blocks that weren't originally marked as entries here
        //       This doesn't have any downside, besides making the hash table slightly larger

        (block.addr, index)
    }));

    for b in basic_blocks.values() {
        if b.is_entry_block {
            dbg_assert!(entries.iter().find(|(addr, _)| *addr == b.addr).is_some());
        }
    }

    return (entries, gg_usable);
}

/// True if the instruction at `eip` is an x87 escape, after prefixes.
fn opcode_may_write_cr0(eip: u32) -> bool {
    let mut addr = eip;
    for _ in 0..4 {
        match read_jit_u8(addr) {
            0x26 | 0x2E | 0x36 | 0x3E | 0x64 | 0x65 | 0x66 | 0x67 | 0xF0 | 0xF2 | 0xF3 => {
                addr = addr.wrapping_add(1);
            },
            0x0F => {
                return match read_jit_u8(addr.wrapping_add(1)) {
                    0x01 | 0x06 | 0x22 => true,
                    _ => false,
                }
            },
            0x9A | 0xCC | 0xCD | 0xCE | 0xCF | 0xEA | 0xFF => return true,
            _ => return false,
        }
    }
    true
}

fn module_has_x87(basic_blocks: &HashMap<u32, BasicBlock>, cpu: &CpuContext) -> bool {
    let mut total = 0u32;
    let mut x87 = 0u32;
    for block in basic_blocks.values() {
        let mut addr = block.addr;
        while addr < block.end_addr {
            total += 1;
            if opcode_is_x87(addr) || read_jit_u8(addr) == 0x9B {
                x87 += 1;
            }
            let mut next = CpuContext { eip: addr, ..*cpu };
            analysis::analyze_step(&mut next);
            if next.eip <= addr {
                break;
            }
            addr = next.eip;
        }
    }
    x87 * 20 > total
}

fn opcode_is_x87(eip: u32) -> bool {
    let mut addr = eip;
    for _ in 0..4 {
        match read_jit_u8(addr) {
            0x26 | 0x2E | 0x36 | 0x3E | 0x64 | 0x65 | 0x66 | 0x67 | 0xF0 | 0xF2 | 0xF3 => {
                addr = addr.wrapping_add(1);
            },
            op => return (0xD8..=0xDF).contains(&op),
        }
    }
    false
}

/// True if the instruction at `eip` MAY be an MMX op (0F-escape into the MMX opcode
/// ranges, incl. EMMS 0F 77), after prefixes. MMX registers alias fpu_st storage
/// (get_reg_mmx_offset), so these mutate st memory behind the x87 local cache exactly
/// like raw x87 helpers do — the emission loop must invalidate live slots after them.
/// Deliberately conservative: prefixed SSE forms of the same opcodes (66/F2/F3) match
/// too, costing only a spurious runtime invalidate when x87 slots happen to be live.
fn opcode_is_mmx(eip: u32) -> bool {
    let mut addr = eip;
    for _ in 0..4 {
        match read_jit_u8(addr) {
            0x26 | 0x2E | 0x36 | 0x3E | 0x64 | 0x65 | 0x66 | 0x67 | 0xF0 | 0xF2 | 0xF3 => {
                addr = addr.wrapping_add(1);
            },
            0x0F => {
                let op = read_jit_u8(addr.wrapping_add(1));
                return (0x60..=0x77).contains(&op)
                    || op == 0x7E
                    || op == 0x7F
                    || (0xD1..=0xFE).contains(&op);
            },
            _ => return false,
        }
    }
    false
}

fn jit_generate_basic_block(
    ctx: &mut JitContext,
    block: &BasicBlock,
    basic_blocks: &HashMap<u32, BasicBlock>,
    loop_heads: &HashSet<u32>,
) {
    let needs_eip_updated = match block.ty {
        BasicBlockType::Exit => true,
        _ => false,
    };

    profiler::stat_increment(stat::COMPILE_BASIC_BLOCK);
    let (cr0_in, dirty_in) = x87_entry_in(block.addr);
    ctx.block_last_instruction = block.last_instruction_addr;
    ctx.cr0_fpu_ok = cr0_in;
    ctx.cr0_killed = false;
    let mut instructions_done = 0u32;
    ctx.builder.x87_top_ready = false;

    let start_addr = block.addr;
    let last_instruction_addr = block.last_instruction_addr;
    let stop_addr = block.end_addr;

    // First iteration of do-while assumes the caller confirms this condition
    dbg_assert!(page_tails_enabled() || !is_near_end_of_page(start_addr));

    if cfg!(feature = "profiler") {
        ctx.builder.const_i32(start_addr as i32);
        ctx.builder.call_fn1("enter_basic_block");
    }

    if ctx.gg.mode != codegen::GgMode::Off {
        ctx.builder.gg.log.push(analysis::GgEvent::Block(block.addr));
    }

    if unsafe { gm8_model_loop_head(start_addr) } {
        codegen::gen_gm8_model_run(ctx);
    }
    let lookup_kind = unsafe { gm8_lookup_loop_kind(start_addr) };
    if lookup_kind != 0 {
        codegen::gen_gm8_lookup_loop(ctx, lookup_kind, start_addr);
    }

    if block_is_straddle(block) {
        codegen::gen_straddle_check(ctx, start_addr);
        if !codegen_dry_run() {
            unsafe { STRADDLES_COMPILED = STRADDLES_COMPILED.saturating_add(1) }
        }
    }

    ctx.builder.get_local(&ctx.instruction_counter);
    ctx.builder.const_i32(block.number_of_instructions as i32);
    ctx.builder.add_i32();
    ctx.builder.set_local(&ctx.instruction_counter);

    // Block-chaining: count every basic-block execution. INTRA_MODULE_EDGE is derived as
    // BLOCK_EXECUTION - MODULE_REENTRY in the readout (each module run executes one entry block via
    // dispatch; every further block it runs was reached by an in-module edge).
    codegen::gen_dispatch_stat_increment(ctx.builder, stat::BLOCK_EXECUTION);

    // Tier-2 trace-compiler: per-block exec
    // counter + CFG registration for watched pages. Emits one fixed-address u64 increment;
    // nothing is emitted for unwatched pages (zero cost when profiling is off).
    if trace_profiler::is_enabled()
        && !codegen_dry_run()
        && trace_profiler::is_page_watched(Page::page_of(block.addr))
    {
        let (kind, condition, succ_fallthrough, succ_taken) = match block.ty {
            BasicBlockType::Normal { next_block_addr, .. } => {
                (trace_profiler::KIND_NORMAL, 0u8, next_block_addr.unwrap_or(0), 0)
            },
            BasicBlockType::ConditionalJump {
                next_block_addr,
                next_block_branch_taken_addr,
                condition,
                ..
            } => (
                trace_profiler::KIND_CONDITIONAL,
                condition,
                next_block_addr.unwrap_or(0),
                next_block_branch_taken_addr.unwrap_or(0),
            ),
            BasicBlockType::AbsoluteEip => (trace_profiler::KIND_ABSOLUTE_EIP, 0, 0, 0),
            BasicBlockType::Exit => (trace_profiler::KIND_EXIT, 0, 0, 0),
        };
        if let Some(counter_addr) = trace_profiler::register_block(trace_profiler::BlockRecord {
            addr: block.addr,
            last_instruction_addr: block.last_instruction_addr,
            end_addr: block.end_addr,
            kind,
            condition,
            succ_fallthrough,
            succ_taken,
            number_of_instructions: block.number_of_instructions,
            is_entry_block: block.is_entry_block,
            slot: u32::MAX,
        }) {
            ctx.builder.increment_fixed_i64(counter_addr, 1);
        }
    }

    ctx.cpu.eip = start_addr;
    ctx.current_instruction = Instruction::Other;
    ctx.previous_instruction = Instruction::Other;
    ctx.fpu_simd_dirty_marked = dirty_in;
    ctx.elide_current_flags = false;
    let mut instruction_index_in_block: u32 = 0;
    ctx.builder.pending_flags = None;
    ctx.flags_mat_until = 0;
    let mut cond_skip_open: Option<(bool, bool)> = None;

    loop {
        // Eight bytes, not four: the operand-form census needs the SIB byte, and a
        // prefixed 0F opcode pushes it past the fourth. Gated at RUNTIME (the census is a
        // switch now, not a build), so production reads nothing and emits nothing.
        let mut instruction: u64 = 0;
        if opstats::opstats_enabled() {
            instruction = (memory::read32s(ctx.cpu.eip) as u32 as u64)
                | ((memory::read32s(ctx.cpu.eip + 4) as u32 as u64) << 32);
            opstats::gen_opstats(ctx.builder, instruction);
            if !codegen_dry_run() {
                opstats::record_opstat_compiled(instruction);
            }
        }

        if ctx.cpu.eip == last_instruction_addr {
            // Before the last instruction:
            // - Set eip to *after* the instruction
            // - Set previous_eip to *before* the instruction
            if needs_eip_updated {
                codegen::gen_set_previous_eip_offset_from_eip_with_low_bits(
                    ctx.builder,
                    last_instruction_addr as i32 & 0xFFF,
                );
                codegen::gen_set_eip_low_bits(ctx.builder, page_offset_of_end(start_addr, stop_addr));
            }
        }

        if cond_skip_open.is_none()
            && cond_skip_enabled()
            && ctx.cpu.eip != last_instruction_addr
            && ctx.x87_run_left == 0
            && cond_skip_at(ctx.cpu.eip)
        {
            let condition = read_jit_u8(ctx.cpu.eip) as u8;
            gen_cond_skip_fence(ctx);
            if ctx.builder.x87_top_local.is_some() && !ctx.builder.x87_top_ready {
                ctx.builder.x87_top_init();
            }
            codegen::gen_condition_fn_negated(ctx, condition);
            ctx.builder.if_void();
            if !codegen_dry_run() {
                unsafe { COND_SKIPS_COMPILED = COND_SKIPS_COMPILED.saturating_add(1) }
            }
            cond_skip_open = Some((ctx.cr0_fpu_ok, ctx.fpu_simd_dirty_marked));
            ctx.cpu.eip += 2;
            ctx.previous_instruction = Instruction::Other;
            ctx.current_instruction = Instruction::Other;
            instructions_done += 1;
            continue;
        }

        if ctx.x87_run_left == 0
            && x87_runs_enabled()
            && cond_skip_open.is_none()
            && ctx.cpu.eip != last_instruction_addr
        {
            ctx.cpu.prefixes = 0;
            if ctx.cpu.asize_32() {
                let include_last = x87_run_tail_enabled()
                    && !needs_eip_updated
                    && matches!(block.ty, BasicBlockType::Normal { .. });
                let run = x87_run_scan(ctx.cpu.eip, last_instruction_addr, include_last);
                if run.len() >= 2 {
                    ctx.x87_run_left = run.len() as u32;
                    codegen::gen_x87_run(ctx, &run);
                }
            }
        }

        let wasm_length_before = ctx.builder.instruction_body_length();
        ctx.builder.code_write_call_seen = false;

        ctx.start_of_current_instruction = ctx.cpu.eip;
        let start_eip = ctx.cpu.eip;
        ctx.elide_current_flags =
            should_elide_current_flags(&*ctx.cpu, start_eip, block, basic_blocks, loop_heads);
        let mut flags_mat: Option<(PendingFlags, u32)> = None;
        if !ctx.elide_current_flags
            && flags_fault_mat_enabled()
            && dead_flag_elision_enabled()
            && cond_skip_open.is_none()
        {
            if let Some((until, clobber)) = flags_dead_through_faults(&*ctx.cpu, start_eip, block) {
                if let Some(p) = flags_mat_recipe(ctx, start_eip, clobber) {
                    ctx.elide_current_flags = true;
                    flags_mat = Some((p, until));
                    if !codegen_dry_run() {
                        unsafe { FLAGS_FAULT_MAT_COMPILED = FLAGS_FAULT_MAT_COMPILED.wrapping_add(1) }
                    }
                }
            }
        }
        // Relaxed x87 wrappers set this when they keep the st cache coherent.
        ctx.x87_cache_kept = false;
        ctx.fpu_pc_cache_kept = false;
        let mut instruction_flags = 0;
        if ctx.gg.mode != codegen::GgMode::Off {
            ctx.gg.binds.clear();
            ctx.builder.gg.in_insn = true;
            ctx.builder.gg.insn_depth = ctx.builder.depth();
            if analysis::gg_insn_is_kill_all(start_eip, &|a| read_jit_u8(a)) {
                ctx.builder.gg.log.push(analysis::GgEvent::Barrier);
            }
        }
        dbg_assert!(instruction_index_in_block < block.number_of_instructions);
        ctx.smc_instructions_remaining =
            block.number_of_instructions.saturating_sub(instruction_index_in_block);
        instruction_index_in_block += 1;
        if ctx.builder.x87_top_local.is_some() && !ctx.builder.x87_top_ready && opcode_is_x87(ctx.cpu.eip) {
            ctx.builder.x87_top_init();
        }
        if fwait_inline_enabled() && read_jit_u8(ctx.cpu.eip) == 0x9B {
            ctx.cpu.prefixes = 0;
            ctx.start_of_current_instruction = ctx.cpu.eip;
            ctx.cpu.read_imm8();
            codegen::gen_fwait_inline(ctx);
        }
        else {
            ctx.cf_in_flags = mem::replace(&mut ctx.cf_in_flags_next, false);
            jit_instructions::jit_instruction(ctx, &mut instruction_flags);
            ctx.cf_in_flags = false;
        }
        if ctx.flags_mat_until == start_eip {
            ctx.builder.pending_flags = None;
            ctx.flags_mat_until = 0;
        }
        if let Some((p, until)) = flags_mat {
            ctx.builder.pending_flags = Some(p);
            ctx.flags_mat_until = until;
        }
        let end_eip = ctx.cpu.eip;
        if ctx.cr0_fpu_ok && opcode_may_write_cr0(start_eip) {
            ctx.cr0_fpu_ok = false;
        }
        if opcode_may_write_cr0(start_eip) {
            ctx.cr0_killed = true;
        }

        // The PC predicate is deliberately narrower than the generic ST cache:
        // it survives only through an uninterrupted run of relaxed arithmetic.
        // Thus every possible control-word writer/restorer is an implicit fence.
        if ctx.fpu_pc_cache.is_some() && !ctx.fpu_pc_cache_kept {
            codegen::gen_fpu_pc_cache_free(ctx);
        }

        // Raw x87 helpers mutate TOP/st memory behind the local cache; MMX ops
        // (incl. EMMS) alias the same fpu_st storage and must invalidate too.
        if !ctx.x87_cache_kept
            && ctx.x87_local_cache.iter().any(|s| s.is_some())
            && (opcode_is_x87(start_eip) || opcode_is_mmx(start_eip))
        {
            codegen::gen_x87_local_cache_invalidate_all_runtime(ctx);
        }
        ctx.builder.gg.in_insn = false;
        if ctx.x87_run_left > 0 {
            ctx.x87_run_left -= 1;
            if ctx.x87_run_left == 0 {
                codegen::gen_x87_run_join(ctx);
            }
        }
        instructions_done += 1;
        if let Some((cr0_fpu_ok, fpu_simd_dirty_marked)) = cond_skip_open.take() {
            gen_cond_skip_fence(ctx);
            ctx.builder.else_();
            ctx.builder.get_local(&ctx.instruction_counter);
            ctx.builder.const_i32(1);
            ctx.builder.sub_i32();
            ctx.builder.set_local(&ctx.instruction_counter);
            ctx.builder.block_end();
            ctx.cr0_fpu_ok = cr0_fpu_ok;
            ctx.fpu_simd_dirty_marked = fpu_simd_dirty_marked;
            ctx.current_instruction = Instruction::Other;
        }
        if smc_exit_enabled()
            && ctx.builder.code_write_call_seen
            && ctx.x87_run_left == 0
            && (start_eip != last_instruction_addr
                || matches!(block.ty, BasicBlockType::Normal { jump_offset: 0, .. }))
        {
            codegen::gen_smc_exit_check(
                ctx,
                page_offset_of_end(start_addr, end_eip),
                block.number_of_instructions - instructions_done,
            );
        }

        let instruction_length = end_eip - start_eip;
        let was_block_boundary = instruction_flags & JIT_INSTR_BLOCK_BOUNDARY_FLAG != 0;

        let wasm_length = ctx.builder.instruction_body_length() - wasm_length_before;
        if !codegen_dry_run() {
            opstats::record_opstat_size_wasm(instruction, wasm_length as u64);
        }

        dbg_assert!((end_eip == stop_addr) == (start_eip == last_instruction_addr));
        dbg_assert!(instruction_length < MAX_INSTRUCTION_LENGTH);

        let end_addr = ctx.cpu.eip;

        if end_addr == stop_addr {
            // no page was crossed
            dbg_assert!(Page::page_of(end_addr - 1) == Page::page_of(start_addr));
            codegen::gen_x87_local_cache_free_all(ctx);
            codegen::gen_push32_write_cache_free(ctx);
            codegen::gen_read_tlb_cache_free(ctx);
            codegen::gen_perm_map_off_free(ctx);
            codegen::gen_fpu_pc_cache_free(ctx);
            break;
        }

        if was_block_boundary
            || !page_tails_enabled() && is_near_end_of_page(end_addr)
            || end_addr > stop_addr
        {
            dbg_log!(
                "Overlapping basic blocks start={:x} expected_end={:x} end={:x} was_block_boundary={} near_end_of_page={}",
                start_addr,
                stop_addr,
                end_addr,
                was_block_boundary,
                is_near_end_of_page(end_addr)
            );
            dbg_assert!(false);
            codegen::gen_x87_local_cache_free_all(ctx);
            codegen::gen_push32_write_cache_free(ctx);
            codegen::gen_read_tlb_cache_free(ctx);
            codegen::gen_perm_map_off_free(ctx);
            codegen::gen_fpu_pc_cache_free(ctx);
            break;
        }

        let produced = mem::replace(&mut ctx.current_instruction, Instruction::Other);
        if flag_carry_neutral_enabled()
            && matches!(produced, Instruction::Other)
            && opcode_is_flag_neutral(start_eip)
        {
            let carried = mem::replace(&mut ctx.previous_instruction, Instruction::Other);
            ctx.previous_instruction = carried.through_neutral();
        }
        else {
            ctx.previous_instruction = produced;
        }
    }
    if codegen_dry_run() && x87_entry_state_enabled() {
        unsafe {
            X87_ENTRY_FACTS.push((block.addr, ctx.cr0_fpu_ok, !ctx.cr0_killed, ctx.fpu_simd_dirty_marked));
        }
    }
}

fn gen_cond_skip_fence(ctx: &mut JitContext) {
    codegen::gen_x87_local_cache_free_all(ctx);
    codegen::gen_push32_write_cache_free(ctx);
    codegen::gen_read_tlb_cache_free(ctx);
    codegen::gen_perm_map_off_free(ctx);
    codegen::gen_fpu_pc_cache_free(ctx);
    if ctx.gg.mode != codegen::GgMode::Off {
        ctx.builder.gg.log.push(analysis::GgEvent::Barrier);
    }
}

fn x87_run_modrm_length(addr: u32) -> u32 {
    let modrm = read_jit_u8(addr);
    if modrm >= 0xC0 {
        return 1;
    }
    let mode = modrm >> 6;
    let rm = modrm & 7;
    let mut len = 1;
    if rm == 4 {
        let sib = read_jit_u8(addr + 1);
        len += 1;
        if mode == 0 && sib & 7 == 5 {
            len += 4;
        }
    }
    else if mode == 0 && rm == 5 {
        len += 4;
    }
    match mode {
        1 => len + 1,
        2 => len + 4,
        _ => len,
    }
}

fn x87_run_decode(addr: u32) -> Option<codegen::X87RunOp> {
    use codegen::{FpuFastBinOp as B, X87RunMem as M, X87RunOp as O};
    let opcode = read_jit_u8(addr);
    let modrm = read_jit_u8(addr + 1);
    let reg = (modrm >> 3 & 7) as u32;
    let rm = (modrm & 7) as u32;
    let is_mem = modrm < 0xC0;
    let binop = |r: u32| match r {
        0 => Some(B::Add),
        1 => Some(B::Mul),
        4 => Some(B::Sub),
        5 => Some(B::SubR),
        6 => Some(B::Div),
        7 => Some(B::DivR),
        _ => None,
    };
    match (opcode, is_mem, reg) {
        (0xD8, true, 2) => Some(O::ComMem(M::M32, 0)),
        (0xD8, true, 3) => Some(O::ComMem(M::M32, 1)),
        (0xD8, false, 2) => Some(O::ComSti(rm, 0)),
        (0xD8, false, 3) => Some(O::ComSti(rm, 1)),
        (0xD8, true, r) => binop(r).map(|op| O::BinMem(op, M::M32)),
        (0xD8, false, r) => binop(r).map(|op| O::BinSti { op, sti: rm, target: 0, pop: false }),
        (0xD9, true, 0) => Some(O::PushMem(M::M32)),
        (0xD9, false, 0) => Some(O::PushSti(rm)),
        (0xD9, false, 1) => Some(O::Fxch(rm)),
        (0xD9, true, 2) => Some(O::StoreMem { m64: false, pop: false }),
        (0xD9, true, 3) => Some(O::StoreMem { m64: false, pop: true }),
        (0xD9, false, 4) if rm == 0 => Some(O::Chs),
        (0xD9, false, 4) if rm == 1 => Some(O::Abs),
        (0xD9, false, 5) if rm == 0 => Some(O::PushConst(1.0)),
        (0xD9, false, 5) if rm == 6 => Some(O::PushConst(0.0)),
        (0xDA, true, 2) => Some(O::ComMem(M::I32, 0)),
        (0xDA, true, 3) => Some(O::ComMem(M::I32, 1)),
        (0xDA, false, 5) if rm == 1 => Some(O::ComSti(1, 2)),
        (0xDA, true, r) => binop(r).map(|op| O::BinMem(op, M::I32)),
        (0xDB, true, 0) => Some(O::PushMem(M::I32)),
        (0xDB, true, 3) => Some(O::Fistp32),
        (0xDB, true, 5)
            if crate::cpu::fpu::get_fpu_fld80_exact_fast() != 0
                && crate::cpu::fpu::get_fpu_fld80_relaxed() == 0 =>
        {
            Some(O::PushMem(M::M80))
        },
        (0xDC, true, 2) => Some(O::ComMem(M::M64, 0)),
        (0xDC, true, 3) => Some(O::ComMem(M::M64, 1)),
        (0xDC, false, 2) => Some(O::ComSti(rm, 0)),
        (0xDC, false, 3) => Some(O::ComSti(rm, 1)),
        (0xDC, true, r) => binop(r).map(|op| O::BinMem(op, M::M64)),
        (0xDC, false, r) => binop(r).map(|op| O::BinSti { op, sti: rm, target: rm, pop: false }),
        (0xDD, true, 0) => Some(O::PushMem(M::M64)),
        (0xDD, true, 2) => Some(O::StoreMem { m64: true, pop: false }),
        (0xDD, true, 3) => Some(O::StoreMem { m64: true, pop: true }),
        (0xDD, false, 2) => Some(O::StoreSti { i: rm, pop: false }),
        (0xDD, false, 3) => Some(O::StoreSti { i: rm, pop: true }),
        (0xDD, false, 5) => Some(O::ComSti(rm, 1)),
        (0xDE, false, 3) if rm == 1 => Some(O::ComSti(1, 2)),
        (0xDF, false, 4) if rm == 0 => Some(O::Fnstsw),
        (0xDE, false, r) => binop(r).map(|op| O::BinSti { op, sti: rm, target: rm, pop: true }),
        _ => None,
    }
}

fn x87_run_scan(start: u32, last_instruction_addr: u32, include_last: bool) -> Vec<codegen::X87RunInsn> {
    let mut run = Vec::new();
    let mut model = codegen::X87RunModel::new();
    let mut addr = start;
    let mut stored = false;
    let mut ops = 0;
    while run.len() < 16 {
        let is_last = addr == last_instruction_addr;
        if is_last && !include_last {
            break;
        }
        if read_jit_u8(addr) == 0x9B && fwait_inline_enabled() && !run.is_empty() {
            run.push(codegen::X87RunInsn { addr, op: codegen::X87RunOp::Wait });
            addr += 1;
            if is_last {
                break;
            }
            continue;
        }
        if !(0xD8..=0xDF).contains(&read_jit_u8(addr)) {
            break;
        }
        let op = match x87_run_decode(addr) {
            Some(op) => op,
            None => break,
        };
        let len = 1 + x87_run_modrm_length(addr + 1);
        if Page::page_of(addr) != Page::page_of(addr + len - 1)
            || !is_last && addr + len > last_instruction_addr
        {
            break;
        }
        if stored && matches!(op, codegen::X87RunOp::PushMem(codegen::X87RunMem::M80)) {
            break;
        }
        if !model.step(&op) {
            break;
        }
        stored |= matches!(op, codegen::X87RunOp::StoreMem { .. } | codegen::X87RunOp::Fistp32);
        ops += 1;
        run.push(codegen::X87RunInsn { addr, op });
        addr += len;
        if matches!(op, codegen::X87RunOp::Fnstsw) || is_last {
            break;
        }
    }
    if ops < 2 {
        run.clear();
    }
    run
}

// Scratch space for one host-supplied page hint. The host validates its byte hash
// in the same event-loop turn before asking the normal JIT to compile it.
const JIT_SEED_MAX_ENTRIES: usize = 64;
static mut JIT_SEED_ENTRIES: [u16; JIT_SEED_MAX_ENTRIES] = [0; JIT_SEED_MAX_ENTRIES];

#[no_mangle]
pub fn jit_seed_entries_ptr() -> u32 {
    std::ptr::addr_of_mut!(JIT_SEED_ENTRIES) as u32
}

#[no_mangle]
pub unsafe fn jit_seed_resolve(linear: u32) -> u32 {
    cpu::translate_address_no_fault(linear as i32, false).unwrap_or(u32::MAX)
}

#[no_mangle]
pub fn jit_seed_context() -> u32 {
    let flags = cpu::get_state_flags();
    if !flags.is_32() || !flags.ssize_32() || !flags.has_flat_segmentation() || cpu::get_seg_cs() != 0 {
        return 0;
    }
    if flags.cpl3() { 2 } else { 1 }
}

/// 1 when the guest already ran code on this physical page (interpreter hotness or compiled code).
#[no_mangle]
pub fn jit_seed_page_seen(physical: u32) -> u32 {
    let ctx = get_jit_state();
    let page = Page::page_of(physical);
    (ctx.entry_points.contains_key(&page) || ctx.pages.contains_key(&page)) as u32
}

/// 0: skip, 1: retry later, 2: submitted to the normal JIT, 3: already compiled.
#[no_mangle]
pub unsafe fn jit_seed_page(linear: u32, physical: u32, context: u32, count: u32) -> u32 {
    if JIT_DISABLED || count == 0 || count as usize > JIT_SEED_MAX_ENTRIES || (linear | physical) & 0xfff != 0
        || physical.checked_add(4096).map_or(true, |end| end > *global_pointers::memory_size)
        || !(1..=2).contains(&context)
    {
        return 0;
    }
    if cpu::page_contains_bp(linear) || jit_seed_context() != context || jit_seed_resolve(linear) != physical {
        return 1;
    }

    let mut ctx = get_jit_state();
    if ctx.compiling.is_some() || ctx.aot_staged.is_some() {
        return 1;
    }
    let page = Page::page_of(physical);
    let flags = cpu::get_state_flags();
    if ctx.pages.get(&page).is_some_and(|info| info.state_flags == flags) {
        return 3;
    }
    let offsets = std::slice::from_raw_parts(std::ptr::addr_of!(JIT_SEED_ENTRIES).cast::<u16>(), count as usize);
    // Leave page tails to the live JIT. The package only binds the bytes on this page.
    let mut entries = offsets.iter().copied().filter(|&offset| {
        offset < 4096 && !is_near_end_of_page(physical + u32::from(offset))
    });
    let Some(first) = entries.next() else { return 0 };
    let (_, tracked) = jit_page_hotness(&mut ctx, page);
    tracked.insert(first);
    tracked.extend(entries);

    jit_analyze_and_generate(
        &mut ctx,
        (linear + u32::from(first)) as i32,
        physical + u32::from(first),
        0,
        flags,
        true,
    );
    2
}

#[inline]
fn jit_page_hotness(ctx: &mut JitState, page: Page) -> &mut (u32, HashSet<u16>) {
    ctx.entry_points.entry(page).or_insert_with(|| {
        cpu::tlb_set_has_code(page, true);
        profiler::stat_increment(stat::RUN_INTERPRETED_NEW_PAGE);
        (0, HashSet::new())
    })
}

pub fn jit_increase_hotness_and_maybe_compile(
    virt_address: i32,
    phys_address: u32,
    cs_offset: u32,
    state_flags: CachedStateFlags,
    heat: u32,
) {
    if unsafe { JIT_DISABLED } {
        return;
    }

    let mut ctx = get_jit_state();
    let is_compiling = ctx.compiling.is_some();
    let page = Page::page_of(phys_address);
    let (hotness, entry_points) = jit_page_hotness(&mut ctx, page);

    if !is_near_end_of_page(phys_address)
        || page_tails_enabled() && tail_entry_compilable(phys_address, cs_offset, state_flags)
    {
        entry_points.insert(phys_address as u16 & 0xFFF);
    }

    *hotness += heat;
    if *hotness >= get_jit_threshold() {
        if is_compiling {
            return;
        }
        // only try generating if we're in the correct address space
        if cpu::translate_address_read_no_side_effects(virt_address) == Ok(phys_address) {
            *hotness = 0;
            jit_analyze_and_generate(&mut ctx, virt_address, phys_address, cs_offset, state_flags, false)
        }
        else {
            profiler::stat_increment(stat::COMPILE_WRONG_ADDRESS_SPACE);
        }
    }
}

fn free_wasm_table_index(ctx: &mut JitState, wasm_table_index: WasmTableIndex) {
    if CHECK_JIT_STATE_INVARIANTS {
        dbg_assert!(!ctx.wasm_table_index_free_list.contains(&wasm_table_index));

        match &ctx.compiling {
            Some((wasm_table_index_compiling, _)) => {
                dbg_assert!(
                    *wasm_table_index_compiling != wasm_table_index,
                    "Attempt to free wasm table index that is currently being compiled"
                );
            },
            _ => {},
        }

        dbg_assert!(
            ctx.aot_staged
                .as_ref()
                .map_or(true, |tx| tx.wasm_table_index != wasm_table_index),
            "Attempt to free wasm table index that is AOT-staged"
        );

        dbg_assert!(!ctx
            .pages
            .values()
            .any(|info| info.wasm_table_index == wasm_table_index));

        dbg_assert!(!ctx
            .pages
            .values()
            .any(|info| info.hidden_wasm_table_indices.contains(&wasm_table_index)));

        for i in 0..unsafe { cpu::valid_tlb_entries_count } {
            let page = unsafe { cpu::valid_tlb_entries[i as usize] };
            let meta = dispatch_meta_get(page as u32);
            dbg_assert!(
                meta == 0 || dispatch_meta_table_index(meta) != wasm_table_index.to_u16()
            );
        }
    }

    // Release-safe double-free guard (see
    // free_wasm_module_forest): a second push would hand the SAME table slot to
    // two future modules — silent cross-module dispatch corruption. The debug
    // assert above screams first; release skips loudly and keeps the state sane.
    if ctx.wasm_table_index_free_list.contains(&wasm_table_index) {
        unsafe { WASM_TABLE_INDEX_DOUBLE_FREE_SKIPPED += 1 };
        dbg_log!(
            "BUG: double-free of wasm table index {} skipped",
            wasm_table_index.to_u16()
        );
        return;
    }

    #[cfg(debug_assertions)]
    ctx.wasm_table_index_to_page.remove(&wasm_table_index);

    // Diagnostic audit (idx 24; OFF by default): any DISPATCH_META entry still naming
    // this slot right now is a stale dispatch source the TLB sweeps missed — the next
    // module recycling the slot inherits those virt pages' dispatches.
    if wrong_entry_verify_enabled()
    {
    unsafe {
        let idx = wasm_table_index.to_u16();
        for page in 0..(1usize << 20) {
            let meta = DISPATCH_META[page];
            if meta != 0 && dispatch_meta_table_index(meta) == idx {
                STALE_META_AT_FREE += 1;
                if cpu::tlb_data[page] != 0 {
                    STALE_META_TLB_LIVE += 1;
                }
                else {
                    STALE_META_TLB_DEAD += 1;
                }
                wrong_entry_ring_push([
                    (page as u32) << 12,
                    idx as u32,
                    cpu::tlb_data[page] as u32,
                    3, // tag: stale-meta-at-free record
                ]);
            }
        }
    }
    }

    ctx.wasm_table_index_free_list.push(wasm_table_index);

    // This is the ONLY place a table slot is nulled — invalidate the B1b ret-target
    // memo HERE, not in free_wasm_module: codegen_finalize_finished's module-overwrite
    // path frees replaced indices without going through free_wasm_module (that gap was
    // the null-function crash of the first landing — see the RET_CACHE comment). Also
    // reset the tier-2 execution counter for the recycled index (B3).
    ret_cache_invalidate_all();
    unsafe { MODULE_RETIRED_COUNTS[wasm_table_index.to_u16() as usize] = 0 };
    unsafe { MODULE_RETIRED_TOTALS[wasm_table_index.to_u16() as usize] = 0 };
    unsafe { MODULE_PROMOTION_CREDITS[wasm_table_index.to_u16() as usize] = 0 };
    unsafe { MODULE_ENTRY_TOTALS[wasm_table_index.to_u16() as usize] = 0 };
    // A queued promotion names a SLOT, and the slot is about to be recycled. Left in the
    // queue it would promote — and free — whichever freshly compiled module lands here next.
    tier2_pending_drop(wasm_table_index.to_u16());

    // It is not strictly necessary to clear the function, but it will fail more predictably if we
    // accidentally use the function and may garbage collect unused modules earlier
    jit_clear_func(wasm_table_index);
}

fn free_wasm_module(ctx: &mut JitState, wasm_table_index: WasmTableIndex) -> Vec<WasmTableIndex> {
    delphi_code_changed();
    // B1b memo invalidation lives in free_wasm_table_index (reached below), the one
    // true funnel — this function is NOT on every free path (module-overwrite frees
    // bypass it).
    for i in 0..unsafe { cpu::valid_tlb_entries_count } {
        let page = unsafe { cpu::valid_tlb_entries[i as usize] };
        let entry = unsafe { cpu::tlb_data[page as usize] };
        if 0 != entry {
            let tlb_physical_page = Page::of_u32(
                (entry as u32 >> 12 ^ page as u32) - (unsafe { memory::mem8 } as u32 >> 12),
            );
            let meta = dispatch_meta_get(page as u32);
            if meta != 0 && dispatch_meta_table_index(meta) == wasm_table_index.to_u16() {
                dispatch_meta_clear(page as u32);
                if !ctx.entry_points.contains_key(&tlb_physical_page) {
                    // Through the single writer: the permission bitmap mirrors tlb_data, so a
                    // direct clear here drifts its PERM_HAS_CODE bit on every module free.
                    unsafe {
                        cpu::set_tlb_entry(page, cpu::tlb_data[page as usize] & !cpu::TLB_HAS_CODE)
                    };
                }
            }
        }
    }

    let mut hidden_to_free = Vec::new();
    ctx.pages.retain(
        |_,
         PageInfo {
             wasm_table_index: w,
             hidden_wasm_table_indices,
             ..
         }| {
            if *w == wasm_table_index {
                hidden_to_free.extend(hidden_wasm_table_indices.iter().copied());
                false
            }
            else {
                true
            }
        },
    );

    for info in ctx.pages.values_mut() {
        info.hidden_wasm_table_indices
            .retain(|&w| w != wasm_table_index)
    }

    free_wasm_table_index(ctx, wasm_table_index);
    hidden_to_free
}

fn free_wasm_module_tree(ctx: &mut JitState, root: WasmTableIndex) {
    free_wasm_module_forest(ctx, vec![root]);
}

/// Free a SET of module roots under ONE `seen` guard. The roots of a dirtied
/// page (primary + its captured hidden list) can reach each other: a sibling
/// page sharing the primary carries the same hidden index in its own list, so
/// the primary's tree walk already frees it. Walking each root with a fresh
/// `seen` set would double-free such shared indices —
/// the free list would then hold the index TWICE, two later modules would be handed the
/// SAME wasm table slot, and dispatch_meta of the first would point into the
/// second: cross-module dispatch corruption = the silent-ExitProcess class
/// (garbage-register #PF / wild EIP into data / stale brtable traps).
fn free_wasm_module_forest(ctx: &mut JitState, roots: Vec<WasmTableIndex>) {
    // Hidden entries cannot be promoted; free them with the removed primary.
    let mut seen = HashSet::new();
    let mut stack = roots;
    while let Some(index) = stack.pop() {
        if !seen.insert(index) {
            continue;
        }
        stack.extend(free_wasm_module(ctx, index));
    }
}

/// Register a write in this page: Delete all present code
fn jit_dirty_page_ctx(ctx: &mut JitState, page: Page) {
    if crate::fn_census::enabled() {
        crate::fn_census::note_page_dirty(&mut ctx.fn_census, page);
    }
    jit_dirty_page_instrumentation_ctx(ctx, page)
}

pub fn jit_dirty_page_instrumentation(page: Page) { jit_dirty_page_instrumentation_ctx(&mut get_jit_state(), page) }

fn jit_dirty_page_instrumentation_ctx(ctx: &mut JitState, page: Page) {
    delphi_code_changed();
    let mut did_have_code = false;
    fn_unit_dirty_page(ctx, page);

    if let Some(PageInfo {
        wasm_table_index,
        hidden_wasm_table_indices,
        state_flags: _,
        entry_points: _,
    }) = ctx.pages.remove(&page)
    {
        profiler::stat_increment(stat::INVALIDATE_PAGE_HAD_CODE);
        did_have_code = true;
        unsafe {
            SMC_EXIT_PENDING = 1;
            SMC_PENDING_SET = SMC_PENDING_SET.wrapping_add(1);
        }

        // ONE forest walk for primary + hidden: the captured hidden list and the
        // primary's tree overlap (see free_wasm_module_forest) — separate walks
        // double-free the shared indices.
        let mut roots = hidden_wasm_table_indices;
        roots.push(wasm_table_index);
        free_wasm_module_forest(ctx, roots);
    }

    match ctx.entry_points.remove(&page) {
        None => {},
        Some(_) => {
            profiler::stat_increment(stat::INVALIDATE_PAGE_HAD_ENTRY_POINTS);
            did_have_code = true;

            match &ctx.compiling {
                Some((index, CompilingPageState::Compiling { pages })) => {
                    if pages.contains_key(&page) {
                        ctx.compiling = Some((*index, CompilingPageState::CompilingWritten));
                    }
                },
                _ => {},
            }
        },
    }

    match &ctx.compiling {
        Some((_, CompilingPageState::Compiling { pages })) => {
            dbg_assert!(!pages.contains_key(&page));
        },
        _ => {},
    }

    check_jit_state_invariants(ctx);

    dbg_assert!(!jit_page_has_code_ctx(ctx, page));

    if did_have_code {
        cpu::tlb_set_has_code(page, false);
    }

    if !did_have_code {
        profiler::stat_increment(stat::DIRTY_PAGE_DID_NOT_HAVE_CODE);
    }
}

#[no_mangle]
pub fn jit_dirty_cache(start_addr: u32, end_addr: u32) {
    dbg_assert!(start_addr < end_addr);

    let start_page = Page::page_of(start_addr);
    let end_page = Page::page_of(end_addr - 1);

    for page in start_page.to_u32()..end_page.to_u32() + 1 {
        jit_dirty_page_ctx(&mut get_jit_state(), Page::page_of(page << 12));
    }
}

#[no_mangle]
pub fn jit_dirty_page(page: Page) { jit_dirty_page_ctx(&mut get_jit_state(), page) }

/// dirty pages in the range of start_addr and end_addr, which must span at most two pages
pub fn jit_dirty_cache_small(start_addr: u32, end_addr: u32) {
    dbg_assert!(start_addr < end_addr);

    let start_page = Page::page_of(start_addr);
    let end_page = Page::page_of(end_addr - 1);

    let mut ctx = get_jit_state();
    jit_dirty_page_ctx(&mut ctx, start_page);

    // Note: This can't happen when paging is enabled, as writes across
    //       boundaries are split up on two pages
    if start_page != end_page {
        dbg_assert!(start_page.to_u32() + 1 == end_page.to_u32());
        jit_dirty_page_ctx(&mut ctx, end_page);
    }
}

#[no_mangle]
pub fn jit_clear_cache_js() { jit_clear_cache(&mut get_jit_state()) }

fn jit_clear_cache(ctx: &mut JitState) {
    let mut pages_with_code = HashSet::new();

    for &p in ctx.entry_points.keys() {
        pages_with_code.insert(p);
    }
    for &p in ctx.pages.keys() {
        pages_with_code.insert(p);
    }

    for page in pages_with_code {
        jit_dirty_page_instrumentation_ctx(ctx, page);
    }
}

pub fn jit_page_has_code(page: Page) -> bool { jit_page_has_code_ctx(&mut get_jit_state(), page) }

/// Does `page` hold code of the module in table slot `wasm_table_index` (as its primary module
/// or as a hidden, superseded one that may still be running)? Upstream 2b49f4b7.
pub fn jit_page_has_wasm_table_index(page: Page, wasm_table_index: u16) -> bool {
    let ctx = get_jit_state();
    let in_page = match ctx.pages.get(&page) {
        Some(info) => {
            info.wasm_table_index.to_u16() == wasm_table_index
                || info
                    .hidden_wasm_table_indices
                    .iter()
                    .any(|w| w.to_u16() == wasm_table_index)
        },
        None => false,
    };
    in_page || ctx.fn_unit.slot_has_page(wasm_table_index, page)
}

fn jit_page_has_code_ctx(ctx: &mut JitState, page: Page) -> bool {
    ctx.pages.contains_key(&page) || ctx.entry_points.contains_key(&page)
}

#[no_mangle]
pub fn jit_get_wasm_table_index_free_list_count() -> u32 {
    if cfg!(feature = "profiler") {
        get_jit_state().wasm_table_index_free_list.len() as u32
    }
    else {
        0
    }
}
#[no_mangle]
pub fn jit_get_cache_size() -> u32 {
    if cfg!(feature = "profiler") {
        get_jit_state()
            .pages
            .values()
            .map(|p| p.entry_points.len() as u32)
            .sum()
    }
    else {
        0
    }
}

// Ungated JIT-table diagnostics for slot pressure / hidden-index pile-up.
#[no_mangle]
pub fn jit_debug_free_slots() -> u32 {
    get_jit_state().wasm_table_index_free_list.len() as u32
}
#[no_mangle]
pub fn jit_debug_module_count() -> u32 {
    let ctx = get_jit_state();
    let mut set = HashSet::new();
    for info in ctx.pages.values() {
        set.insert(info.wasm_table_index);
    }
    set.len() as u32
}
#[no_mangle]
pub fn jit_debug_page_count() -> u32 {
    get_jit_state().pages.len() as u32
}
#[no_mangle]
pub fn jit_debug_hidden_count() -> u32 {
    get_jit_state()
        .pages
        .values()
        .map(|p| p.hidden_wasm_table_indices.len() as u32)
        .sum()
}
#[no_mangle]
pub fn jit_debug_max_region_pages() -> u32 {
    let ctx = get_jit_state();
    let mut per_index: HashMap<WasmTableIndex, u32> = HashMap::new();
    for info in ctx.pages.values() {
        *per_index.entry(info.wasm_table_index).or_insert(0) += 1;
    }
    per_index.values().copied().max().unwrap_or(0)
}

#[cfg(feature = "profiler")]
pub fn check_missed_entry_points(phys_address: u32, state_flags: CachedStateFlags) {
    let ctx = get_jit_state();

    if let Some(infos) = ctx.pages.get(&Page::page_of(phys_address)) {
        if infos.state_flags != state_flags {
            return;
        }

        #[allow(static_mut_refs)]
        let last_jump_type = unsafe { cpu::debug_last_jump.name() };
        #[allow(static_mut_refs)]
        let last_jump_addr = unsafe { cpu::debug_last_jump.phys_address() }.unwrap_or(0);
        let last_jump_opcode =
            if last_jump_addr != 0 { memory::read32s(last_jump_addr) } else { 0 };

        let opcode = memory::read32s(phys_address);
        dbg_log!(
            "Compiled exists, but no entry point, \
                 phys_addr={:x} opcode={:02x} {:02x} {:02x} {:02x}. \
                 Last jump at {:x} ({}) opcode={:02x} {:02x} {:02x} {:02x}",
            phys_address,
            opcode & 0xFF,
            opcode >> 8 & 0xFF,
            opcode >> 16 & 0xFF,
            opcode >> 16 & 0xFF,
            last_jump_addr,
            last_jump_type,
            last_jump_opcode & 0xFF,
            last_jump_opcode >> 8 & 0xFF,
            last_jump_opcode >> 16 & 0xFF,
            last_jump_opcode >> 16 & 0xFF,
        );
    }
}

#[no_mangle]
#[cfg(feature = "profiler")]
pub fn debug_set_dispatcher_target(_target_index: i32) {
    //dbg_log!("About to call dispatcher target_index={}", target_index);
}

#[no_mangle]
#[cfg(feature = "profiler")]
pub fn check_dispatcher_target(target_index: i32, max: i32) {
    //dbg_log!("Dispatcher called target={}", target_index);
    dbg_assert!(target_index >= 0);
    dbg_assert!(target_index < max);
}

#[no_mangle]
#[cfg(feature = "profiler")]
pub fn enter_basic_block(phys_eip: u32) {
    let eip =
        unsafe { cpu::translate_address_read(*global_pointers::instruction_pointer).unwrap() };
    if Page::page_of(eip) != Page::page_of(phys_eip) {
        dbg_log!(
            "enter basic block failed block=0x{:x} actual eip=0x{:x}",
            phys_eip,
            eip
        );
        panic!();
    }
}

// Version 4 covers the complete 0..31 configuration envelope, including the read-TLB
// experiments and x87 precision-control local. Older bytecode must not be replayed when
// either the supported mask or a code-shaping value differs.
pub const JIT_CONFIG_ABI_VERSION: u32 = 4;
const JIT_CONFIG_SUPPORTED_MASK: u32 = 0xFFFB_FDFF;
const JIT_CONFIG_UNSUPPORTED: u32 = u32::MAX;

#[inline]
fn jit_config_is_supported(index: u32) -> bool {
    index < u32::BITS && JIT_CONFIG_SUPPORTED_MASK & (1 << index) != 0
}

#[no_mangle]
pub fn jit_config_abi_version() -> u32 { JIT_CONFIG_ABI_VERSION }

#[no_mangle]
pub fn jit_config_supported_mask() -> u32 { JIT_CONFIG_SUPPORTED_MASK }

// FNV-1a over the exact inputs that affect emitted JIT wasm. Field order is ABI-stable:
// configuration indices 1-8, 10-14, 16-17, 19, 21-23, and 28-31; relaxed-FPU mode and its
// hit/fallback counters; DISPATCH_STATS; and the fixed fastmem layout constants.
// Policy/accounting/diagnostic indices 0, 15, 20, and 24 deliberately do not participate.
// Index 28 (function names) emits no code, but it DOES change module bytes, and the AOT
// cache replays stored bytes: without it here, a cache captured names-off would silently
// serve unnamed modules to a profiling run that asked for names.
fn jit_codegen_fingerprint() -> u64 {
    let mut hash = 0xCBF2_9CE4_8422_2325u64;
    let mut add = |value: u32| {
        hash ^= value as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
    };
    // Generated-code ABI revision. Bump whenever an always-on emitter changes so an AOT
    // module produced by an older runtime cannot silently bypass the new code shape.
    // 13: write slow paths carry the packed SMC word (table index + remaining count).
    add(13);
    unsafe {
        add(MAX_PAGES);
        add(JIT_USE_LOOP_SAFETY as u32);
        add(MAX_EXTRA_BASIC_BLOCKS);
        add(JIT_BLOCK_CHAINING as u32);
        add(JIT_DEAD_FLAG_ELISION as u32);
        add(JIT_INDIRECT_REGIONS as u32);
        add(JIT_INDIRECT_REGION_MIN_SHARE);
        add(JIT_INDIRECT_REGION_MAX_PAGES);
        add(JIT_X87_LOCALS as u32);
        add(JIT_PUSH_RUN_COALESCING as u32);
        add(JIT_RET_CHAINING as u32);
        add(JIT_RET_SPECULATION as u32);
        add(JIT_RET_SPEC_MAX_INSTR);
        add(JIT_TIER2_RET_SPEC_MAX_INSTR);
        add(TIER2_MAX_PAGES);
        // OFF modules omit retired-accounting calls; ON modules contain them. The
        // absolute threshold remains policy-only, but zero/nonzero changes code shape.
        add((JIT_TIER2_THRESHOLD != 0) as u32);
        add(JIT_FASTMEM_WRITES as u32);
        add(JIT_FLAG_LOCALS as u32);
        add(JIT_BRANCH_HINTS);
        add(JIT_BRANCH_HINT_OFFSET_FUZZ);
        add(JIT_FUNCTION_NAMES as u32);
        add(JIT_READ_TLB_CACHE_MODE);
        add(JIT_READ_TLB_CACHE_PAGE);
        add(JIT_X87_PC_LOCAL as u32);
        add(DISPATCH_STATS as u32);
    }
    add(crate::softfloat::get_relaxed_fpu());
    add(crate::softfloat::get_fpu_relaxed_stats());
    // Diagnostic switches that CHANGE THE EMITTED CODE, so a unit compiled under one and
    // replayed under another is not the code the caller thinks it is: both perm-map modes
    // take reads off the inline TLB chain, stack-raw drops the access check outright, and the
    // opcode census inserts counter increments. All three ship off; the AOT cache keys
    // persisted units on this hash, and a checkless unit must not be replayable in a normal
    // session merely because the flag it was recorded under is invisible here.
    add(crate::cpu::perm_map::get_perm_map_reads());
    add(crate::codegen::get_stack_raw_unsafe());
    add(crate::opstats::opstats_enabled() as u32);
    // Flag-helper contracts narrow the flag sync around helper calls; sync counting inserts
    // increments; a mutated contract table is a deliberately wrong build.
    add(crate::wasmgen::wasm_builder::get_flag_helper_contract());
    add(crate::wasmgen::wasm_builder::get_flag_sync_counting());
    add(crate::wasmgen::wasm_builder::get_flag_helper_contract_mutated());
    add(FASTMEM_LOW_MEM_END);
    add(FASTMEM_GUARD_BASE);
    add(FASTMEM_GUARD_SIZE);
    // Page tails and hot-edge regions change what a module contains. Folded in only when on,
    // so the hash of an engine with both off is the hash it had before they existed.
    unsafe {
        if JIT_PAGE_TAILS {
            add(0x7A11_0001);
        }
        if JIT_EXIT_SITE_SAMPLING {
            add(0x7A11_0004);
        }
        if JIT_X87_M80_INLINE != 0 {
            add(0x7A11_0005);
            add(JIT_X87_M80_INLINE);
        }
        if JIT_HOT_EDGE_REGIONS {
            add(0x7A11_0002);
            add(HOT_EDGE_EXTRA_PAGES);
        }
        if hot_call_regions_enabled() {
            add(0x7A11_0037);
        }
        if WBUF_CALL_SITES != 0 {
            add(0x7A11_0004);
        }
        if JIT_RET_MEMO_INLINE {
            add(0x7A11_0005);
        }
        if JIT_FWAIT_INLINE {
            add(0x7A11_0006);
        }
        if JIT_MULTI_ENTRY_LOOP_SAFETY {
            add(0x7A11_0007);
        }
        if JIT_SSE_SCALAR_INLINE {
            add(0x7A11_0008);
        }
        if JIT_X87_LEAN {
            add(0x7A11_0009);
        }
        if JIT_X87_TOP_LOCAL {
            add(0x7A11_000A);
        }
        if JIT_X87_RUNS {
            add(0x7A11_000B);
        }
        if JIT_CARRY8_INLINE {
            add(0x7A11_000C);
        }
        if JIT_SSE_CONVERT_INLINE {
            add(0x7A11_000D);
        }
        if JIT_PAGE_FALLTHROUGH {
            add(0x7A11_000E);
        }
        if JIT_FIST64_INLINE {
            add(0x7A11_000F);
        }
        if JIT_FLAG_LOCALS_AUTO {
            add(0x7A11_0010);
        }
        if FTOL_CALL_FUSION {
            add(0x7A11_0011);
        }
        if DELPHI_CALL_FUSION {
            add(0x7A11_0042);
        }
        if GM8_COLLISION_HLE {
            add(0x7A11_0043);
        }
        if DELPHI_RTL_FUSION {
            add(0x7A11_0044);
        }
        if GM8_VERTEX_HLE {
            add(0x7A11_0045);
        }
        if GM8_MODEL_RUN {
            add(0x7A11_0046);
        }
        if GM8_NAME_LOOKUP {
            add(0x7A11_0047);
        }
        if DELPHI_MOVE_FUSION {
            add(0x7A11_0048);
        }
        if GM8_LOOKUP_LOOPS {
            add(0x7A11_0049);
        }
        if JIT_SMC_EXIT {
            add(0x7A11_0012);
        }
        if JIT_FLAG_CARRY_NEUTRAL {
            add(0x7A11_0013);
        }
        if JIT_COND_SKIP {
            add(0x7A11_0014);
        }
        if JIT_X87_ENTRY_STATE {
            add(0x7A11_0015);
        }
        if JIT_PAGE_STRADDLE {
            add(0x7A11_0016);
        }
        if JIT_X87_RUN_TAIL {
            add(0x7A11_0040);
        }
        if JIT_X87_RUN_GUARD_SHARE {
            add(0x7A11_0041);
        }
        if JIT_X87_CMP_LEAN {
            add(0x7A11_0017);
        }
        if JIT_GG_THROUGH_RUNS {
            add(0x7A11_0018);
        }
        if JIT_ADC_CF_ONLY {
            add(0x7A11_0019);
        }
        if JIT_INCDEC_CF_KEEP {
            add(0x7A11_001B);
        }
        if JIT_LOOP_EIP_LAZY {
            add(0x7A11_0021);
        }
        if JIT_FLAGS_FAULT_MAT {
            add(0x7A11_0022);
        }
        if JIT_REG8_LEAN {
            add(0x7A11_0023);
        }
        if JIT_SMC_EXIT_LOCAL && JIT_SMC_EXIT {
            add(0x7A11_0024);
        }
        if JIT_ADC8_CF_DIRECT {
            add(0x7A11_0025);
        }
        if JIT_PF_INLINE {
            add(0x7A11_0026);
        }
        if JIT_SSE_PACKED_INLINE {
            add(0x7A11_0027);
        }
        if JIT_ALU16_INLINE {
            add(0x7A11_0028);
        }
        if JIT_FLDCW_INLINE {
            add(0x7A11_0029);
        }
        if JIT_MMX_INLINE {
            add(0x7A11_002A);
        }
        if JIT_GG_MEMBER_INLINE_FALLBACK {
            add(0x7A11_002B);
        }
        if JIT_CVTTPS2PI_INLINE {
            add(0x7A11_002C);
        }
        if JIT_FRNDINT_INLINE {
            add(0x7A11_002D);
        }
        if JIT_IDIV_INLINE {
            add(0x7A11_002E);
        }
        if JIT_FLD80_INLINE {
            add(0x7A11_002F);
        }
        if JIT_WBUF_BITMAP {
            add(0x7A11_0031);
        }
        if JIT_MMX_LOGIC_INLINE {
            add(0x7A11_0032);
        }
        if JIT_RMW_MISC_INLINE {
            add(0x7A11_0033);
        }
        if JIT_OUT_DIRECT {
            add(0x7A11_0035);
        }
        if JIT_INDIRECT_SITE_CACHE {
            add(0x7A11_0036);
        }
        if JIT_THRESHOLD != JIT_THRESHOLD_DEFAULT {
            add(0x7A11_0034);
            add(JIT_THRESHOLD);
        }
        if crate::cpu::fpu::get_fpu_fld80_relaxed() != 0 {
            add(0x7A11_0030);
        }
        if JIT_WBUF_TAIL_JMP {
            add(0x7A11_0006);
        }
        if JIT_WBUF_FULL_RANGE {
            add(0x7A11_0007);
        }
        if crate::fn_census::enabled() {
            add(0x7A11_0008);
            add(crate::fn_census::SCHEMA_VERSION);
        }
        if JIT_GUARD_GROUPS || GG_DEBUG != 0 {
            add(0x7A11_0003);
            add(JIT_GUARD_GROUPS as u32);
            add(GG_DEBUG);
            add(GG_MAX_EXTENT);
            add(GG_MAX_SLOTS);
        }
    }
    hash
}

#[no_mangle]
pub fn jit_codegen_fingerprint_lo() -> u32 { jit_codegen_fingerprint() as u32 }

#[no_mangle]
pub fn jit_codegen_fingerprint_hi() -> u32 { (jit_codegen_fingerprint() >> 32) as u32 }

#[no_mangle]
pub unsafe fn set_jit_config(index: u32, value: u32) -> u32 {
    if !jit_config_is_supported(index) {
        return JIT_CONFIG_UNSUPPORTED;
    }
    match index {
        0 => JIT_DISABLED = value != 0,
        1 => MAX_PAGES = value,
        2 => JIT_USE_LOOP_SAFETY = value != 0,
        3 => MAX_EXTRA_BASIC_BLOCKS = value,
        4 => JIT_BLOCK_CHAINING = value != 0,
        5 => JIT_DEAD_FLAG_ELISION = value != 0,
        6 => JIT_INDIRECT_REGIONS = value != 0,
        7 => JIT_INDIRECT_REGION_MIN_SHARE = value,
        8 => JIT_INDIRECT_REGION_MAX_PAGES = value,
        10 => JIT_X87_LOCALS = value != 0,
        11 => JIT_PUSH_RUN_COALESCING = value != 0,
        12 => JIT_RET_CHAINING = value != 0,
        13 => JIT_RET_SPECULATION = value != 0,
        14 => JIT_RET_SPEC_MAX_INSTR = value,
        15 => {
            let was_enabled = JIT_TIER2_THRESHOLD != 0;
            JIT_TIER2_THRESHOLD = value;
            if value == 0 { tier2_disable_and_clear(); }
            else if !was_enabled {
                // OFF-compiled modules contain no retired-accounting calls.
                jit_clear_cache(&mut get_jit_state());
            }
        },
        16 => JIT_TIER2_RET_SPEC_MAX_INSTR = value,
        17 => TIER2_MAX_PAGES = value,
        19 => JIT_FASTMEM_WRITES = value != 0,
        20 => JIT_CHAIN_TIER2_ACCOUNTING = value != 0,
        21 => JIT_FLAG_LOCALS = value != 0,
        22 => JIT_BRANCH_HINTS = value,
        23 => JIT_BRANCH_HINT_OFFSET_FUZZ = value,
        24 => WRONG_ENTRY_REFUSE = value,
        25 => {
            // log2 of the live memo size, clamped to the allocated ceiling. Every entry's
            // index changes, so the old ones must not be probed again.
            let log = value.clamp(4, RET_CACHE_CAPACITY.trailing_zeros());
            RET_CACHE_MASK = (1usize << log) - 1;
            ret_cache_invalidate_all();
        },
        26 => {
            RET_CACHE_HASH_MIX = value != 0;
            ret_cache_invalidate_all();
        },
        27 => {
            // Chain-accounting sample stride, rounded DOWN to a power of two (the mask is
            // the whole point) and clamped so a typo cannot silently stop promotion.
            let stride = value.clamp(1, 1024);
            CHAIN_NOTE_MASK = (1u32 << (31 - stride.leading_zeros())) - 1;
        },
        28 => JIT_FUNCTION_NAMES = value != 0,
        29 => JIT_READ_TLB_CACHE_MODE = value.min(2),
        30 => JIT_READ_TLB_CACHE_PAGE = value & 0xFFFFF,
        31 => JIT_X87_PC_LOCAL = value != 0,
        _ => unreachable!(),
    }
    0
}

#[no_mangle]
pub unsafe fn get_jit_config(index: u32) -> u32 {
    if !jit_config_is_supported(index) {
        return JIT_CONFIG_UNSUPPORTED;
    }
    match index {
        0 => JIT_DISABLED as u32,
        1 => MAX_PAGES as u32,
        2 => JIT_USE_LOOP_SAFETY as u32,
        3 => MAX_EXTRA_BASIC_BLOCKS as u32,
        4 => JIT_BLOCK_CHAINING as u32,
        5 => JIT_DEAD_FLAG_ELISION as u32,
        6 => JIT_INDIRECT_REGIONS as u32,
        7 => JIT_INDIRECT_REGION_MIN_SHARE,
        8 => JIT_INDIRECT_REGION_MAX_PAGES,
        10 => JIT_X87_LOCALS as u32,
        11 => JIT_PUSH_RUN_COALESCING as u32,
        12 => JIT_RET_CHAINING as u32,
        13 => JIT_RET_SPECULATION as u32,
        14 => JIT_RET_SPEC_MAX_INSTR,
        15 => JIT_TIER2_THRESHOLD,
        16 => JIT_TIER2_RET_SPEC_MAX_INSTR,
        17 => TIER2_MAX_PAGES,
        19 => JIT_FASTMEM_WRITES as u32,
        20 => JIT_CHAIN_TIER2_ACCOUNTING as u32,
        21 => JIT_FLAG_LOCALS as u32,
        22 => JIT_BRANCH_HINTS,
        23 => JIT_BRANCH_HINT_OFFSET_FUZZ,
        24 => WRONG_ENTRY_REFUSE,
        25 => (RET_CACHE_MASK + 1).trailing_zeros(),
        26 => RET_CACHE_HASH_MIX as u32,
        27 => CHAIN_NOTE_MASK + 1,
        28 => JIT_FUNCTION_NAMES as u32,
        29 => JIT_READ_TLB_CACHE_MODE,
        30 => JIT_READ_TLB_CACHE_PAGE,
        31 => JIT_X87_PC_LOCAL as u32,
        _ => unreachable!(),
    }
}

// ──────────────────────────────────────────────────────────────────────────
// JIT cache snapshot for diagnostics (BottleShip dumpHotJitBlocks).
//
// Pattern: JS calls `jit_snapshot_cache()` to take a point-in-time snapshot
// of the current JitState.pages map, sorted by physical page address for
// stable output. Entry fields are then read one at a time via the three
// accessor functions. Kept in a mutable static mirroring the existing
// JIT_DISABLED / MAX_PAGES pattern.
// ──────────────────────────────────────────────────────────────────────────

// (wasm_table_index, phys_page_addr, entry_points_count)
static mut JIT_CACHE_SNAPSHOT: Option<Vec<(u16, u32, u16)>> = None;

#[no_mangle]
pub unsafe fn jit_snapshot_cache() -> u32 {
    let ctx = get_jit_state();
    let mut snapshot: Vec<(u16, u32, u16)> = ctx
        .pages
        .iter()
        .map(|(page, info)| {
            (
                info.wasm_table_index.to_u16(),
                page.to_address(),
                info.entry_points.len() as u16,
            )
        })
        .collect();
    // Sort by physical page address so repeated snapshots give stable indexing.
    snapshot.sort_by_key(|&(_, addr, _)| addr);
    let len = snapshot.len() as u32;
    JIT_CACHE_SNAPSHOT = Some(snapshot);
    len
}

#[no_mangle]
pub unsafe fn jit_snapshot_get_wasm_idx(i: u32) -> u32 {
    if let Some(ref snap) = JIT_CACHE_SNAPSHOT {
        if let Some(&(idx, _, _)) = snap.get(i as usize) {
            return idx as u32;
        }
    }
    0
}

#[no_mangle]
pub unsafe fn jit_snapshot_get_phys_addr(i: u32) -> u32 {
    if let Some(ref snap) = JIT_CACHE_SNAPSHOT {
        if let Some(&(_, addr, _)) = snap.get(i as usize) {
            return addr;
        }
    }
    0
}

#[no_mangle]
pub unsafe fn jit_snapshot_get_entry_count(i: u32) -> u32 {
    if let Some(ref snap) = JIT_CACHE_SNAPSHOT {
        if let Some(&(_, _, count)) = snap.get(i as usize) {
            return count as u32;
        }
    }
    0
}

// AOT offline driver (spike): feature-gated, absent from the shipped engine.
#[cfg(feature = "aot-driver")]
mod aot_driver;

// ─── Function units (baseline oracle, fn_unit.rs) ────────────────────────────

pub struct FnUnitEntry {
    pub index: u16,
    pub state: u16,
    pub ret_addr: u32,
    pub esp: u32,
    pub ret_imm: u32,
}

fn fn_unit_free(ctx: &mut JitState, indices: Vec<WasmTableIndex>) {
    for index in indices {
        free_wasm_table_index(ctx, index);
    }
}

fn fn_unit_clear(ctx: &mut JitState) {
    let freed = ctx.fn_unit.take_all();
    fn_unit_free(ctx, freed);
}

#[no_mangle]
pub fn fn_unit_set_enabled(on: u32) {
    crate::fn_unit::set_enabled(on != 0);
    if on == 0 {
        fn_unit_clear(&mut get_jit_state());
    }
}

#[no_mangle]
pub fn fn_unit_enabled() -> u32 { crate::fn_unit::enabled() as u32 }

#[no_mangle]
pub fn fn_unit_reset() {
    fn_unit_clear(&mut get_jit_state());
    crate::fn_unit::reset_stats();
}

#[no_mangle]
pub fn fn_unit_count() -> u32 { get_jit_state().fn_unit.units.len() as u32 }

#[no_mangle]
pub fn fn_unit_slot(virt: u32) -> u32 {
    get_jit_state().fn_unit.units.get(&virt).map_or(u32::MAX, |u| u.index.to_u16() as u32)
}

#[no_mangle]
pub fn fn_unit_generation(virt: u32) -> u32 { get_jit_state().fn_unit.generation(virt) }

#[no_mangle]
pub fn fn_unit_pending() -> u32 { get_jit_state().fn_unit.pending.as_ref().map_or(0, |p| p.virt) }

fn fn_unit_dirty_page(ctx: &mut JitState, page: Page) {
    if ctx.fn_unit.page_entries.is_empty() {
        return;
    }
    let freed = ctx.fn_unit.note_page_dirty(page);
    fn_unit_free(ctx, freed);
}

/// Walks and emits the unit for an admitted census row. Err carries the refusal statistic.
fn fn_unit_compile(
    ctx: &mut JitState,
    virt: u32,
    cand: &crate::fn_census::UnitCandidate,
    state_flags: CachedStateFlags,
) -> Result<(), usize> {
    use crate::fn_unit::*;
    let allowed: HashSet<Page, FixedHasher> = cand.pages.iter().copied().collect();
    let cpu = CpuContext { eip: 0, prefixes: 0, cs_offset: cpu::get_seg_cs() as u32, state_flags };

    unsafe { UNIT_WALK_PAGES = Some(allowed) };
    let mut entry = HashSet::new();
    entry.insert(virt as i32);
    let blocks = jit_find_basic_blocks(ctx, entry, cpu.clone(), false);

    let by_addr: HashMap<u32, usize> = blocks.iter().enumerate().map(|(i, b)| (b.addr, i)).collect();
    let mut keep = vec![false; blocks.len()];
    let mut stack = match by_addr.get(&cand.phys) {
        Some(&i) => vec![i],
        None => {
            unsafe { UNIT_WALK_PAGES = None };
            return Err(S_REFUSE_SHAPE);
        },
    };
    while let Some(i) = stack.pop() {
        if keep[i] {
            continue;
        }
        keep[i] = true;
        let mut push = |a: Option<u32>| {
            if let Some(i) = a.and_then(|a| by_addr.get(&a)) {
                stack.push(*i);
            }
        };
        match &blocks[i].ty {
            BasicBlockType::Normal { next_block_addr, .. } => push(*next_block_addr),
            BasicBlockType::ConditionalJump { next_block_addr, next_block_branch_taken_addr, .. } => {
                push(*next_block_addr);
                push(*next_block_branch_taken_addr);
            },
            BasicBlockType::Exit | BasicBlockType::AbsoluteEip => {},
        }
    }
    let mut kept: Vec<BasicBlock> = blocks.into_iter().zip(keep).filter(|(_, k)| *k).map(|(b, _)| b).collect();
    let inside = |b: &BasicBlock| cand.runs.iter().any(|&(s, e)| s <= b.addr && b.end_addr <= e);
    if !kept.iter().all(|b| inside(b) && b.indirect_local_dispatch.is_empty() && b.ret_speculation.is_empty()) {
        unsafe { UNIT_WALK_PAGES = None };
        return Err(S_REFUSE_SHAPE);
    }
    let known: HashSet<u32> = kept.iter().map(|b| b.addr).collect();
    let mut pages = HashSet::new();
    for b in kept.iter_mut() {
        b.is_entry_block = b.addr == cand.phys;
        pages.insert(Page::page_of(b.addr));
        match &mut b.ty {
            BasicBlockType::Normal { next_block_addr, .. } => {
                if next_block_addr.map_or(false, |a| !known.contains(&a)) {
                    *next_block_addr = None;
                }
            },
            BasicBlockType::ConditionalJump { next_block_addr, next_block_branch_taken_addr, .. } => {
                if next_block_addr.map_or(false, |a| !known.contains(&a)) {
                    *next_block_addr = None;
                }
                if next_block_branch_taken_addr.map_or(false, |a| !known.contains(&a)) {
                    *next_block_branch_taken_addr = None;
                }
            },
            BasicBlockType::Exit | BasicBlockType::AbsoluteEip => {},
        }
    }

    if ctx.wasm_table_index_free_list.is_empty() {
        unsafe { UNIT_WALK_PAGES = None };
        return Err(S_DEFERRED_BUSY);
    }

    let graph = control_flow::make_graph(&kept);
    let mut structure = control_flow::loopify(&graph);
    control_flow::blockify(&mut structure, &graph);

    let wasm_table_index = ctx.wasm_table_index_free_list.pop().expect("unit table index");
    let by_addr: HashMap<u32, BasicBlock> = kept.into_iter().map(|b| (b.addr, b)).collect();
    let entries = jit_generate_module(
        structure,
        &by_addr,
        cpu,
        &mut ctx.wasm_builder,
        wasm_table_index,
        state_flags,
        codegen::GgMode::Off,
        None,
    )
    .0;
    unsafe { UNIT_WALK_PAGES = None };

    let state = match entries.iter().find(|&&(a, _)| a == cand.phys) {
        Some(&(_, s)) => s,
        None => {
            free_wasm_table_index(ctx, wasm_table_index);
            return Err(S_REFUSE_SHAPE);
        },
    };

    let page_list: Vec<Page> = pages.iter().copied().collect();
    for &p in &page_list {
        ctx.entry_points.entry(p).or_insert_with(|| (0, HashSet::new()));
    }
    cpu::tlb_set_has_code_multiple(&pages, true);
    ctx.fn_unit.track_pages(virt, &page_list);
    let generation = ctx.fn_unit.generation(virt);
    ctx.fn_unit.pending = Some(Pending {
        virt,
        phys: cand.phys,
        state,
        generation,
        state_flags,
        pages: page_list,
        ret_imm: cand.ret_summary & 0xFFFF,
    });
    ctx.compiling = Some((wasm_table_index, CompilingPageState::Unit));
    stat_add(S_COMPILES, 1.0);

    codegen_finalize(
        wasm_table_index,
        cand.phys,
        state_flags,
        ctx.wasm_builder.get_output_ptr() as u32,
        ctx.wasm_builder.get_output_len(),
    );
    Ok(())
}

fn fn_unit_finished(ctx: &mut JitState, wasm_table_index: WasmTableIndex) {
    use crate::fn_unit::*;
    let p = match ctx.fn_unit.pending.take() {
        Some(p) => p,
        None => {
            free_wasm_table_index(ctx, wasm_table_index);
            return;
        },
    };
    if p.generation != ctx.fn_unit.generation(p.virt) && !mutation(M_NO_GENERATION_CHECK) {
        stat_add(S_WRITTEN_DURING_COMPILE, 1.0);
        free_wasm_table_index(ctx, wasm_table_index);
        return;
    }
    stat_add(S_PUBLISHED, 1.0);
    ctx.fn_unit.units.insert(
        p.virt,
        Unit {
            phys: p.phys,
            index: wasm_table_index,
            state: p.state,
            generation: p.generation,
            state_flags: p.state_flags,
            pages: p.pages,
            ret_imm: p.ret_imm,
        },
    );
}

fn fn_unit_maybe_compile(ctx: &mut JitState, virt: u32, state_flags: CachedStateFlags) {
    use crate::fn_census::{RET_KNOWN, RET_MIXED};
    use crate::fn_unit::*;
    if ctx.compiling.is_some() || ctx.aot_staged.is_some() || ctx.fn_unit.pending.is_some() {
        return;
    }
    let cand = match crate::fn_census::unit_candidate(&mut ctx.fn_census, virt) {
        Some(c) => c,
        None => return,
    };
    if cand.entries < threshold() || ctx.fn_unit.refused.get(&virt) == Some(&cand.analyses) {
        return;
    }
    let refuse = |ctx: &mut JitState, stat: usize| {
        stat_add(stat, 1.0);
        ctx.fn_unit.refused.insert(virt, cand.analyses);
    };
    if !cand.current {
        stat_add(S_REFUSE_STALE_ROW, 1.0);
        return;
    }
    if !state_flags.is_32() || !state_flags.has_flat_segmentation() {
        return refuse(ctx, S_REFUSE_STATE);
    }
    if cand.unit != 0 || cand.window != 0 {
        return refuse(ctx, S_REFUSE_NOT_M1);
    }
    if cand.ret_summary & RET_KNOWN == 0 || cand.ret_summary & RET_MIXED != 0 {
        return refuse(ctx, S_REFUSE_RET_FORM);
    }
    if cand.pages.is_empty() || cand.runs.is_empty() {
        return refuse(ctx, S_REFUSE_SHAPE);
    }
    match cpu::translate_address_read_no_side_effects(virt as i32) {
        Ok(phys) if phys == cand.phys => {},
        _ => {
            stat_add(S_REFUSE_PHYS, 1.0);
            return;
        },
    }
    match fn_unit_compile(ctx, virt, &cand, state_flags) {
        Ok(()) => {},
        Err(S_DEFERRED_BUSY) => stat_add(S_DEFERRED_BUSY, 1.0),
        Err(stat) => refuse(ctx, stat),
    }
}

/// Dispatcher side: the unit to enter at `virt`, if one is current. Compiles admitted rows.
pub unsafe fn fn_unit_lookup(virt: u32, state_flags: CachedStateFlags) -> Option<FnUnitEntry> {
    use crate::fn_unit::*;
    if unsafe { JIT_DISABLED } {
        return None;
    }
    let mut ctx = get_jit_state();
    let (phys, index, state, generation, flags, ret_imm) = match ctx.fn_unit.units.get(&virt) {
        Some(u) => (u.phys, u.index, u.state, u.generation, u.state_flags, u.ret_imm),
        None => {
            fn_unit_maybe_compile(&mut ctx, virt, state_flags);
            return None;
        },
    };
    if generation != ctx.fn_unit.generation(virt) && !mutation(M_NO_GENERATION_CHECK) {
        stat_add(S_SKIP_GENERATION, 1.0);
        ctx.fn_unit.units.remove(&virt);
        free_wasm_table_index(&mut ctx, index);
        return None;
    }
    if flags != state_flags {
        stat_add(S_SKIP_STATE, 1.0);
        return None;
    }
    match cpu::translate_address_read_no_side_effects(virt as i32) {
        Ok(p) if p == phys => {},
        _ => {
            stat_add(S_SKIP_MAPPING, 1.0);
            return None;
        },
    }
    let esp = cpu::read_reg32(crate::regs::ESP as i32) as u32;
    let ret_addr = match cpu::translate_address_read_no_side_effects(esp as i32) {
        Ok(p) if esp & 0xFFF <= 0xFFC && !memory::in_mapped_range(p) => memory::read32s(p) as u32,
        _ => {
            stat_add(S_SKIP_STACK, 1.0);
            return None;
        },
    };
    Some(FnUnitEntry { index: index.to_u16(), state, ret_addr, esp, ret_imm })
}

/// After the unit returned: MATCHED when its RET landed on the pushed return address with the
/// recorded `ret imm16` applied; otherwise EXITED at the EIP the unit left.
pub unsafe fn fn_unit_note_return(e: &FnUnitEntry, retired: u32) {
    use crate::fn_unit::*;
    stat_add(S_ENTRIES, 1.0);
    stat_add(S_INSNS, retired as f64);
    let expected_esp = e.esp.wrapping_add(4).wrapping_add(e.ret_imm);
    let matched = *global_pointers::instruction_pointer as u32 == e.ret_addr
        && cpu::read_reg32(crate::regs::ESP as i32) as u32 == expected_esp;
    if matched {
        stat_add(S_MATCHED, 1.0);
    }
    else {
        stat_add(S_EXITED, 1.0);
        if mutation(M_RESUME_AFTER_EXIT) {
            *global_pointers::instruction_pointer = e.ret_addr as i32;
            cpu::write_reg32(crate::regs::ESP as i32, expected_esp as i32);
        }
    }
}
