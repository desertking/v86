#![allow(dead_code)]
macro_rules! dbg_assert { ($($arg:tt)*) => { assert!($($arg)*) }; }
#[path = "../../src/rust/fn_unit.rs"]
mod fn_unit;
#[path = "../../src/rust/page.rs"]
mod page;
#[path = "../../src/rust/state_flags.rs"]
mod state_flags;

mod jit {
    pub type FixedHasher = std::collections::hash_map::RandomState;
    pub const WASM_TABLE_SIZE: usize = 1024;
    #[derive(Copy, Clone, PartialEq, Eq)]
    pub struct WasmTableIndex(pub u16);
    impl WasmTableIndex {
        pub fn to_u16(self) -> u16 { self.0 }
    }
}

#[test]
fn revoked_chain_ownership_lasts_until_the_outermost_dispatch_returns() {
    use fn_unit::{Unit, Units};
    use jit::WasmTableIndex;
    use page::Page;
    use state_flags::CachedStateFlags;

    let mut units = Units::new();
    for index in 1_u16..=3 {
        let virt = u32::from(index) << 12;
        let page = Page::page_of(virt);
        units.units.insert(virt, Unit {
            phys: virt, index: WasmTableIndex(index), state: 0, generation: 1,
            state_flags: CachedStateFlags::of_u32(0), pages: vec![page],
            ret_imm: 0, chain: Some(WasmTableIndex(10 + index)), token: 1, links: Vec::new(),
        });
        units.track_pages(virt, &[page]);
        if index > 1 { units.dependants.insert(virt, vec![virt - 4096]); }
    }
    units.enter_dispatch();
    units.enter_dispatch();
    let mut free = Vec::new();
    units.drop_unit(3 << 12, &mut free);
    assert!(free.is_empty());
    assert!(units.units.is_empty());
    assert!(units.leave_dispatch().is_empty());
    for index in 1_u16..=3 {
        let page = Page::of_u32(u32::from(index));
        assert!(units.holds_page(page));
        assert!(units.slot_has_page(index, page));
        assert!(units.slot_has_page(10 + index, page));
    }
    let retired = units.leave_dispatch();
    assert_eq!(retired.len(), 3);
    for unit in retired {
        for page in unit.pages {
            assert!(!units.holds_page(page));
            assert!(!units.slot_has_page(unit.index.to_u16(), page));
        }
    }
}
