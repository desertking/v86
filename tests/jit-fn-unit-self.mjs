#!/usr/bin/env node
// Function units: isolated F.self control. One function on its own excluded page rewrites its
// own immediate while it runs as a published unit. Gated phases, scoped jit_smc_bail_count,
// state and retired counts compared with the interpreter at every checkpoint.
//
//   node tests/jit-fn-unit-self.mjs [--mutation=bits]

const { V86 } = await import("../build/libv86.mjs");

const MUTATION = +(process.argv.find(a => a.startsWith("--mutation="))?.split("=")[1] ?? 0);

const BASE = 0x100000, ENTRY_OFF = 0x20, IMAGE = 0x8000;
const PD = 0x200000, PT0 = 0x201000, PT1 = 0x202000;
const STACK = 0x380000, GATE_FLAG = 0x401020;
const GDT_OFF = 0xE00, GDTR_OFF = 0xE20;
const FN_LO = 0x2000, FN_HI = 0x7000, SELF_OFF = 0x6000;
const CHECK_PORT = 0x5F0, GATE_PORT = 0x5E0;
const ROUND = 64, AFTER = 16, IMM0 = 0x1234, NEW_IMM = 0x400, GATE_MS = 60000;
const MEM_SIZE = 32 * 1024 * 1024, TIMEOUT_MS = 120000;
const S = { ENTRIES: 0, MATCHED: 1, EXITED: 2, COMPILES: 3, PUBLISHED: 4, WRITTEN: 5, FAILED: 6, INVALIDATED: 7 };
const NONE = 0xFFFFFFFF;

function build_image()
{
    const buf = new Uint8Array(IMAGE);
    const dv = new DataView(buf.buffer);
    const MAGIC = 0x1BADB002, FLAGS = 0x10000;
    [MAGIC, FLAGS, (-(MAGIC + FLAGS)) >>> 0, BASE, BASE, BASE + IMAGE, BASE + 0x10000, BASE + ENTRY_OFF]
        .forEach((v, i) => dv.setUint32(i * 4, v, true));
    const asm = start => {
        const a = { o: start };
        a.emit = (...b) => { for(const x of b) buf[a.o++] = x & 0xff; };
        a.u32 = v => { dv.setUint32(a.o, v >>> 0, true); a.o += 4; };
        a.u16 = v => { dv.setUint16(a.o, v & 0xffff, true); a.o += 2; };
        a.here = () => BASE + a.o;
        a.call = target => { a.emit(0xE8); a.u32(target - (BASE + a.o + 4)); };
        a.out = v => { a.emit(0xBA); a.u32(CHECK_PORT); a.emit(0xB0, v, 0xEE); };
        return a;
    };
    const F = { self: BASE + SELF_OFF };
    const sm = asm(SELF_OFF);
    sm.emit(0xB8); sm.u32(IMM0);
    sm.emit(0xF7, 0xC1); sm.u32(0x3FF);
    sm.emit(0x75, 0x06);
    sm.emit(0x89, 0x0D); sm.u32(F.self + 1);
    sm.emit(0xC3);

    buf.set([0,0,0,0,0,0,0,0, 0xFF,0xFF,0,0,0,0x9A,0xCF,0, 0xFF,0xFF,0,0,0,0x92,0xCF,0], GDT_OFF);
    dv.setUint16(GDTR_OFF, 23, true);
    dv.setUint32(GDTR_OFF + 2, BASE + GDT_OFF, true);
    const a = asm(ENTRY_OFF);
    a.emit(0x0F, 0x01, 0x15); a.u32(BASE + GDTR_OFF);
    a.emit(0xEA); a.u32(0); a.u16(0x08);
    dv.setUint32(a.o - 6, BASE + a.o, true);
    a.emit(0x66, 0xB8, 0x10, 0x00, 0x8E, 0xD8, 0x8E, 0xC0, 0x8E, 0xD0);
    a.emit(0xBC); a.u32(STACK);
    a.emit(0xB8); a.u32(PD);
    a.emit(0x0F, 0x22, 0xD8);
    a.emit(0x0F, 0x20, 0xC0);
    a.emit(0x0D); a.u32(0x80000000);
    a.emit(0x0F, 0x22, 0xC0);
    a.emit(0x31, 0xFF);

    const calls = n => {
        a.emit(0xBB); a.u32(n);
        const l = a.here();
        a.emit(0xB9); a.u32(1);
        a.call(F.self);
        a.emit(0x01, 0xC7);
        a.emit(0x4B);
        a.emit(0x75, (l - (a.here() + 2)) & 0xFF);
    };
    const gate = id => {
        const top = a.here();
        a.emit(0xBA); a.u32(GATE_PORT + id); a.emit(0xEE);
        a.emit(0x80, 0x3D); a.u32(GATE_FLAG); a.emit(0x00);
        a.emit(0x0F, 0x84); const jz = a.o; a.u32(0);
        a.emit(0x57);
        calls(ROUND);
        a.emit(0x5F);
        a.emit(0xE9); a.u32(top - (BASE + a.o + 4));
        dv.setUint32(jz, BASE + a.o - (BASE + jz + 4), true);
    };

    gate(1);
    a.out(1);
    a.emit(0xB9); a.u32(NEW_IMM);
    a.call(F.self);
    a.emit(0x01, 0xC7);
    a.out(2);
    gate(2);
    a.out(3);
    calls(AFTER);
    a.out(4);
    a.emit(0xF4);
    return { buf, F };
}

const F = build_image().F;

function run({ name, units = false, chain = 0, jit = true, mutation = 0, gates: gateConds = null })
{
    return new Promise((resolve, reject) => {
        const emulator = new V86({ autostart: false, memory_size: MEM_SIZE, disable_jit: jit ? 0 : 1, log_level: 0 });
        const img = build_image();
        const checks = {}, gates = {}, selfModules = [];
        let timer, defaults;
        const finish = status => {
            clearTimeout(timer);
            try { emulator.stop(); } catch(e) {}
            delete globalThis.__jitPublicationCapture;
            const cpu = emulator.v86.cpu, w = cpu.wm.exports;
            const out = {
                name, status, checks, gates, defaults, selfModules: selfModules.length,
                counter: new Uint32Array(cpu.wasm_memory.buffer, 664, 1)[0],
                edi: cpu.reg32[7] >>> 0,
                imm: new DataView(cpu.mem8.buffer, cpu.mem8.byteOffset).getUint32(F.self + 1, true),
            };
            w.fn_unit_set_enabled(0);
            w.fn_unit_set_chain(0);
            w.fn_unit_set_mutation(0);
            w.fn_unit_reset();
            w.fn_census_set_enabled(0);
            w.fn_census_reset();
            setTimeout(() => { cpu.jit_clear_cache(); resolve(out); }, 50);
        };
        emulator.bus.register("cpu-event-halt", () => finish("halt"));
        emulator.add_listener("emulator-loaded", () => {
            try {
                const cpu = emulator.v86.cpu, w = cpu.wm.exports;
                cpu.reboot_internal();
                cpu.reset_memory();
                defaults = { units: w.fn_unit_enabled() >>> 0, chain: w.fn_unit_get_chain() >>> 0 };
                w.fn_unit_reset();
                w.fn_unit_set_mutation(mutation);
                w.fn_unit_set_threshold(4);
                w.fn_census_set_enabled(1);
                if(units) w.fn_unit_set_enabled(1);
                if(chain) w.fn_unit_set_chain(chain);
                w.jit_set_region_exclusion(BASE + FN_LO, BASE + FN_HI);
                globalThis.__jitPublicationCapture = {
                    begin(start, tableIndex) {
                        if(start >>> 12 === F.self >>> 12) selfModules.push({ start, tableIndex });
                        return null;
                    },
                };
                cpu.jit_clear_cache?.();
                cpu.load_multiboot(img.buf.buffer);
                const dv = new DataView(cpu.mem8.buffer, cpu.mem8.byteOffset);
                dv.setUint32(PD + 0, PT0 | 3, true);
                dv.setUint32(PD + 4, PT1 | 3, true);
                for(let i = 0; i < 1024; i++)
                {
                    dv.setUint32(PT0 + i * 4, (i << 12) | 3, true);
                    dv.setUint32(PT1 + i * 4, ((i + 1024) << 12) | 3, true);
                }
                const counterNow = () => new Uint32Array(cpu.wasm_memory.buffer, 664, 1)[0];
                for(const id of [1, 2])
                    cpu.io.register_write(GATE_PORT + id, cpu, () => {
                        const g = gates[id] ??= { reads: [], t0: Date.now() };
                        g.reads.push(counterNow());
                        cpu.mem8[GATE_FLAG] = g.reads.length <= 2 ? 1
                            : !gateConds?.[id] || gateConds[id](w) ? 0
                            : Date.now() - g.t0 > GATE_MS ? (g.timeout = true, 0) : 1;
                    });
                cpu.io.register_write(CHECK_PORT, cpu, v => {
                    if(v === 1) w.jit_smc_bail_count_reset();
                    checks[v] = {
                        counter: counterNow(),
                        smc: w.jit_smc_bail_count() >>> 0,
                        regs: Array.from(cpu.reg32, x => x >>> 0),
                        eflags: cpu.get_eflags() >>> 0,
                        eip: cpu.instruction_pointer[0] >>> 0,
                        stats: Array.from({ length: w.fn_unit_stat_count() }, (_, i) => w.fn_unit_stat(i) >>> 0),
                        slot: w.fn_unit_slot(F.self) >>> 0,
                        chainSlot: w.fn_unit_chain_slot(F.self) >>> 0,
                        generation: w.fn_unit_generation(F.self) >>> 0,
                        imm: dv.getUint32(F.self + 1, true),
                    };
                });
                timer = setTimeout(() => finish("HANG"), TIMEOUT_MS);
                emulator.run();
            }
            catch(e) { reject(e); }
        });
    });
}

const failures = [];
const fail = msg => failures.push(msg);
const hex = v => "0x" + (v >>> 0).toString(16);

const published = chain => w => (w.fn_unit_slot(F.self) >>> 0) !== NONE && (!chain || (w.fn_unit_chain_slot(F.self) >>> 0) < 0xFFFF);
const gatesFor = chain => ({ 1: published(chain), 2: published(chain) });

const interp = await run({ name: "interpreter", jit: false });
const arms = [
    await run({ name: "off" }),
    await run({ name: "units", units: true, mutation: MUTATION, gates: gatesFor(0) }),
    await run({ name: "canonical", units: true, chain: 1, mutation: MUTATION, gates: gatesFor(1) }),
    await run({ name: "private", units: true, chain: 2, mutation: MUTATION, gates: gatesFor(2) }),
];

const round = (id) => interp.gates[id].reads[2] - interp.gates[id].reads[1];
const extra = (r, id) => Math.max(0, (r.gates[id]?.reads.length ?? 0) - 3) * round(id);
const adjust = { 1: r => extra(r, 1), 2: r => extra(r, 1), 3: r => extra(r, 1) + extra(r, 2), 4: r => extra(r, 1) + extra(r, 2) };

const expectEdi = (IMM0 + NEW_IMM * AFTER) >>> 0;

for(const r of [interp, ...arms])
{
    if(r.status !== "halt") fail(`${r.name}: guest did not reach hlt (${r.status})`);
    if(r.defaults.units !== 0 || r.defaults.chain !== 0) fail(`${r.name}: units/chain must default OFF (${JSON.stringify(r.defaults)})`);
    for(const k of [1, 2, 3, 4]) if(!r.checks[k]) fail(`${r.name}: checkpoint ${k} never reached`);
    for(const id of [1, 2])
    {
        const g = r.gates[id];
        if(!g || g.reads.length < 3) { fail(`${r.name}: gate ${id} not reached`); continue; }
        if(g.timeout) fail(`${r.name}: gate ${id}: unit not published after ${GATE_MS} ms`);
        for(let i = 2; i < g.reads.length; i++)
            if(((g.reads[i] - g.reads[i - 1]) >>> 0) !== round(id)) { fail(`${r.name}: gate ${id} round ${i} retired ${g.reads[i] - g.reads[i - 1]} != ${round(id)}`); break; }
    }
    if(r.edi !== expectEdi) fail(`${r.name}: edi ${hex(r.edi)} != expected ${hex(expectEdi)}`);
    if(r.imm !== NEW_IMM) fail(`${r.name}: immediate ${hex(r.imm)} != ${hex(NEW_IMM)}`);
}
if(interp.gates[1]?.reads.length !== 3 || interp.gates[2]?.reads.length !== 3) fail("interpreter: a gate did not run exactly two rounds");

for(const r of arms)
{
    for(const k of [1, 2, 3, 4])
    {
        const c = r.checks[k], ic = interp.checks[k];
        if(!c || !ic) continue;
        if(((c.counter - adjust[k](r)) >>> 0) !== ic.counter) fail(`${r.name}: retired at checkpoint ${k} ${c.counter} (- ${adjust[k](r)} gate rounds) != interpreter ${ic.counter}`);
        if(c.regs.some((v, i) => i !== 4 && v !== ic.regs[i]) || c.regs[4] !== ic.regs[4]) fail(`${r.name}: registers at checkpoint ${k} ${c.regs.map(hex)} != interpreter ${ic.regs.map(hex)}`);
        if(c.eflags !== ic.eflags) fail(`${r.name}: eflags at checkpoint ${k} ${hex(c.eflags)} != interpreter ${hex(ic.eflags)}`);
        if(c.eip !== ic.eip) fail(`${r.name}: eip at checkpoint ${k} ${hex(c.eip)} != interpreter ${hex(ic.eip)}`);
        if(c.imm !== ic.imm) fail(`${r.name}: immediate at checkpoint ${k} ${hex(c.imm)} != interpreter ${hex(ic.imm)}`);
    }
    if(((r.counter - adjust[4](r)) >>> 0) !== interp.counter) fail(`${r.name}: retired ${r.counter} != interpreter ${interp.counter} (+ gate rounds)`);
}
if(interp.checks[2] && interp.checks[2].regs[7] !== IMM0) fail(`interpreter: edi after the self-write call ${hex(interp.checks[2].regs[7])} != ${hex(IMM0)}`);
if(interp.checks[2] && interp.checks[2].imm !== NEW_IMM) fail("interpreter: the self-write did not land");

const off = arms[0];
for(const k of [1, 2, 3, 4])
    if(off.checks[k] && (off.checks[k].slot !== NONE || off.checks[k].stats.some(v => v !== 0))) fail(`off: unit state moved at checkpoint ${k}`);

const report = { mutation: MUTATION, interpreter: { retired: interp.counter }, arms: {} };
for(const r of arms.slice(1))
{
    const c1 = r.checks[1], c2 = r.checks[2], c3 = r.checks[3], c4 = r.checks[4];
    if(!c1 || !c2 || !c3 || !c4) continue;
    const d = (a, b, i) => (b.stats[i] - a.stats[i]) >>> 0;
    const chained = r.name !== "units";
    if(c1.slot === NONE) fail(`${r.name}: F.self unit not published at checkpoint 1`);
    if(chained && c1.chainSlot >= 0xFFFF) fail(`${r.name}: F.self chain slot not published at checkpoint 1`);
    if(c1.stats[S.ENTRIES] < 1) fail(`${r.name}: F.self unit never entered before checkpoint 1`);
    if(c1.stats[S.INVALIDATED] !== 0) fail(`${r.name}: invalidations before the self-write (${c1.stats[S.INVALIDATED]})`);
    if(d(c1, c2, S.ENTRIES) !== 1) fail(`${r.name}: self-write call entered the unit ${d(c1, c2, S.ENTRIES)} times, want 1`);
    if(d(c1, c2, S.EXITED) !== 1 || d(c1, c2, S.MATCHED) !== 0) fail(`${r.name}: self-write call exited ${d(c1, c2, S.EXITED)} / matched ${d(c1, c2, S.MATCHED)}, want 1 / 0`);
    if(d(c1, c2, S.INVALIDATED) !== 1) fail(`${r.name}: invalidations in the self-write phase ${d(c1, c2, S.INVALIDATED)}, want 1`);
    if(c2.smc !== 1) fail(`${r.name}: scoped jit_smc_bail_count ${c2.smc}, want 1`);
    if(c2.slot !== NONE) fail(`${r.name}: F.self unit still published after its self-write`);
    if(!(c2.generation > c1.generation)) fail(`${r.name}: generation ${c1.generation} -> ${c2.generation} did not advance`);
    if(c3.slot === NONE || !(c3.generation === c2.generation)) fail(`${r.name}: F.self not republished at the new generation before checkpoint 3`);
    if(d(c3, c4, S.ENTRIES) !== AFTER || d(c3, c4, S.MATCHED) !== AFTER) fail(`${r.name}: republished unit entries/matched ${d(c3, c4, S.ENTRIES)}/${d(c3, c4, S.MATCHED)}, want ${AFTER}/${AFTER}`);
    if(c4.smc !== 1) fail(`${r.name}: SMC bails after the self-write phase (${c4.smc})`);
    if(c4.stats[S.FAILED] !== 0) fail(`${r.name}: a unit compile failed`);
    report.arms[r.name] = {
        publishedAt1: { slot: c1.slot, chainSlot: chained ? c1.chainSlot : null, generation: c1.generation, entries: c1.stats[S.ENTRIES] },
        selfWrite: { entries: d(c1, c2, S.ENTRIES), exited: d(c1, c2, S.EXITED), matched: d(c1, c2, S.MATCHED), invalidated: d(c1, c2, S.INVALIDATED), smcBails: c2.smc, generation: c2.generation, edi: hex(c2.regs[7]), retired: c2.counter - adjust[2](r) },
        republished: { slot: c3.slot, generation: c3.generation, entries: d(c3, c4, S.ENTRIES), matched: d(c3, c4, S.MATCHED) },
        gateRounds: [r.gates[1].reads.length - 1, r.gates[2].reads.length - 1],
        retired: r.counter - adjust[4](r),
        modulesOnSelfPage: r.selfModules,
    };
}
report.interpreter.retiredAt = Object.fromEntries([1, 2, 3, 4].map(k => [k, interp.checks[k]?.counter]));
report.off = { smcBails: off.checks[2]?.smc, modulesOnSelfPage: off.selfModules, retired: off.counter };

if(failures.length)
{
    console.error("jit-fn-unit-self " + JSON.stringify(report));
    for(const f of failures) console.error("FAIL: " + f);
    process.exit(1);
}
console.log("jit-fn-unit-self " + JSON.stringify(report));
process.exit(0);
