// Differential test and offline fixed-work benchmark for cross-module indirect branches.
import assert from "node:assert/strict";
import fs from "node:fs";
import { V86 } from "../build/libv86.mjs";

globalThis.__fs = fs;
const bench = process.argv[2] === "--bench";
const dispatch = process.argv[2] === "--dispatch";
const baseline = bench || dispatch ? undefined : process.argv[2];
const engine = new URL("../build/v86.wasm", import.meta.url).pathname;
const base = 0x100000;
const entry = 0x40;
const stack = base + 0x7000;
const pointers = base + 0x8000;
const phaseDone = 0x9990;
const guestPatch = 0x9991;
const pageDirectory = 0x300000;
const pageTable = 0x301000;
const warm = 100_000;
const work = 8_000_000;

function image(kind, alias, iterations, patch) {
    const img = new Uint8Array(0x8020);
    const dv = new DataView(img.buffer);
    const a = 0x1000 + 0x180, b = 0x2000 + (alias ? 0x180 : 0x240);
    const c = 0x3300, d = alias ? 0x4300 : 0x4440, remapped = 0x5300;
    const magic = 0x1BADB002, flags = 0x10000;
    [magic, flags, -(magic + flags), base, base, base + img.length,
        base + img.length, base + entry].forEach((value, i) => dv.setUint32(i * 4, value, true));
    [c, d, b, a].forEach((address, i) => dv.setUint32(pointers - base + i * 4, base + address, true));

    let pos = entry;
    const labels = { a, b };
    const fixups = [];
    const emit = (...data) => { img.set(data, pos); pos += data.length; };
    const word = n => { dv.setUint32(pos, n, true); pos += 4; };
    const label = name => { labels[name] = pos; };
    const relative = name => { fixups.push([pos, name]); word(0); };
    const jump = name => { emit(0xE9); relative(name); };
    const branchDone = () => { emit(0x49, 0x0F, 0x84); relative("done"); }; // dec ecx / jz
    const port = p => emit(0x66, 0xBA, p & 0xFF, p >> 8, 0xEE); // mov dx, p / out dx, al
    const indirect = (opcode, i) => { emit(0xFF, opcode); word(pointers + 4 * i); };
    const write = (address, value) => { emit(0xC7, 0x05); word(address); word(value); };
    const mov = (reg, value) => { emit(0xB8 + reg); word(value); };
    const ifPhase = (n, body) => {
        emit(0x83, 0xFE, n, 0x75, 0); // cmp esi, n / jne around body
        const displacement = pos - 1;
        body();
        assert.ok(pos - displacement - 1 <= 127);
        img[displacement] = pos - displacement - 1;
    };

    mov(4, stack);
    write(pageDirectory, pageTable | 3);
    mov(0, 3);
    mov(1, 1024);
    mov(2, pageTable);
    emit(0x89, 0x02, 0x05); word(0x1000); // mov [edx],eax / add eax,0x1000
    emit(0x83, 0xC2, 4, 0x49, 0x75, 0xF3); // add edx,4 / dec ecx / jnz
    mov(0, pageDirectory);
    emit(0x0F, 0x22, 0xD8); // mov cr3,eax
    emit(0x0F, 0x20, 0xC0, 0x0D); word(0x80000000); // mov eax,cr0 / or eax,PG
    emit(0x0F, 0x22, 0xC0); // mov cr0,eax
    emit(0x31, 0xC0, 0x31, 0xF6); // xor eax,eax / xor esi,esi (phase number)
    jump("phase");
    label("done");
    port(phaseDone);
    emit(0x46); // inc esi
    if (patch) {
        ifPhase(1, () => {
            write(base + c + 1, 17);
            port(guestPatch); // ends the block after the guest writes a hot code page
        });
        if (kind === "call-ret") {
            ifPhase(2, () => write(pointers, base + d));
        }
        ifPhase(3, () => {
            if (kind === "call-ret") write(pointers, base + c);
            write(pageTable + ((base + c) >>> 12) * 4, ((base + remapped) & ~0xFFF) | 3);
            emit(0x0F, 0x01, 0x3D); word(base + c); // invlpg [c]
        });
    }
    label("phase");
    emit(0xB9); word(iterations);
    jump("a");
    for (const [i, start] of [a, b].entries()) {
        pos = start;
        if (kind === "call-ret") {
            indirect(0x15, i); // call [target]
            if (i === 0) branchDone();
            jump(i === 0 ? "b" : "a");
        }
        else {
            if (i === 0) branchDone();
            indirect(0x25, i); // jmp [target]
        }
    }
    for (const [i, start] of [c, d, remapped].entries()) {
        pos = start;
        emit(0x05); word([1, 3, 41][i]); // add eax, imm32
        if (kind === "call-ret") emit(0xC3);
        else indirect(0x25, i === 1 ? 3 : 2);
    }
    for (const [pos, name] of fixups) dv.setInt32(pos, labels[name] - pos - 4, true);
    return { img, c, d };
}

const fingerprint = w => [w.jit_codegen_fingerprint_hi(), w.jit_codegen_fingerprint_lo()]
    .map(x => (x >>> 0).toString(16).padStart(8, "0")).join("");

function run({ kind, alias, pic, patch, iterations, wasm = engine }) {
    const measuring = bench || dispatch;
    const interpreter = pic === "interp";
    const { img, d } = image(kind, alias, iterations, patch);
    return new Promise((resolve, reject) => {
        const emu = new V86({
            autostart: false, memory_size: 16 * 1024 * 1024, disable_jit: +interpreter,
            log_level: 0, wasm_path: wasm,
        });
        const timeout = setTimeout(() => reject(new Error("guest timed out")), 60_000);
        emu.add_listener("emulator-loaded", () => {
            const cpu = emu.v86.cpu, w = cpu.wm.exports;
            cpu.reboot_internal();
            cpu.reset_memory();
            for (const [i, v] of [[1, 1], [4, 1], [5, 1], [11, 1], [12, 1], [13, 1], [22, 1]]) {
                cpu.set_jit_config(i, v);
            }
            assert.equal(cpu.get_jit_config(0), +interpreter);
            w.set_jit_ret_memo_inline(1);
            w.set_dispatch_stats(+!bench);
            assert.equal(w.get_jit_indirect_site_cache?.() ?? 0, 0);
            const offHash = fingerprint(w);
            if (pic === "on") {
                const offFingerprint = [w.jit_codegen_fingerprint_lo(), w.jit_codegen_fingerprint_hi()];
                w.set_jit_indirect_site_cache(1);
                assert.equal(w.get_jit_indirect_site_cache(), 1);
                assert.notEqual(fingerprint(w), offHash);
                assert.notEqual(w.jit_aot_tx_begin(898, 1, ...offFingerprint), 0);
                assert.equal(w.jit_aot_tx_begin(898, 1,
                    w.jit_codegen_fingerprint_lo(), w.jit_codegen_fingerprint_hi()), 0);
                assert.equal(w.jit_aot_tx_abort(), 0);
                w.set_jit_indirect_site_cache(0);
                assert.equal(fingerprint(w), offHash);
                w.set_jit_indirect_site_cache(1);
            }
            cpu.load_multiboot(img.buffer);
            const checkpoints = [];
            const readCounters = () => Object.fromEntries(Object.entries({
                picHits: 29, memoAliases: 19, chainHits: 11, misses: 12, budget: 22,
            }).map(([key, index]) => [key, w.profiler_dispatch_stat_get(index)]));
            let start, startInstr, warmCounters, completed = 0;
            cpu.io.register_write(guestPatch, cpu, () => {});
            cpu.io.register_write(phaseDone, cpu, () => {
                const now = performance.now();
                const instr = cpu.instruction_counter[0] >>> 0;
                if (!measuring) {
                    checkpoints.push({
                        regs: Array.from({ length: 8 }, (_, i) => cpu.reg32[i] >>> 0),
                        flags: w.get_eflags() >>> 0,
                    });
                }
                if (++completed === (patch ? 4 : 2)) {
                    clearTimeout(timeout);
                    emu.stop();
                    const counts = readCounters();
                    if (dispatch) {
                        for (const key of Object.keys(counts)) counts[key] -= warmCounters[key];
                    }
                    resolve({
                        offHash, checkpoints, checksum: cpu.reg32[0] >>> 0, stack: cpu.reg32[4] >>> 0,
                        ...counts, ms: now - start, instructions: (instr - startInstr) >>> 0,
                    });
                }
                else if (patch && completed === 2) {
                    const addr = base + d + 1;
                    cpu.mem8[addr] = 29;
                    w.jit_dirty_cache(addr, addr + 1);
                }
                start = now;
                startInstr = instr;
                if (dispatch) warmCounters = readCounters();
            });
            emu.run();
        });
    });
}

for (const kind of ["jmp", "call-ret"]) {
    for (const alias of [false, true]) {
        const config = { kind, alias, patch: !(bench || dispatch), iterations: warm };
        if (bench || dispatch) {
            const rows = [];
            const arms = bench ? ["off", "on", "on", "off", "off", "on", "on", "off"] : ["off", "on"];
            const iterations = bench ? work : 2_000_000;
            for (const pic of arms) {
                const r = await run({ ...config, iterations, pic });
                const sum = kind === "jmp" ? 8 * (iterations - 1) : 8 * iterations - 6;
                assert.equal(r.checksum, sum);
                assert.equal(r.stack, stack);
                const { instructions, picHits, memoAliases, chainHits, misses, budget } = r;
                assert.equal(instructions, rows[0]?.instructions ?? instructions);
                rows.push(bench
                    ? { pic, ms: +r.ms.toFixed(2), instructions }
                    : { pic, instructions, picHits, memoAliases, chainHits, realMisses: misses - budget, budget });
            }
            console.log(JSON.stringify({ kind, alias, rows }));
        }
        else {
            const interp = await run({ ...config, pic: "interp" });
            const off = await run({ ...config, pic: "off" });
            const on = await run({ ...config, pic: "on" });
            for (const r of [off, on]) assert.deepEqual(r.checkpoints, interp.checkpoints);
            const expectedPerPhase = kind === "jmp"
                ? [4, 20, 46, 70].map(v => v * (warm - 1))
                : [4 * warm - 3, 20 * warm - 3, 29 * (2 * warm - 1), 70 * warm - 29];
            let expected = 0;
            assert.deepEqual(on.checkpoints.map(x => x.regs[0]),
                expectedPerPhase.map(v => expected += v));
            assert.equal(on.stack, stack);
            assert.ok(on.picHits >= warm, "the inline path was not exercised");
            assert.equal(off.picHits, 0);
            assert.equal(on.offHash, off.offHash);
            if (baseline) {
                const before = await run({ ...config, pic: "off", wasm: baseline });
                assert.equal(before.offHash, off.offHash);
                assert.deepEqual(before.checkpoints, interp.checkpoints);
            }
            console.log(JSON.stringify({ kind, alias, hash: off.offHash,
                checksums: on.checkpoints.map(x => x.regs[0]), picHits: on.picHits,
                memoAliases: [off.memoAliases, on.memoAliases], realMisses: [
                    off.misses - off.budget, on.misses - on.budget,
                ] }));
        }
    }
}
process.exit(0);
