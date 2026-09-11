#!/usr/bin/env python3
"""v22 - surgical R850/R836 transplant into the fixed IPTV/DI image.

Unlike v19/v20 this does NOT copy a blanket 316 KB window over the fixed
kernel.  The fixed kernel's own code and data are left byte-for-byte intact;
the working image's driver is copied into a *private* area carved out above
__bss_end, and only two words of the fixed image are modified:

    word @ 0x901086d8   heap base      0x90681cf0 -> past the private area
    word @ 0x90072408   frontend table 0x90447a3c -> private 4-record table

v21 also rewrote the table length at 0x9007240c from 0x90 to 0xd8 so it could
register six records.  That is what killed it (Kernel Panic 14, TLB Miss, PC
0x18).  0x90 is not a record count, it is a stack ceiling: the consumer at
0x900721f2 reserves a 0xb8-byte frame, points a local buffer at sp+16, and
0x9010b904 -- which is a plain memcpy(dst, src, n), not a table registrar --
copies n bytes there.  Saved r8..lr sit at sp+0xb8..sp+0xb8+28, so the buffer
holds at most 0xb8-0x10 = 0xa8 bytes.  Copying 0xd8 wrote up to sp+0xe8 and
put table offset 0xc4 -- record 5's xtal field, 0x18 -- into the saved link
register at sp+0xd4; the epilogue's jmp lr then fetched from 0x18.  All four
smashed slots matched the panic's r12/r13/r14/r15 exactly.

Hence 4 records / 0x90 bytes is a hard ceiling (5 would need 0xb4, ending at
sp+0xc4, still inside the saved registers).  The R850 entry therefore has to
displace an existing tuner rather than be appended: MXL608 is dropped and
Si2141 kept as the fallback, since Si2141 shares the R850 IF of 5000 kHz
while MXL608 wants 4500.  Both are dead on this board anyway -- the stock
fixed image reports tuner adapt fail for every frontend.

Everything else is additive.  Nothing in the fixed image is overwritten.

Why the private area is safe here and was not in v15..v18:  those versions
placed code above __bss_end without moving the heap, so malloc ate it (v18
died with Missaligned Access at 0x90683ca8).  The heap base is a single
literal loaded at 0x90108682 and stored to [0x905fc5c0]; the heap *size* is
recomputed at 0x90108694 as region_end - base, so bumping the base shrinks
the heap automatically and the region below the new base becomes private.

This is a static-analysis candidate.  Successful decompression proves
nothing.  Do not flash without UART/programmer recovery.
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
# Reuse the proven, unmodified v20 container pipeline verbatim.
from port_r850_experimental import (  # noqa: E402
    BASE,
    FLASH_SIZE,
    entry,
    extract_ecos,
    repack,
    table_entries,
)

# ---------------------------------------------------------------- geometry --
FIXED_BSS_START = 0x905C9DF8        # == fixed image end, loop at 0x90000636
FIXED_BSS_END = 0x90681CEC
HEAP_BASE_SLOT = 0x901086D8         # unique word holding 0x90681cf0
HEAP_BASE_OLD = 0x90681CF0
PRIV_BASE = 0x90682000              # first free word above __bss_end

TABLE_BASE_SLOT = 0x90072408        # lrw @ 0x90072206
TABLE_SIZE_SLOT = 0x9007240C        # lrw @ 0x90072208 - READ ONLY, never patched
TABLE_RECORDS = 4                   # hard ceiling, see the module docstring
STACK_BUF_LIMIT = 0xA8              # 0xb8 frame - 0x10 buffer offset
FIXED_TABLE = 0x90447A3C
WORK_TABLE = 0x9045C120
REC = 0x24

WORK_BSS_START = 0x905E1A18         # working image end
WORK_BSS_END = 0x90685800
BSS_TAIL = 0x200                    # margin past the last referenced word
REMAP_SPAN = 0x400                  # max interior offset into a matched function

# Source spans copied verbatim out of the working image.  Each moves as a
# single unit so every PC-relative br/bt/bf/bsr inside it stays correct, and
# every delta is a multiple of 4 so lrw slot arithmetic ((va+2)&~3)+4*d is
# preserved.  The main span is the branch-closed hull of the R850 closure.
SEGMENTS = (
    ("code.hull", 0x900B3B70, 0x900C3880),  # the R850 driver proper
    ("code.i2c", 0x904430B0, 0x904437A0),   # its I2C transfer helpers
    ("str.i2c", 0x90443D40, 0x90443E00),    # "R850/R836", "1/3".."3/3", "OK"
    ("data.tab", 0x90466300, 0x90467900),   # name/ptr tables + Si2141 strings
    ("data.cfg", 0x904EC780, 0x904ED100),   # DVB-C/T constant + state tables
)

# Every code segment is branch-closed: no br/bt/bf/bsr inside it targets an
# address outside it.  That is what makes the unit move sound -- the whole
# span shifts by one delta, so every PC-relative displacement stays valid
# without being decoded or rewritten.  code.i2c starts at 0x904430b0 rather
# than at its own first function because two bsr's reach down to the helpers
# at 0x904430b0 and 0x904430ec; including them closes the segment.

# Branch-closed chunks actually reachable from the R850 roots.  A literal
# that cannot be resolved inside one of these is fatal; elsewhere in the hull
# it is dead filler between chunks and only worth reporting.
REACHABLE = (
    (0x900B3B7E, 0x900B537E), (0x900B5C34, 0x900B5C48),
    (0x900B6058, 0x900BC082), (0x900BC340, 0x900BFBF2),
    (0x900BFCAC, 0x900BFCE0), (0x900BFD50, 0x900BFD5C),
    (0x900BFF0C, 0x900C1FF8), (0x900C2054, 0x900C3854),
    (0x904430B0, 0x904437A0),
)

# Words inside the copied data that fall in the kernel's address range by
# coincidence and are NOT pointers.  0x904ece90 onwards is a table of 48-byte
# records of opaque binary coefficients -- 903f49c0 sits between 7a89e113 and
# 509af107 and its two values differ in a single nibble, which is how numbers
# look, not how two unrelated code pointers look.  Relocating them would
# corrupt the tuning constants, so they are deliberately left alone.  Listing
# them here makes the exception checked: any NEW unresolved word fails.
KNOWN_UNRESOLVED = (
    (0x904ECEA4, 0x903F49C0), (0x904ECED4, 0x903F49C0),
    (0x904ECF04, 0x903F49C0), (0x904ECF34, 0x903A49C0),
    (0x904ECF64, 0x903A49C0), (0x904ECF94, 0x903A49C0),
)

# Functions that exist in BOTH builds at different addresses.  Established by
# literal-masked structural matching, cross-checked against raw 32-byte
# equality wherever the literal pools happen not to interfere, and against the
# deltas the v20 script derived empirically.  Every entry falls into one of a
# few consistent per-module deltas, which is the real evidence that these are
# the same functions and not coincidental byte patterns:
#
#   -0xbe30   the 0x90114xxx..0x90119xxx module   (== v20 RANGES[0])
#   -0x340    the 0x900aaxxx module               (== v20 RANGES[1])
#   -0xb974   the 0x900c39xx..0x900c42xx module
#   -0xb9e8   the 0x900c58xx..0x900c5fxx module
#
# These are deliberately REMAPPED rather than copied.  They are shared kernel
# and frontend helpers -- 0x9045b374 is the string "femem", the frontend
# memory pool's name -- so duplicating them would fork state that the rest of
# the fixed kernel is still using.  Copying is only safe for the work-only
# R850 code, which is what the segments above carry.
REMAP = {
    # -0xbce4  (73)  90352de8..90368448
    0x90352DE8: 0x90347104, 0x90353B5C: 0x90347E78, 0x90354784: 0x90348AA0,
    0x90354CA8: 0x90348FC4, 0x9035656C: 0x9034A888, 0x9035668C: 0x9034A9A8,
    0x90356A00: 0x9034AD1C, 0x90356C64: 0x9034AF80, 0x903573E4: 0x9034B700,
    0x903577EC: 0x9034BB08, 0x90357BDC: 0x9034BEF8, 0x90358B4C: 0x9034CE68,
    0x90358E18: 0x9034D134, 0x90358E50: 0x9034D16C, 0x90358E88: 0x9034D1A4,
    0x90358EC0: 0x9034D1DC, 0x90358EF8: 0x9034D214, 0x90358F00: 0x9034D21C,
    0x90358FD4: 0x9034D2F0, 0x90359000: 0x9034D31C, 0x9035987C: 0x9034DB98,
    0x9035ABBC: 0x9034EED8, 0x9035ACFC: 0x9034F018, 0x9035AD08: 0x9034F024,
    0x9035AD14: 0x9034F030, 0x9035AD80: 0x9034F09C, 0x9035ADB0: 0x9034F0CC,
    0x9035ADB4: 0x9034F0D0, 0x9035ADB8: 0x9034F0D4, 0x9035ADBC: 0x9034F0D8,
    0x9035ADC0: 0x9034F0DC, 0x9035AE00: 0x9034F11C, 0x9035AE20: 0x9034F13C,
    0x9035AE44: 0x9034F160, 0x9035BEBC: 0x903501D8, 0x9035D120: 0x9035143C,
    0x9035D82C: 0x90351B48, 0x9035F5F8: 0x90353914, 0x9035FBE8: 0x90353F04,
    0x9035FD64: 0x90354080, 0x9036069C: 0x903549B8, 0x90360BC4: 0x90354EE0,
    0x903611B8: 0x903554D4, 0x90361510: 0x9035582C, 0x90361714: 0x90355A30,
    0x903618C8: 0x90355BE4, 0x903619C4: 0x90355CE0, 0x90361D54: 0x90356070,
    0x90362170: 0x9035648C, 0x9036280C: 0x90356B28, 0x90362D68: 0x90357084,
    0x90363678: 0x90357994, 0x90363CE8: 0x90358004, 0x9036442C: 0x90358748,
    0x90364D44: 0x90359060, 0x90365484: 0x903597A0, 0x90365948: 0x90359C64,
    0x90365CEC: 0x9035A008, 0x90365FD8: 0x9035A2F4, 0x90366244: 0x9035A560,
    0x903663A4: 0x9035A6C0, 0x90366490: 0x9035A7AC, 0x903664DC: 0x9035A7F8,
    0x90366B5C: 0x9035AE78, 0x90367080: 0x9035B39C, 0x90367474: 0x9035B790,
    0x9036779C: 0x9035BAB8, 0x90367B40: 0x9035BE5C, 0x90367CCC: 0x9035BFE8,
    0x90367DCC: 0x9035C0E8, 0x90367E2C: 0x9035C148, 0x90368288: 0x9035C5A4,
    0x90368448: 0x9035C764,
    # -0xbe30  (34)  90114cb8..90124e60
    0x90114CB8: 0x90108E88, 0x90114E44: 0x90109014, 0x90114E78: 0x90109048,
    0x90114EB0: 0x90109080, 0x90117158: 0x9010B328, 0x90117210: 0x9010B3E0,
    0x90117268: 0x9010B438, 0x90117354: 0x9010B524, 0x9011743C: 0x9010B60C,
    0x90117734: 0x9010B904, 0x90117810: 0x9010B9E0, 0x90118458: 0x9010C628,
    0x9011846C: 0x9010C63C, 0x901185F4: 0x9010C7C4, 0x90118734: 0x9010C904,
    0x9011877C: 0x9010C94C, 0x90118790: 0x9010C960, 0x901187A4: 0x9010C974,
    0x901187F0: 0x9010C9C0, 0x90118ADC: 0x9010CCAC, 0x90118AF0: 0x9010CCC0,
    0x901198D4: 0x9010DAA4, 0x9011AC14: 0x9010EDE4, 0x9011ADA0: 0x9010EF70,
    0x9011ADD8: 0x9010EFA8, 0x9011C2A8: 0x90110478, 0x9011D40C: 0x901115DC,
    0x9011DE34: 0x90112004, 0x9011E9E4: 0x90112BB4, 0x9011FA00: 0x90113BD0,
    0x901208A0: 0x90114A70, 0x90122228: 0x901163F8, 0x901222B4: 0x90116484,
    0x90124E60: 0x90119030,
    # -0xb9dc  (20)  900c6aa0..900c7300
    0x900C6AA0: 0x900BB0C4, 0x900C6ACC: 0x900BB0F0, 0x900C6AE6: 0x900BB10A,
    0x900C6AF0: 0x900BB114, 0x900C6B08: 0x900BB12C, 0x900C6B18: 0x900BB13C,
    0x900C7174: 0x900BB798, 0x900C71C0: 0x900BB7E4, 0x900C71C8: 0x900BB7EC,
    0x900C71D0: 0x900BB7F4, 0x900C71D8: 0x900BB7FC, 0x900C71F2: 0x900BB816,
    0x900C71FA: 0x900BB81E, 0x900C7202: 0x900BB826, 0x900C720A: 0x900BB82E,
    0x900C7212: 0x900BB836, 0x900C721A: 0x900BB83E, 0x900C7222: 0x900BB846,
    0x900C722A: 0x900BB84E, 0x900C7300: 0x900BB924,
    # -0x340  (20)  900aa6cc..900b3a6c
    0x900AA6CC: 0x900AA38C, 0x900AA770: 0x900AA430, 0x900AA7C4: 0x900AA484,
    0x900ABA48: 0x900AB708, 0x900ABA58: 0x900AB718, 0x900B3668: 0x900B3328,
    0x900B36A8: 0x900B3368, 0x900B36B0: 0x900B3370, 0x900B36DC: 0x900B339C,
    0x900B36F0: 0x900B33B0, 0x900B3704: 0x900B33C4, 0x900B3718: 0x900B33D8,
    0x900B372C: 0x900B33EC, 0x900B3740: 0x900B3400, 0x900B3770: 0x900B3430,
    0x900B37CC: 0x900B348C, 0x900B38F4: 0x900B35B4, 0x900B3938: 0x900B35F8,
    0x900B3A30: 0x900B36F0, 0x900B3A6C: 0x900B372C,
    # -0x14594  (12)  9043afdc..904430ec
    0x9043AFDC: 0x90426A48, 0x9043CB74: 0x904285E0, 0x9043D954: 0x904293C0,
    0x9043D994: 0x90429400, 0x9043D9F0: 0x9042945C, 0x9043DF90: 0x904299FC,
    0x9043E000: 0x90429A6C, 0x9043E59C: 0x9042A008, 0x9043F204: 0x9042AC70,
    0x9043F26C: 0x9042ACD8, 0x904430B0: 0x9042EB1C, 0x904430EC: 0x9042EB58,
    # -0x14888  (8)  904b31b0..904b3ad4
    0x904B31B0: 0x9049E928, 0x904B32F0: 0x9049EA68, 0x904B33F4: 0x9049EB6C,
    0x904B34C4: 0x9049EC3C, 0x904B3568: 0x9049ECE0, 0x904B35E8: 0x9049ED60,
    0x904B364C: 0x9049EDC4, 0x904B3AD4: 0x9049F24C,
    # -0xb974  (5)  900c39e8..900c4220
    0x900C39E8: 0x900B8074, 0x900C3D58: 0x900B83E4, 0x900C40F4: 0x900B8780,
    0x900C41C8: 0x900B8854, 0x900C4220: 0x900B88AC,
    # -0xb9e8  (2)  900c5868..900c5fa4
    0x900C5868: 0x900B9E80, 0x900C5FA4: 0x900BA5BC,
    # -0x153e0  (1)  904f0440..904f0440
    0x904F0440: 0x904DB060,
    # -0x14738  (1)  9045b374..9045b374
    0x9045B374: 0x90446C3C,
    # -0xc720  (1)  9011e464..9011e464
    0x9011E464: 0x90111D44,
    # -0xbf8c  (1)  90114694..90114694
    0x90114694: 0x90108708,
}


# ------------------------------------------------------------------ decode --
def h16(buf: bytes, va: int) -> int:
    o = va - BASE
    return buf[o] | (buf[o + 1] << 8)


def rd32(buf: bytes, va: int) -> int:
    o = va - BASE
    return struct.unpack_from("<I", buf, o)[0]


def wr32(buf: bytearray, va: int, val: int) -> None:
    struct.pack_into("<I", buf, va - BASE, val & 0xFFFFFFFF)


def literal_slot(va: int, op: int) -> int:
    """lrw/jsri slot address for a CK610 ABI-v1 PC-relative literal load."""
    return ((va + 2) & ~3) + 4 * (op & 0xFF)


def is_lrw(op: int) -> bool:
    return (op & 0xF000) == 0x7000


def scan_code(buf: bytes, lo: int, hi: int):
    """Yield (pc, slot) for every lrw/jsri in [lo, hi), skipping literal pools.

    Decoding every 2-byte offset blindly is not safe here: a literal pool word
    such as 0x900c3800 = 0x900c3518 decodes as a plausible lrw whose computed
    slot lands in the middle of real instructions, and rewriting that slot
    would corrupt code.  So track the furthest slot any lrw has referenced and,
    after an unconditional terminator (jmp r15 / br), jump over the pool
    instead of walking into it.
    """
    va = lo
    pool_end = lo
    while va < hi:
        op = buf[va - BASE] | (buf[va - BASE + 1] << 8)
        if is_lrw(op):
            slot = literal_slot(va, op)
            if slot < hi:
                pool_end = max(pool_end, slot + 4)
            yield va, slot
        elif op == 0xCF00 or (op & 0xF800) == 0xF000:   # jmp r15 | br
            nxt = (va + 2 + 3) & ~3
            if pool_end > nxt:
                va = pool_end
                continue
        va += 2


def in_any(va: int, spans) -> bool:
    return any(lo <= va < hi for lo, hi in spans)


# ------------------------------------------------------------------- build --
def main() -> None:
    ap = argparse.ArgumentParser()
    here = Path(__file__).resolve().parent
    ap.add_argument("--working", type=Path, default=here / "dump_all.bin")
    ap.add_argument("--fixed", type=Path, default=here / "dump_all_fixed_iptv_di.bin")
    ap.add_argument("--output", type=Path,
                    default=here / "dump_all_fixed_iptv_di_r850_update_v22.bin")
    ap.add_argument("--dry-run", action="store_true",
                    help="analyse and report, write nothing")
    args = ap.parse_args()
    if not args.dry_run and args.output.exists():
        raise SystemExit(f"refusing to overwrite {args.output}")

    work_img = args.working.read_bytes()
    fixed_img = args.fixed.read_bytes()
    if len(work_img) != FLASH_SIZE or len(fixed_img) != FLASH_SIZE:
        raise RuntimeError("unexpected firmware size")
    we = table_entries(work_img)
    fe = table_entries(fixed_img)
    work = extract_ecos(work_img, entry(we, "KERNEL"))
    fixed = bytearray(extract_ecos(fixed_img, entry(fe, "KERNEL")))
    if len(fixed) != FIXED_BSS_START - BASE:
        raise RuntimeError("fixed image end does not match __bss_start")
    if rd32(fixed, HEAP_BASE_SLOT) != HEAP_BASE_OLD:
        raise RuntimeError("heap base literal is not where it is expected")
    if rd32(fixed, TABLE_BASE_SLOT) != FIXED_TABLE:
        raise RuntimeError("frontend table literal is not where it is expected")
    if rd32(fixed, TABLE_SIZE_SLOT) != TABLE_RECORDS * REC:
        raise RuntimeError("frontend table length literal is unexpected")
    if TABLE_RECORDS * REC > STACK_BUF_LIMIT:
        raise RuntimeError("table would overflow the caller's stack buffer")

    # -- lay the private area out ------------------------------------------
    cur = PRIV_BASE
    placed = []
    for name, lo, hi in SEGMENTS:
        if lo & 3 or hi & 3:
            raise RuntimeError(f"segment {name} is not word aligned")
        cur = (cur + 15) & ~15
        placed.append({"name": name, "lo": lo, "hi": hi, "dst": cur})
        cur += hi - lo
    table_dst = (cur + 15) & ~15
    cur = table_dst + TABLE_RECORDS * REC

    remap_keys = sorted(REMAP)
    interior = []

    def map_addr(v: int):
        for s in placed:
            if s["lo"] <= v < s["hi"]:
                return s["dst"] + (v - s["lo"])
        if v in REMAP:
            return REMAP[v]
        # A reference into the middle of an already-matched function: apply
        # that function's delta.  bisect guarantees no other matched entry
        # lies between the key and v, so this cannot silently skip a function.
        i = bisect.bisect_right(remap_keys, v) - 1
        if i >= 0:
            k = remap_keys[i]
            if 0 < v - k < REMAP_SPAN:
                interior.append((v, k))
                return REMAP[k] + (v - k)
        return None

    def needs_mapping(v: int) -> bool:
        return BASE <= v < WORK_BSS_END

    # -- pass 1: find work-BSS references so a private mirror can be sized --
    #
    # Scan word-wise rather than by decoding lrw instructions.  Decoding is
    # unreliable in both directions here: sweeping every 2-byte offset makes
    # literal-pool words decode as plausible lrw's whose computed slots land
    # inside real instructions, while skipping pools after a terminator walks
    # over genuine code because a loop back-edge looks exactly like a function
    # end.  Measured on this hull the word-wise set is 1186 pointers, of which
    # 1099 are also lrw-referenced; the other 87 are vtables and pool words
    # that no single lrw names -- and pool-skipping missed 625 real pointers.
    bss_refs = set()
    for s in placed:
        for va in range(s["lo"], s["hi"], 4):
            v = rd32(work, va)
            if needs_mapping(v) and map_addr(v) is None and v >= WORK_BSS_START:
                bss_refs.add(v)

    # The driver's zero-initialized state sits above the working image's end,
    # so it is not carried by the rom1fs payload.  Mirror only the clusters
    # that are actually referenced -- the min..max hull would be ~490 KB of
    # dead weight and would push the image past the size v15..v18 proved
    # loadable.  Each cluster gets a tail margin because a literal points at
    # an object's base and the code indexes forward from it.
    if bss_refs:
        clusters = []
        for v in sorted(bss_refs):
            if clusters and v - clusters[-1][1] <= 0x800:
                clusters[-1][1] = v
            else:
                clusters.append([v, v])
        for i, (blo, bhi) in enumerate(clusters):
            blo &= ~15
            bhi = (bhi + BSS_TAIL + 15) & ~15
            cur = (cur + 15) & ~15
            placed.append({"name": "bss.%d" % i, "lo": blo, "hi": bhi, "dst": cur})
            cur += bhi - blo

    heap_base = (cur + 0xFFF) & ~0xFFF
    need = heap_base - BASE
    if need > len(fixed):
        fixed.extend(b"\0" * (need - len(fixed)))

    # -- copy the segments --------------------------------------------------
    for s in placed:
        if s["name"].startswith("bss"):
            continue                      # stays zero-filled
        d = s["dst"] - BASE
        fixed[d:d + s["hi"] - s["lo"]] = work[s["lo"] - BASE:s["hi"] - BASE]
        if (s["dst"] - s["lo"]) & 3:
            raise RuntimeError(f"{s['name']} delta is not a multiple of 4")

    # -- pass 2: rewrite every pointer word inside the copied bytes ---------
    patched = 0
    fatal = []
    dead = []
    rewritten = set()
    for s in placed:
        if s["name"].startswith("bss"):
            continue
        delta = s["dst"] - s["lo"]
        for va in range(s["lo"], s["hi"], 4):
            v = rd32(work, va)
            if not needs_mapping(v):
                continue
            nv = map_addr(v)
            if nv is None:
                (fatal if in_any(va, REACHABLE) else dead).append((va, v))
            else:
                wr32(fixed, va + delta, nv)
                rewritten.add(va)
                patched += 1

    # -- build the 4-record frontend table ----------------------------------
    def rec(buf: bytes, tab: int, i: int) -> bytearray:
        return bytearray(buf[tab - BASE + i * REC:tab - BASE + (i + 1) * REC])

    def relocate_rec(r: bytearray) -> bytearray:
        for off in range(0, REC, 4):
            v = struct.unpack_from("<I", r, off)[0]
            if needs_mapping(v):
                nv = map_addr(v)
                if nv is None:
                    raise RuntimeError(f"frontend record word {v:08x} unresolved")
                struct.pack_into("<I", r, off, nv)
        return r

    # Exactly TABLE_RECORDS records, R850/R836 first in each demod group so it
    # is probed before the fallback.  The MXL608 records fixed shipped at
    # index 0 and 2 are displaced -- there is no room to append.
    new_table = b"".join((
        relocate_rec(rec(work, WORK_TABLE, 1)),   # demod 0, R850 i2c 74/34/f8/38
        rec(fixed, FIXED_TABLE, 1),               # demod 0, Si2141 0xc0/0xc2
        relocate_rec(rec(work, WORK_TABLE, 4)),   # demod 1, R850 i2c 74/34/f8/38
        rec(fixed, FIXED_TABLE, 3),               # demod 1, Si2141 0xc0/0xc2
    ))
    if len(new_table) != TABLE_RECORDS * REC:
        raise RuntimeError("frontend table is the wrong size")
    if len(new_table) > STACK_BUF_LIMIT:
        raise RuntimeError("frontend table overflows the caller's stack buffer")
    fixed[table_dst - BASE:table_dst - BASE + len(new_table)] = new_table

    # -- the two words of the fixed kernel we are allowed to touch ----------
    wr32(fixed, HEAP_BASE_SLOT, heap_base)
    wr32(fixed, TABLE_BASE_SLOT, table_dst)

    # -- audit: no PC-relative branch may leave its segment ----------------
    #
    # br/bt/bf/bsr are the only PC-relative forms in this ISA, and a segment
    # moves by a single delta, so every displacement inside it stays valid.
    # The one way that breaks is a branch that leaves the segment.  Decoding
    # data as a branch can only add spurious entries, never hide a real one,
    # so an empty result is a proof and a non-empty one needs inspection.
    escapes = []
    for s in placed:
        if not s["name"].startswith("code"):
            continue
        for va in range(s["lo"], s["hi"], 2):
            op = h16(work, va)
            if (op & 0xE000) != 0xE000:
                continue
            d = op & 0x7FF
            if d & 0x400:
                d -= 0x800
            t = va + 2 + 2 * d
            if not (s["lo"] <= t < s["hi"]):
                escapes.append((s["name"], va, t))

    # -- report -------------------------------------------------------------
    print("=" * 72)
    print("private area %08x .. %08x  (%d bytes)" % (PRIV_BASE, cur, cur - PRIV_BASE))
    for s in placed:
        print("  %-10s %08x..%08x -> %08x  %6d  delta %+#x"
              % (s["name"], s["lo"], s["hi"], s["dst"], s["hi"] - s["lo"],
                 s["dst"] - s["lo"]))
    print("  %-10s %08x                    %6d"
          % ("frontend", table_dst, TABLE_RECORDS * REC))
    print("heap base   %08x -> %08x   (heap shrinks by %d bytes)"
          % (HEAP_BASE_OLD, heap_base, heap_base - HEAP_BASE_OLD))
    print("ecos image  %d -> %d bytes" % (FIXED_BSS_START - BASE, len(fixed)))
    print("pointer words rewritten: %d" % patched)
    print("unresolved in reachable chunks : %d" % len(fatal))
    for va, v in fatal[:40]:
        print("    %08x -> %08x" % (va, v))
    print("unresolved, left as-is         : %d" % len(dead))
    for va, v in dead[:40]:
        print("    %08x -> %08x" % (va, v))
    if set(dead) != set(KNOWN_UNRESOLVED):
        for va, v in sorted(set(dead) - set(KNOWN_UNRESOLVED)):
            print("    UNEXPECTED %08x -> %08x" % (va, v))
        raise SystemExit("FATAL: unresolved words outside the known exceptions")
    print("frontend table @ %08x" % table_dst)
    for i in range(TABLE_RECORDS):
        r = new_table[i * REC:(i + 1) * REC]
        ws = struct.unpack("<9I", r)
        print("    [%d] demod %d attach %08x i2c %08x if %5d  %s"
              % (i, ws[0], ws[1], ws[2], ws[5],
                 "R850/R836" if ws[2] == 0x38F83474 else "fixed"))
    print("interior refs into matched fns : %d" % len(interior))
    print("branches leaving their segment : %d" % len(escapes))
    for n, va, t in escapes[:20]:
        print("    %s: %08x -> %08x" % (n, va, t))
    if escapes:
        raise SystemExit("FATAL: a PC-relative branch leaves its segment")
    if fatal:
        raise SystemExit("FATAL: unresolved references inside reachable code")

    if args.dry_run:
        print("dry run: nothing written")
        return
    candidate = repack(fixed_img, bytes(fixed), fe)
    args.output.write_bytes(candidate)
    k = entry(fe, "KERNEL")
    print("=" * 72)
    print("candidate:", args.output)
    print("sha256:", hashlib.sha256(candidate).hexdigest())
    print("KERNEL used %d / %d bytes (%d free)"
          % (k["used_size"], k["part_size"], k["part_size"] - k["used_size"]))
    print("WARNING: static candidate. Decompressing is not evidence that it")
    print("         works. Flash only with UART/programmer recovery ready.")


if __name__ == "__main__":
    main()
