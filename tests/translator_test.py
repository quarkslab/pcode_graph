from pathlib import Path
import struct

import pypcode
from pytest import mark
import pytest
from pcode_graph.pcode import dump_operation
from pcode_graph.translator import ChunkOps, LiftStats, Translator
from tests.fixtures import x86_64, outdir, ArchContext, arm64, arm32


def test_assembling_x86(outdir: Path, x86_64: ArchContext):
    code = x86_64.assembler.assemble(
        """
mov    eax,esi
imul   eax,edi
xor    ecx,ecx
test   edi,edi
cmovg  ecx,esi
sub    eax,ecx
ret
""",
        0,
    )

    ops = x86_64.translator.translate(code, 0)
    with open(outdir / "input.pcode", "w") as f:
        for o in ops:
            f.write(f"{dump_operation(o)}\n")


def imark_addresses(chunks: list[ChunkOps]) -> list[int]:    
    return [
        input.offset
        for chunk in chunks
        for op in chunk.operations
        if op.opcode == pypcode.OpCode.IMARK
        for input in op.inputs
    ]


X86_64_PUSH_RBP = b"\x55"
X86_64_MOV_RBP_RSP = b"\x48\x89\xe5"
X86_64_MOV_EAX_1 = b"\xb8\x01\x00\x00\x00"
X86_64_RET = b"\xc3"
X86_64_GARBAGE = b"\xff\xff"
X86_64_NOP = b"\x90"

X86_64_FUNCTION = X86_64_PUSH_RBP + X86_64_MOV_RBP_RSP + X86_64_MOV_EAX_1 + X86_64_RET


@mark.parametrize("window", [2, 3, 7, 10, 16, 4096])
def test_window_smaller_than_code(x86_64: ArchContext, window: int):

    base = 0x400000
    code = X86_64_FUNCTION * 5
    expected_addresses = [
        base + i * len(X86_64_FUNCTION) + delta for i in range(5) for delta in (0, 1, 4, 9)
    ]

    st = LiftStats()
    chunks = list(
        x86_64.translator.iter_operations(code, base, window=window, stats=st)
    )

    assert imark_addresses(chunks) == expected_addresses
    assert sum(c.num_instructions for c in chunks) == 20
    assert st.num_instructions == 20
    assert st.lifted_bytes == len(code)
    assert st.coverage == 1.0
    assert st.skipped_bytes == st.truncated_bytes == 0
    assert st.resyncs == 0

    assert chunks[0].address == base
    assert [c.address for c in chunks] == sorted({c.address for c in chunks})

    if window < len(code):
        assert st.translate_calls > 1


def test_window_boundary_does_not_split_an_instruction(x86_64: ArchContext):

    base = 0x1000
    code = X86_64_PUSH_RBP + X86_64_MOV_EAX_1 + X86_64_RET  # window=3 cuts the MOV
    st = LiftStats()
    chunks = list(x86_64.translator.iter_operations(code, base, window=3, stats=st))

    assert imark_addresses(chunks) == [base, base + 1, base + 6]
    assert st.lifted_bytes == len(code)
    assert st.truncated_bytes == 0


def test_stats(outdir: Path, x86_64: ArchContext):

    code = (X86_64_PUSH_RBP + X86_64_MOV_RBP_RSP + X86_64_MOV_EAX_1 + X86_64_RET) * 200
    st = LiftStats()
    chunks = list(
        x86_64.translator.iter_operations(code, 0x400000, window=64, stats=st)
    )

    assert st.lifted_bytes == len(code)
    assert st.num_instructions == 800
    assert st.skipped_bytes == 0 and st.truncated_bytes == 0


def test_garbage_management(outdir: Path, x86_64: ArchContext):

    prefix = X86_64_PUSH_RBP + X86_64_MOV_RBP_RSP
    suffix = X86_64_MOV_EAX_1 + X86_64_RET
    code = prefix + X86_64_GARBAGE + suffix
    st = LiftStats()

    chunks = list(
        x86_64.translator.iter_operations(code, 0x1000, window=4096, stats=st)
    )
    num_instructions = sum(c.num_instructions for c in chunks)
    assert num_instructions == 4
    assert st.lifted_bytes + st.skipped_bytes + st.truncated_bytes == len(code)


def test_truncated_instruction(outdir: Path, x86_64: ArchContext):

    code = X86_64_PUSH_RBP + b"\xb8\x01\x00"  # two missing bytes
    st = LiftStats()
    chunks = list(x86_64.translator.iter_operations(code, 0x2000, stats=st))
    num_instructions = sum(c.num_instructions for c in chunks)

    assert num_instructions == 1
    assert st.truncated_bytes == 3
    assert st.lifted_bytes == 1


def test_all_invalid(outdir: Path, x86_64: ArchContext):
    code = X86_64_GARBAGE * 500
    st = LiftStats()
    chunks = list(x86_64.translator.iter_operations(code, 0x3000, window=128, stats=st))
    assert len(chunks) == 0
    assert st.lifted_bytes == 0
    assert st.skipped_bytes + st.truncated_bytes == len(code)
    assert st.coverage == 0.0


A64_STP = b"\xfd\x7b\xbf\xa9"  # stp x29, x30, [sp, #-0x10]!
A64_MOV_X0_1 = b"\x20\x00\x80\xd2"  # mov x0, #1
A64_ADD_X0_1 = b"\x00\x04\x00\x91"  # add x0, x0, #1
A64_NOP = b"\x1f\x20\x03\xd5"
A64_RET = b"\xc0\x03\x5f\xd6"
A64_GARBAGE = b"\xff\xff\xff\xff"  # "Unable to resolve constructor" -> BadDataError


def test_arm64_resync_and_truncation(arm64: ArchContext):
    """AArch64 : resynchronisation par pas de 4, et section coupée en plein vol."""

    base = 0x8000
    code = (
        A64_STP
        + A64_MOV_X0_1
        + A64_GARBAGE
        + A64_ADD_X0_1
        + A64_RET
        + A64_STP[:2]  # truncated section
    )
    assert len(code) == 22

    st = LiftStats()
    chunks = list(arm64.translator.iter_operations(code, base, stats=st))

    assert imark_addresses(chunks) == [base, base + 4, base + 12, base + 16]
    assert sum(c.num_instructions for c in chunks) == 4
    assert all(addr % 4 == 0 for addr in imark_addresses(chunks))

    assert st.lifted_bytes == 16
    assert st.skipped_bytes == 4
    assert st.resyncs == 1
    assert st.truncated_bytes == 2

    # Comptabilité complète : chaque octet est lifté, sauté ou tronqué une fois.
    assert st.lifted_bytes + st.skipped_bytes + st.truncated_bytes == st.total_bytes
    assert st.coverage == pytest.approx(16 / 22)


@mark.parametrize("window", [4, 8, 12, 4096])
def test_arm64_window_smaller_than_code(arm64: ArchContext, window: int):
    base = 0x8000
    code = (A64_STP + A64_MOV_X0_1 + A64_ADD_X0_1 + A64_NOP + A64_RET) * 4

    st = LiftStats()
    chunks = list(
        arm64.translator.iter_operations(code, base, window=window, stats=st)
    )

    assert imark_addresses(chunks) == [base + 4 * i for i in range(len(code) // 4)]
    assert st.lifted_bytes == len(code)
    assert st.skipped_bytes == st.truncated_bytes == 0
    assert st.coverage == 1.0


# Inline data in code (e.g. an ARM literal pool after an unconditional branch):
# one word is not a valid instruction, the other decodes by chance as `andeq`.
ARM32_BASE = 0x1000
ARM32_CODE_WITH_DATA = struct.pack(
    "<5I",
    0xE3A00001,  # 0x1000  mov r0, #1
    0xEA000001,  # 0x1004  b   0x1010, over the literal pool
    0x0001C399,  # 0x1008  .word: not a valid instruction
    0x00020743,  # 0x100c  .word: decodes as andeq r0, r2, r3, asr #14
    0xE12FFF1E,  # 0x1010  bx  lr
)
ARM32_CODE_ADDRESSES = [ARM32_BASE, ARM32_BASE + 4, ARM32_BASE + 16]
# As given by the `$d` and `$a` mapping symbols of an ELF binary
ARM32_DATA_RANGES = [(ARM32_BASE + 8, ARM32_BASE + 16)]


def test_disassemble_covers_code_after_data(arm32: ArchContext):
    instructions = arm32.translator.disassemble(
        ARM32_CODE_WITH_DATA, ARM32_BASE, excluded=ARM32_DATA_RANGES
    )
    assert [i.address for i in instructions] == ARM32_CODE_ADDRESSES


def test_translate_skips_data(arm32: ArchContext):
    st = LiftStats()
    chunks = arm32.translator.iter_operations(
        ARM32_CODE_WITH_DATA, ARM32_BASE, stats=st, excluded=ARM32_DATA_RANGES
    )
    ops = [op for chunk in chunks for op in chunk.operations]
    lifted = [op.inputs[0].offset for op in ops if op.opcode == pypcode.OpCode.IMARK]
    assert lifted == ARM32_CODE_ADDRESSES
    assert st.excluded_bytes == 8
    assert st.coverage == 1.0


def test_translate_keeps_decodable_code_after_branch(arm32: ArchContext):
    """Code only reachable indirectly (e.g. switch cases) must not be skipped."""

    code = struct.pack(
        "<5I",
        0xE3A00001,  # mov r0, #1
        0xEA000001,  # b   0x1010
        0xE3A00002,  # mov r0, #2
        0xE3A00003,  # mov r0, #3
        0xE12FFF1E,  # bx  lr
    )
    ops = arm32.translator.translate(code, ARM32_BASE)
    lifted = [op.inputs[0].offset for op in ops if op.opcode == pypcode.OpCode.IMARK]
    assert lifted == [ARM32_BASE + 4 * i for i in range(5)]


def test_translate_keeps_conditional_return_fallthrough(arm32: ArchContext):
    code = struct.pack(
        "<3I",
        0x012FFF1E,  # bxeq lr
        0x0001C399,  # .word: not a valid instruction
        0xE12FFF1E,  # bx   lr
    )
    ops = arm32.translator.translate(code, ARM32_BASE)
    lifted = [op.inputs[0].offset for op in ops if op.opcode == pypcode.OpCode.IMARK]
    assert lifted == [ARM32_BASE, ARM32_BASE + 8]
