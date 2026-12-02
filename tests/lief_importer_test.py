import shutil
import subprocess
from pathlib import Path

import lief
import pytest

from pcode_graph.arch import Arch
from pcode_graph.lief_importer import (
    FunctionCode,
    iter_valid_ranges,
    collect_basic_blocks,
    iter_functions,
    parse_binary,
)
from pcode_graph.translator import Translator

SOURCE = """
int leaf(int value) { return value * 3 + 7; }
int main(int argc, char **argv) { return leaf(argc); }
"""


def compile_source(directory: Path, output_name: str, *options: str) -> Path:
    source_path = directory / "source.c"
    source_path.write_text(SOURCE)
    output_path = directory / output_name
    subprocess.run(["gcc", "-O0", *options, "-o", output_path, source_path], check=True)
    return output_path


def get_leaf(binary_path: Path) -> FunctionCode:
    return next(f for f in iter_functions(binary_path, True) if f.name == "leaf")


@pytest.mark.skipif(shutil.which("gcc") is None, reason="gcc not available")
@pytest.mark.parametrize("link_options", [["-pie"], ["-no-pie"]])
def test_iter_functions_executable(tmp_path: Path, link_options: list[str]):
    object_leaf = get_leaf(compile_source(tmp_path, "source.o", "-c"))
    executable_path = compile_source(tmp_path, "program", *link_options)
    executable_leaf = get_leaf(executable_path)

    symbol = parse_binary(executable_path).get_symbol("leaf")
    assert isinstance(symbol, lief.ELF.Symbol)
    assert executable_leaf.address == symbol.value
    # Leaf function code has no relocation: identical in object and executable
    assert len(executable_leaf.content) == symbol.size
    assert executable_leaf.content == object_leaf.content


# On ARMv6, large constants are loaded from a literal pool placed after the code
ARM_SOURCE = """
int literals(int value) { return value == 3 ? 0x12345678 : value * 0x1357913; }
__attribute__((target("thumb"))) int thumb_function(int value) { return value + 1; }
"""

requires_arm_gcc = pytest.mark.skipif(
    shutil.which("arm-linux-gnueabihf-gcc") is None,
    reason="arm-linux-gnueabihf-gcc not available",
)


def compile_arm_source(directory: Path, *options: str) -> Path:
    source_path = directory / "source.c"
    source_path.write_text(ARM_SOURCE)
    output_path = directory / "binary"
    subprocess.run(
        [
            "arm-linux-gnueabihf-gcc", "-O2", "-marm", "-march=armv6",
            "-mfloat-abi=softfp", "-nostdlib", *options, "-o", output_path, source_path,
        ],
        check=True,
    )  # fmt: skip
    return output_path


@requires_arm_gcc
@pytest.mark.parametrize("compile_options", [["-c"], ["-shared", "-fPIC"]])
def test_iter_functions_excludes_arm_data(tmp_path: Path, compile_options: list[str]):
    binary_path = compile_arm_source(tmp_path, *compile_options)

    functions = {f.name: f for f in iter_functions(binary_path, True)}
    function = functions["literals"]
    function_end = function.address + len(function.content)
    # Two 4-byte constants at the end of the function
    assert function.excluded == [(function_end - 8, function_end)]

    translator = Translator(Arch.arm_32)
    instructions = list(
        translator.disassemble(function.content, function.address, function.excluded)
    )
    assert instructions[-1].address + instructions[-1].length == function_end - 8


@requires_arm_gcc
def test_iter_functions_keeps_arm_data_when_disabled(tmp_path: Path):
    binary_path = compile_arm_source(tmp_path, "-c")
    functions = {f.name: f for f in iter_functions(binary_path, False)}
    assert functions["literals"].excluded == []


@requires_arm_gcc
def test_iter_functions_skips_thumb(tmp_path: Path):
    binary_path = compile_arm_source(tmp_path, "-c")
    functions = {f.name for f in iter_functions(binary_path, True)}
    assert functions == {"literals"}


def assemble_arm(directory: Path, assembly: str) -> Path:
    source_path = directory / "source.s"
    source_path.write_text(assembly)
    output_path = directory / "source.o"
    subprocess.run(
        ["arm-linux-gnueabihf-gcc", "-c", "-o", output_path, source_path], check=True
    )
    return output_path


# Two sections with the same name in a relocatable object, both at address 0:
# only `fb` has a literal pool.
DUPLICATE_SECTIONS_ASM = """
    .arm
    .section .text.dup,"axG",%progbits,ga,comdat
    .global fa
    .type fa,%function
fa:
    mov r0, #1
    mov r1, #2
    mov r2, #3
    bx lr
    .size fa, .-fa

    .section .text.dup,"axG",%progbits,gb,comdat
    .global fb
    .type fb,%function
fb:
    ldr r0, =0x12345678
    bx lr
    .ltorg
    .size fb, .-fb
"""


@requires_arm_gcc
def test_iter_functions_duplicate_section_names(tmp_path: Path):
    binary_path = assemble_arm(tmp_path, DUPLICATE_SECTIONS_ASM)
    functions = {f.name: f for f in iter_functions(binary_path, True)}
    assert functions["fa"].excluded == []
    assert functions["fb"].excluded == [(8, 12)]


# ARM code interrupted by Thumb code, which is excluded from lifting
ARM_THUMB_ARM_ASM = """
    .syntax unified
    .arm
    .text
    .global f
    .type f,%function
f:
    mov r0, #1
    mov r1, #2
    .thumb
    adds r0, r0, #1
    adds r0, r0, #1
    .arm
    mov r2, #3
    bx lr
    .size f, .-f
"""


@requires_arm_gcc
def test_collect_basic_blocks_splits_at_excluded_range(tmp_path: Path):
    binary_path = assemble_arm(tmp_path, ARM_THUMB_ARM_ASM)
    blocks = collect_basic_blocks(binary_path, Translator(Arch.arm_32), 1, 100, True)
    # The block before Thumb code is not terminated, so it is dropped
    assert [(b.address, b.num_instructions) for b in blocks] == [(12, 2)]


@pytest.mark.parametrize(
    "start, end, expected",
    [
        (0, 100, [(10, 20), (30, 40), (50, 60)]),
        (15, 55, [(15, 20), (30, 40), (50, 55)]),
        (20, 30, []),
        (40, 50, []),
        (35, 36, [(35, 36)]),
        (60, 100, []),
        (0, 10, []),
    ],
)
def test_clip_ranges(start: int, end: int, expected: list[tuple[int, int]]):
    assert iter_valid_ranges([(10, 20), (30, 40), (50, 60)], start, end) == expected
