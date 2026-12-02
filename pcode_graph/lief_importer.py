from bisect import bisect_right
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from operator import itemgetter
import re
from loguru import logger
from pypcode import OpCode
from pcode_graph.arch import Arch
import lief
from pcode_graph.translator import (
    AddressRange,
    ChunkOps,
    ExcludedRanges,
    Translator,
)

lief.disable_leak_warning()


#: ARM/AArch64 ELF mapping symbols: $a (A32 code), $x (A64 code), $t (Thumb
#: code) and $d (data), optionally suffixed by ".<anything>".
MAPPING_SYMBOL = re.compile(r"^\$([adtx])(\..*)?$")
#: Only A32 and A64 code is lifted, Thumb code is excluded like data.
LIFTED_MAPPING_KINDS = {"a", "x"}
#: ELF machines whose mapping symbols are read. RISC-V also uses ``$x`` and
#: ``$d`` mapping symbols, with other semantics.
MAPPING_SYMBOL_MACHINES = {lief.ELF.ARCH.ARM, lief.ELF.ARCH.AARCH64}


@dataclass
class ChunkCode:
    address: int
    content: bytes
    #: Address ranges not to lift, see ``Translator.iter_operations``.
    excluded: ExcludedRanges = ()


@dataclass(kw_only=True)
class FunctionCode(ChunkCode):
    name: str


@dataclass
class FunctionOps(ChunkOps):
    function_name: str


def try_parse_binary(binary_path: Path) -> lief.Binary | None:
    """Parses the given file, or returns None if LIEF does not recognize its format."""

    assert binary_path.is_file(), f"{binary_path} is not a file"
    logger.debug(f"Parse {binary_path}")
    binary = lief.parse(binary_path.as_posix())
    return binary if isinstance(binary, lief.Binary) else None


def parse_binary(binary_path: Path) -> lief.Binary:
    binary = try_parse_binary(binary_path)
    assert binary is not None, f"{binary_path} is not a supported binary"
    return binary


def get_architecture(binary: Path | lief.Binary) -> Arch:
    """Guesses the architecture of given binary."""

    if isinstance(binary, Path):
        binary = parse_binary(binary)

    # ELF
    if isinstance(binary, lief.ELF.Binary):

        match binary.header.machine_type:
            case lief.ELF.ARCH.ARM:
                arch = Arch.arm_32
            case lief.ELF.ARCH.AARCH64:
                arch = Arch.arm_64
            case lief.ELF.ARCH.X86_64:
                arch = Arch.x86_64
            case lief.ELF.ARCH.I386:
                arch = Arch.x86_32
            case lief.ELF.ARCH.MIPS:
                if binary.header.identity_data != lief.ELF.Header.ELF_DATA.MSB:
                    raise ValueError("Unsupported edianness")
                if binary.header.identity_class == lief.ELF.Header.CLASS.ELF64:
                    arch = Arch.mips_64
                else:
                    flags = set(binary.header.flags_list)
                    _P = lief.ELF.PROCESSOR_FLAGS
                    if _P.MIPS_ABI2 in flags or bool(
                        flags
                        & {
                            _P.MIPS_ARCH_3, _P.MIPS_ARCH_4, _P.MIPS_ARCH_5, _P.MIPS_ARCH_64, _P.MIPS_ARCH_64R2, _P.MIPS_ARCH_64R6, # type: ignore  # fmt: skip
                        }
                    ):
                        arch = Arch.mips_64
                    else:
                        arch = Arch.mips_32
            case _ as v:
                raise ValueError(f"Unsupported CPU type {v}")

    # Mach-O
    elif isinstance(binary, lief.MachO.FatBinary):
        arch = None
        for sub_binary in binary:
            match sub_binary.header.cpu_type:
                case lief.MachO.Header.CPU_TYPE.ARM64:
                    arch = Arch.arm_64
                case lief.MachO.Header.CPU_TYPE.X86_64:
                    arch = Arch.x86_64
                case _:
                    continue
            break
        else:
            raise ValueError(f"No sub binary found with supported architecture")

    elif isinstance(binary, lief.MachO.Binary):
        match binary.header.cpu_type:
            case lief.MachO.Header.CPU_TYPE.ARM64:
                arch = Arch.arm_64
            case lief.MachO.Header.CPU_TYPE.X86_64:
                arch = Arch.x86_64
            case _ as v:
                raise ValueError(f"Unsupported CPU type {v}")

    # PE
    elif isinstance(binary, lief.PE.Binary):
        match binary.header.machine:
            case lief.PE.Header.MACHINE_TYPES.ARM64:
                arch = Arch.arm_64
            case lief.PE.Header.MACHINE_TYPES.AMD64:
                arch = Arch.x86_64
            case _ as v:
                raise ValueError(f"Unsupported CPU type {v}")

    else:
        raise ValueError("Unsupported binary format")

    return arch


def _is_relocatable(binary: lief.Binary) -> bool:
    return (
        isinstance(binary, lief.ELF.Binary)
        and binary.header.file_type == lief.ELF.Header.FILE_TYPE.REL
    )


def _symbol_address(
    symbol: lief.ELF.Symbol,
    section: lief.ELF.Section,
    relocatable: bool,
) -> int:
    """In relocatable objects, symbol values are offsets in their section,
    whereas in executables and shared libraries they are virtual addresses."""

    return section.virtual_address + symbol.value if relocatable else symbol.value


def read_excluded_ranges(binary: lief.Binary) -> dict[int, list[AddressRange]]:
    """Reads ARM/AArch64 ELF mapping symbols and returns (by section
    index) the sorted disjoint address ranges containing data or Thumb code
    (which must not be lifted.)
    """

    if (
        not isinstance(binary, lief.ELF.Binary)
        or binary.header.machine_type not in MAPPING_SYMBOL_MACHINES
    ):
        return {}

    relocatable = _is_relocatable(binary)
    sections = list(binary.sections)
    markers: dict[int, list[tuple[int, bool]]] = defaultdict(list)

    for symbol in binary.symtab_symbols:
        match = MAPPING_SYMBOL.match(symbol.name)
        if match is None or not 0 < symbol.shndx < len(sections):
            continue
        address = _symbol_address(symbol, sections[symbol.shndx], relocatable)
        markers[symbol.shndx].append((address, match[1] in LIFTED_MAPPING_KINDS))

    if not markers:
        logger.warning("No mapping symbols found, inline data will be lifted")

    excluded: dict[int, list[AddressRange]] = {}
    for section_index, section_markers in markers.items():
        section = sections[section_index]
        ranges: list[AddressRange] = []
        data_start: int | None = None
        # The section end closes the last range
        section_end = (section.virtual_address + section.size, True)
        for address, is_code in sorted(section_markers) + [section_end]:
            if is_code and data_start is not None:
                if address > data_start:
                    ranges.append((data_start, address))
                data_start = None
            elif not is_code and data_start is None:
                data_start = address
        excluded[section_index] = ranges

    return excluded


def iter_valid_ranges(
    ranges: ExcludedRanges,
    start_address: int,
    end_address: int,
) -> list[AddressRange]:

    clipped: list[AddressRange] = []
    # First range ending after start_address
    index = bisect_right(ranges, start_address, key=itemgetter(1))
    while index < len(ranges) and ranges[index][0] < end_address:
        start, end = ranges[index]
        clipped.append((max(start, start_address), min(end, end_address)))
        index += 1
    return clipped


def iter_code_sections(
    binary: Path | lief.Binary, exclude_arm_data: bool
) -> Iterator[ChunkCode]:
    """Yields executable sections. With ``exclude_arm_data``, data and Thumb
    code ranges given by ARM mapping symbols are excluded from lifting."""

    if isinstance(binary, Path):
        binary = parse_binary(binary)

    if binary.format == lief.Binary.FORMATS.MACHO:
        flags = {
            lief.MachO.Section.FLAGS.PURE_INSTRUCTIONS,  # type: ignore
            lief.MachO.Section.FLAGS.SOME_INSTRUCTIONS,  # type: ignore
        }
        for section in binary.sections:
            if flags.intersection(section.flags_list):  # type: ignore
                yield ChunkCode(section.virtual_address, section.content.tobytes())

    elif binary.format == lief.Binary.FORMATS.PE:
        for section in binary.sections:
            if section.has_characteristic(  # type: ignore
                lief.PE.Section.CHARACTERISTICS.CNT_CODE
            ) and section.has_characteristic(  # type: ignore
                lief.PE.Section.CHARACTERISTICS.MEM_EXECUTE
            ):
                yield ChunkCode(section.virtual_address, section.content.tobytes())

    elif binary.format == lief.Binary.FORMATS.ELF:
        excluded = read_excluded_ranges(binary) if exclude_arm_data else {}
        for index, section in enumerate(binary.sections):
            if section.has(lief.ELF.Section.FLAGS.EXECINSTR):  # type: ignore
                yield ChunkCode(
                    section.virtual_address,
                    section.content.tobytes(),
                    excluded.get(index, ()),
                )


def get_function(
    binary: Path | lief.Binary, name: str, exclude_arm_data: bool
) -> FunctionCode:

    if isinstance(binary, Path):
        binary = parse_binary(binary)

    for f in iter_functions(binary, exclude_arm_data):
        if f.name == name:
            return f

    raise LookupError(f"Function {name} not found in {binary}")


def iter_functions(
    binary: Path | lief.Binary, exclude_arm_data: bool
) -> Iterator[FunctionCode]:
    """Yields functions from the ELF symbol table. With ``exclude_arm_data``,
    data and Thumb code ranges given by ARM mapping symbols are excluded from
    lifting. ARM Thumb functions are always skipped."""

    if isinstance(binary, Path):
        binary = parse_binary(binary)

    cache: dict[int, tuple[bytes, int]] = {}
    sym: lief.ELF.Symbol

    relocatable = _is_relocatable(binary)
    excluded = read_excluded_ranges(binary) if exclude_arm_data else {}
    is_arm32 = binary.header.machine_type == lief.ELF.ARCH.ARM  # type: ignore
    sections = list(binary.sections)
    thumb_functions: list[str] = []

    for sym in binary.symtab_symbols:  # type: ignore
        if sym.type != lief.ELF.Symbol.TYPE.FUNC or sym.size == 0:
            continue
        # Sections are identified by index, as names may be duplicated
        section_index = sym.shndx
        if not 0 < section_index < len(sections):
            continue
        if is_arm32 and sym.value & 1:
            thumb_functions.append(sym.name)
            continue

        section = sections[section_index]
        if section_index not in cache:
            cache[section_index] = (bytes(section.content), section.virtual_address)

        section_content, section_address = cache[section_index]
        address = _symbol_address(sym, section, relocatable)
        offset = address - section_address
        if offset < 0 or offset + sym.size > len(section_content):
            logger.warning(f"Skip function {sym.name}: out of section {section.name}")
            continue

        assert isinstance(sym.name, str)
        yield FunctionCode(
            address,
            section_content[offset : offset + sym.size],
            iter_valid_ranges(excluded.get(section_index, ()), address, address + sym.size),
            name=sym.name,
        )

    if thumb_functions:
        logger.warning(
            f"Skip {len(thumb_functions)} Thumb functions, Thumb code is not supported"
        )
        logger.debug(f"Skipped Thumb functions: {', '.join(thumb_functions)}")


def lookup_chunk(
    binary: Path | lief.Binary,
    start_address: int,
    end_address: int,
    exclude_arm_data: bool,
) -> ChunkCode:
    """Returns the code at given address from the given binary.

    Args:
        binary (Path | lief.Binary): Binary to read.
        start_address (int): Address of the first instruction to return.
        end_address (int): Address of the first instruction after the returned chunk.
        exclude_arm_data (bool): Exclude ranges given by ARM mapping symbols.

    Returns:
        ChunkCode: A piece of binary code, with the ranges not to lift.
    """

    for section in iter_code_sections(binary, exclude_arm_data):
        if (
            section.address <= start_address
            and section.address + len(section.content) >= end_address
        ):
            offset = start_address - section.address
            size = end_address - start_address
            return ChunkCode(
                start_address,
                section.content[offset : offset + size],
                iter_valid_ranges(section.excluded, start_address, end_address),
            )

    raise LookupError("Cannot find a section containing given range")


def collect_functions(
    binary: Path | lief.Binary,
    translator: Translator,
    exclude_arm_data: bool,
) -> Iterator[FunctionOps]:

    logger.debug(f"Extract functions")

    for function in iter_functions(binary, exclude_arm_data):

        instructions = list(
            translator.disassemble(
                function.content, function.address, function.excluded
            )
        )
        operations = translator.translate(
            function.content, function.address, function.excluded
        )
        yield FunctionOps(
            len(instructions),
            function.address,
            operations,
            function.name,
        )


def collect_basic_blocks(
    binary: Path | lief.Binary,
    translator: Translator,
    min_instructions: int,
    max_instructions: int,
    exclude_arm_data: bool,
) -> Iterator[ChunkOps]:
    """Extracts the P-Code operations of basic blocks found in a binary, using LIEF library."""

    logger.debug(f"Extract basic blocks")

    # Extract P-Code operations of executable sections
    for section in iter_code_sections(binary, exclude_arm_data):

        # Slice into basic blocks
        num_instructions = 0
        operations = []
        bb_start_address = next_address = section.address  # Set on first instruction

        # First disassemble to translate into P-Code one instruction at a time,
        # in order to avoid consuming too much RAM.
        for instr in translator.disassemble(
            section.content, section.address, section.excluded
        ):

            if num_instructions == 0 or instr.address != next_address:
                # New basic block, or gap (excluded range or undecodable
                # bytes) dropping the unterminated one
                bb_start_address = instr.address
                num_instructions = 0
                operations = []
            next_address = instr.address + instr.length

            instr_offset = instr.address - section.address
            instr_code = section.content[instr_offset : instr_offset + instr.length]

            instr_ops = translator.translate(instr_code, instr.address)

            num_instructions += 1

            if num_instructions <= max_instructions:
                operations += instr_ops

            last_op = instr_ops[-1]
            if last_op.opcode not in {
                OpCode.BRANCH,
                OpCode.BRANCHIND,
                OpCode.CBRANCH,
                OpCode.RETURN,
            }:
                # Not at the end of a basic block
                continue

            if min_instructions <= num_instructions <= max_instructions:
                yield ChunkOps(num_instructions, bb_start_address, operations)

            num_instructions = 0


def collect_chunks(
    binary: Path | lief.Binary,
    translator: Translator,
    exclude_arm_data: bool,
) -> Iterator[ChunkOps]:
    """Extracts the P-Code operations of the sections found in a binary, using LIEF library."""

    for section in iter_code_sections(binary, exclude_arm_data):
        yield from translator.iter_operations(
            section.content, section.address, excluded=section.excluded
        )
