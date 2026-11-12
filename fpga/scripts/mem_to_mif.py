"""Convert the exported SNN .mem files to Quartus MIFs without changing addresses.

Run from the repository root: py -3 fpga/scripts/mem_to_mif.py
Re-run after exporting new .mem files and before compiling in Quartus.
Use --check to verify that existing MIFs match the current memory files.
"""

import argparse
from pathlib import Path
import re


MEM_DIR = Path(__file__).resolve().parents[1] / "mem"
ROMS = (
    ("layer1_weights", 16, 200704),
    ("layer1_bias", 32, 256),
    ("layer2_weights", 16, 2560),
    ("layer2_bias", 32, 10),
)


def read_words(path: Path, width: int, depth: int) -> list[int]:
    words = []
    with path.open(encoding="ascii") as source:
        for line_number, line in enumerate(source, 1):
            word = line.strip()
            if not re.fullmatch(r"[0-9a-fA-F]+", word):
                raise ValueError(f"{path}:{line_number}: expected one hexadecimal word")
            value = int(word, 16)
            if value >= 1 << width:
                raise ValueError(f"{path}:{line_number}: value exceeds {width} bits")
            words.append(value)
    if len(words) != depth:
        raise ValueError(f"{path}: expected {depth} words, found {len(words)}")
    return words


def write_mif(path: Path, width: int, words: list[int]) -> None:
    with path.open("w", encoding="ascii", newline="\n") as dest:
        dest.write(
            f"WIDTH={width};\nDEPTH={len(words)};\n\n"
            "ADDRESS_RADIX=UNS;\nDATA_RADIX=HEX;\n\nCONTENT BEGIN\n"
        )
        for address, word in enumerate(words):
            dest.write(f"{address} : {word:0{width // 4}X};\n")
        dest.write("END;\n")


def check_mif(path: Path, width: int, words: list[int]) -> None:
    with path.open(encoding="ascii") as source:
        expected_header = (
            f"WIDTH={width};\n",
            f"DEPTH={len(words)};\n",
            "\n",
            "ADDRESS_RADIX=UNS;\n",
            "DATA_RADIX=HEX;\n",
            "\n",
            "CONTENT BEGIN\n",
        )
        for expected in expected_header:
            if source.readline() != expected:
                raise ValueError(f"{path}: invalid MIF header")
        for address, word in enumerate(words):
            entry = source.readline()
            match = re.fullmatch(r"(\d+) : ([0-9A-Fa-f]+);\n", entry)
            if not match or int(match[1]) != address or int(match[2], 16) != word:
                raise ValueError(f"{path}: mismatch at address {address}: {entry!r}")
        if source.readline() != "END;\n" or source.read():
            raise ValueError(f"{path}: invalid MIF ending")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="check existing MIFs without writing")
    args = parser.parse_args()
    # Validate all sources before generating any output.
    inputs = [
        (name, width, read_words(MEM_DIR / f"{name}.mem", width, depth))
        for name, width, depth in ROMS
    ]
    for name, width, words in inputs:
        path = MEM_DIR / f"{name}.mif"
        if not args.check:
            write_mif(path, width, words)
        check_mif(path, width, words)
        print(f"{path}: {len(words)} words, {width} bits, all addresses match")


if __name__ == "__main__":
    main()
