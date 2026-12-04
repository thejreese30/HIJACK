#!/usr/bin/env python3
"""transforms the AlphaFold pretraining JSONL into flat NumPy arrays.

JSONL stores one protein per line as a list of per-residue dicts. Originally each residue in a protein
was parsed into Python Dict objects (i.e. if a protein had 17 residues it would be parsed as 17 dicts
and all 11 keys are repeated 17 times) which does not scale well. Each dict would be roughly ~780 bytes
per residue meaning the full 100k-protein file needs roughly 23 GB of RAM. Our training code reads 7 of 
the 11 fields so  what this script does is keep those seven and writes them as arrays plus a per-protein
offset index, which a dataset can memory map instead of parsing json. This should reduce the residue 
representations to be roughly 19B or roughly 

Every stored field is bit-exact with the source: coordinates are already
float32 in the JSON (Biopython returns float32), rsa is widened to float32,
and the rest are integers or bits.

Usage:
    python3 pack_pretrain.py --limit 500 --verify 500     # try it on a subset
    python3 pack_pretrain.py                              # full run
    python3 pack_pretrain.py --verify 200                 # full run + check

Layout written to --output:
    tokens.npy   uint8    (R,)     amino acid id: 1-20, 21 unknown
    ss8.npy      int8     (R,)     secondary structure class 0-7, raw
    rsa.npy      float32  (R,)     relative solvent accessibility, raw
    xyz.npy      float32  (R, 3)   CA coordinates in angstroms, raw
    masks.npy    uint8    (R,)     bit 0 ss8, bit 1 rsa, bit 2 distance
    offsets.npy  int64    (N+1,)   protein i spans offsets[i]:offsets[i+1]
    uids.json             N        UniProt accessions, in order
    meta.json                      provenance and counts
"""

import argparse
import json
import time
from itertools import islice
from pathlib import Path

import numpy as np
import torch

#assuming this file stays in HIJACK/src/data_prep this will bring us to HIJACK
PROJECT_ROOT = Path(__file__).resolve().parents[2]
# where jsonl preprocess_pretrain.py writes and hijack.py reads.
DEFAULT_SOURCE = PROJECT_ROOT / "data/alpha_db/pretrain_protein_sequences.jsonl"
# data/alpha_db/ so the repo's existing "alpha_db/" ignore rule covers it.
DEFAULT_OUTPUT = PROJECT_ROOT / "data/alpha_db/packed/"

# Must stay identical to AA_TO_ID in src/training/hijack.py.
AA_TO_ID = {aa: index for index, aa in enumerate("ACDEFGHIKLMNPQRSTVWY", start=1)}
UNKNOWN_ID = 21
PAD_ID = 0

SS8_BIT, RSA_BIT, CA_BIT = 1, 2, 4

FIELDS = ("tokens", "ss8", "rsa", "xyz", "masks")

# Source files we're expecting to pack
EXPECTED_SOURCES = ("pretrain_protein_sequences.jsonl",)


class PackError(Exception):
    """A problem with the source data, output, or verification"""
    pass


def encode(residues):
    """Turn one protein's residue dicts into five arrays.

    We can use None since preprocess_pretrain.py uses it when DSSP or the structure was 
    missing. These residues always have a clear mask bit
    so the substituted value is never read by a loss.
    """
    length = len(residues)
    return {
        "tokens": np.fromiter(
            (AA_TO_ID.get(r["amino_acid"], UNKNOWN_ID) for r in residues),
            dtype=np.uint8, count=length),
        "ss8": np.fromiter(
            ((r["ss8"] if r["ss8"] is not None else 0) for r in residues),
            dtype=np.int8, count=length),
        "rsa": np.fromiter(
            ((r["rsa"] if r["rsa"] is not None else 0.0) for r in residues),
            dtype=np.float32, count=length),
        "xyz": np.array(
            [r["ca_xyz"] if r["ca_xyz"] is not None else (0.0, 0.0, 0.0)
             for r in residues],
            dtype=np.float32).reshape(length, 3),
        "masks": np.fromiter(
            (SS8_BIT * bool(r["ss8_mask"])
             | RSA_BIT * bool(r["rsa_mask"])
             | CA_BIT * bool(r["distance_residue_mask"]) for r in residues),
            dtype=np.uint8, count=length),
    }


def validate(name, array):
    if name == "tokens" and array.max(initial=0) > UNKNOWN_ID:
        raise PackError(f"tokens: id above {UNKNOWN_ID} found")
    if name == "ss8" and array.size and not ((array >= 0) & (array <= 7)).all():
        raise PackError("ss8: value outside 0-7 found")
    if name == "masks" and array.max(initial=0) > (SS8_BIT | RSA_BIT | CA_BIT):
        raise PackError("masks: unexpected bit set")
    if name in ("rsa", "xyz") and array.size and not np.isfinite(array).all():
        raise PackError(f"{name}: NaN or inf found")


def pack(source, output, limit=None, report_every=5000):
    if source.name not in EXPECTED_SOURCES:
        raise PackError(
            f"Unexpected source file: {source.name}\n"
            f"Expected one of: {', '.join(EXPECTED_SOURCES)}")
    if not source.is_file():
        raise PackError(f"Source not found: {source}")
    output.mkdir(parents=True, exist_ok=True)

    chunks = {name: [] for name in FIELDS}
    offsets = [0]
    uids = []
    started = time.time()

    with source.open() as handle:
        for number, line in enumerate(islice(handle, limit), start=1):
            record = json.loads(line)
            if len(record) != 1:
                raise PackError(f"line {number}: expected exactly one protein")
            uid, residues = next(iter(record.items()))
            if not residues:
                raise PackError(f"line {number}: {uid} has no residues")

            for name, array in encode(residues).items():
                chunks[name].append(array)
            offsets.append(offsets[-1] + len(residues))
            uids.append(uid)

            if number % report_every == 0:
                elapsed = time.time() - started
                print(f"  {number:>7,} proteins  {offsets[-1]:>12,} residues  "
                      f"{elapsed:6.0f}s  ({number / elapsed:.0f}/s)", flush=True)

    if not uids:
        raise PackError("No records read")

    print(f"Parsed {len(uids):,} proteins, {offsets[-1]:,} residues in "
          f"{time.time() - started:.0f}s. Writing arrays...", flush=True)

    written = {}
    for name in FIELDS:
        array = np.concatenate(chunks[name])
        chunks[name] = None                      # release the per-protein list
        validate(name, array)
        np.save(output / f"{name}.npy", array)
        written[name] = (str(array.dtype), list(array.shape))
        print(f"  {name + '.npy':<12} {str(array.dtype):<8} "
              f"{str(tuple(array.shape)):<16} {array.nbytes / 1e6:7.1f} MB")
        del array

    offsets = np.array(offsets, dtype=np.int64)
    if not (np.diff(offsets) > 0).all():
        raise PackError("offsets are not strictly increasing")
    np.save(output / "offsets.npy", offsets)
    (output / "uids.json").write_text(json.dumps(uids))
    (output / "meta.json").write_text(json.dumps({
        "source": str(source),
        "source_bytes": source.stat().st_size,
        "proteins": len(uids),
        "residues": int(offsets[-1]),
        "limit": limit,
        "arrays": written,
        "mask_bits": {"ss8": SS8_BIT, "rsa": RSA_BIT, "distance": CA_BIT},
        "packed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }, indent=2))

    total = sum(p.stat().st_size for p in output.iterdir())
    print(f"\nWrote {output}")
    print(f"  {len(uids):,} proteins, {int(offsets[-1]):,} residues, "
          f"{total / 1e6:.0f} MB total "
          f"({total / max(1, int(offsets[-1])):.0f} B/residue)")
    if limit is None:
        print(f"  source was {source.stat().st_size / 1e9:.1f} GB "
              f"({source.stat().st_size / total:.0f}x larger)")
    else:
        print(f"  (partial run: --limit {limit:,} of ~100,000 proteins)")


class PackedAlphaFoldDataset:
    """Drop-in replacement for AlphaFoldDataset that memory-maps the arrays.

    __getitem__ returns the same 7-tuple in the same order and dtypes as the
    JSONL version in src/training/hijack.py, so collate_proteins and everything
    downstream is unchanged.
    """

    def __init__(self, path, limit=None):
        path = Path(path)
        offsets = np.load(path / "offsets.npy")
        uids = json.loads((path / "uids.json").read_text())
        if limit is not None:
            offsets = offsets[:limit + 1]
            uids = uids[:limit]
        self.offsets = offsets
        self.uids = uids
        self.arrays = {name: np.load(path / f"{name}.npy", mmap_mode="r")
                       for name in FIELDS}

    def __len__(self):
        return len(self.offsets) - 1

    def __getitem__(self, index):
        start, stop = int(self.offsets[index]), int(self.offsets[index + 1])

        masks = np.asarray(self.arrays["masks"][start:stop])
        ss8_mask = (masks & SS8_BIT).astype(bool)
        rsa_mask = (masks & RSA_BIT).astype(bool)
        ca_mask = (masks & CA_BIT).astype(bool)

        # np.array copies out of the memmap, giving contiguous writable buffers
        # that torch.from_numpy can adopt without a second copy.
        tokens = np.array(self.arrays["tokens"][start:stop], dtype=np.int64)

        ss8 = np.array(self.arrays["ss8"][start:stop], dtype=np.int64)
        ss8[~ss8_mask] = -100

        rsa = np.array(self.arrays["rsa"][start:stop], dtype=np.float32)
        rsa[~rsa_mask] = 0.0

        xyz = np.array(self.arrays["xyz"][start:stop], dtype=np.float32)
        xyz[~ca_mask] = 0.0

        return (
            self.uids[index],
            torch.from_numpy(tokens),
            torch.from_numpy(ss8),
            torch.from_numpy(rsa),
            torch.from_numpy(xyz),
            torch.from_numpy(rsa_mask),
            torch.from_numpy(ca_mask),
        )


def cross_reference(line):
    """Exactly what AlphaFoldDataset.__getitem__ builds from a JSONL line.

    Copied from src/training/hijack.py so the check compares against the real
    behaviour rather than a restatement of it.
    """
    uid, residues = next(iter(json.loads(line).items()))
    #create tensor for the protein sequence, 21 is unknnown
    token_ids = torch.tensor([AA_TO_ID.get(residue["amino_acid"], 21) for residue in residues], dtype = torch.long) 

    #pretraining target sample can have some information masked from the original dataset 
    #so we load in the mask for a sequence as well
    ss8 = torch.tensor([
        residue["ss8"] if residue["ss8_mask"] else -100
        for residue in residues
    ], dtype=torch.long) 

    rsa_mask = torch.tensor([
        residue["rsa_mask"] for residue in residues
    ], dtype=torch.bool)

    ca_mask = torch.tensor([
        residue["distance_residue_mask"] for residue in residues
    ], dtype=torch.bool)

    rsa = torch.tensor([
        residue["rsa"] if residue["rsa_mask"] else 0.0
        for residue in residues
    ], dtype=torch.float32)

    ca_xyz = torch.tensor([
        residue["ca_xyz"]
        if residue["distance_residue_mask"]
        else [0.0, 0.0, 0.0]
        for residue in residues
    ], dtype=torch.float32)

    return uid, token_ids, ss8, rsa, ca_xyz, rsa_mask, ca_mask


def verify(source, output, count):
    """Assert the packed loader is bit-identical to the JSONL loader."""
    names = ("token_ids", "ss8", "rsa", "ca_xyz", "rsa_mask", "ca_mask")
    dataset = PackedAlphaFoldDataset(output)
    count = min(count, len(dataset))
    print(f"\nVerifying {count:,} proteins against the JSONL loader...")

    residues = 0
    with source.open() as handle:
        for index, line in enumerate(islice(handle, count)):
            expected = cross_reference(line)
            actual = dataset[index]
            if actual[0] != expected[0]:
                raise PackError(
                    f"protein {index}: uid {actual[0]!r} != {expected[0]!r}")
            for name, got, want in zip(names, actual[1:], expected[1:]):
                if got.dtype != want.dtype:
                    raise PackError(
                        f"{expected[0]} {name}: dtype {got.dtype} != {want.dtype}")
                if got.shape != want.shape:
                    raise PackError(
                        f"{expected[0]} {name}: shape {tuple(got.shape)} "
                        f"!= {tuple(want.shape)}")
                if not torch.equal(got, want):
                    bad = int((got != want).sum())
                    raise PackError(
                        f"{expected[0]} {name}: {bad} of {want.numel()} "
                        f"values differ")
            residues += len(expected[1])

    print(f"OK - {count:,} proteins, {residues:,} residues, "
          f"6 tensors each: bit-identical in value, dtype and shape.")


def main():
    parser = argparse.ArgumentParser(
        description="Pack the AlphaFold pretraining JSONL into NumPy arrays.")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--limit", type=int, default=None,
                        help="Pack only the first N proteins")
    parser.add_argument("--verify", type=int, nargs="?", const=200, default=0,
                        metavar="N",
                        help="After packing, compare N proteins against the "
                             "JSONL loader (default 200)")
    parser.add_argument("--verify-only", action="store_true",
                        help="Skip packing; only check an existing output dir")
    args = parser.parse_args()

    try:
        if not args.verify_only:
            print(f"Source: {args.source}")
            print(f"Output: {args.output}\n")
            pack(args.source, args.output, args.limit)

        if args.verify or args.verify_only:
            verify(args.source, args.output, args.verify or 200)
    except PackError as error:
        raise SystemExit(f"error: {error}")


if __name__ == "__main__":
    main()
