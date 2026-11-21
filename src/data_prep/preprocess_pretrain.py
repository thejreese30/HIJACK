import gzip
import json
import math
import re
import shutil
import tempfile
from pathlib import Path
import os

from Bio.PDB import MMCIFParser, DSSP
from Bio.SeqUtils import seq1


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DSSP_EXECUTABLE = PROJECT_ROOT / ".tools/dssp/bin/mkdssp"
SS8 = {code: i for i, code in enumerate("HBEGITSC")}
SS8.update({"-": 7, " ": 7, "P": 7})  # PPII -> coil; retain the raw code.


def annotate_structure(compressed_path, existing_results=None):
    compressed_path = Path(compressed_path)

    # This directory and its contents are removed when the block exits.
    with tempfile.TemporaryDirectory(prefix="hijack_dssp_") as temporary:
        cif_path = Path(temporary) / "protein.cif"

        # Decompress one protein, leaving the original .cif.gz untouched.
        with gzip.open(compressed_path, "rb") as source:
            with cif_path.open("wb") as destination:
                shutil.copyfileobj(source, destination)

        # DSSP can misread bare CRC64 checksums (e.g. 2E6381999909571F)
        # as overflowing numbers. Quote only this metadata in the temp copy.
        cif_path.write_text(re.sub(
            r"(?m)^(_ma_target_ref_db_details\.seq_db_sequence_checksum[ \t]+)([0-9A-Fa-f]{16})([ \t]*)$",
            r"\1'\2'\3", cif_path.read_text(),
        ))

        # Read the atomic structure.
        parser = MMCIFParser(QUIET=True)
        structure = parser.get_structure("protein", str(cif_path))
        model = structure[0]

        if existing_results is None:
            annotations = DSSP(
                model, str(cif_path),
                dssp=str(DSSP_EXECUTABLE.resolve()), acc_array="Wilke",
            )
            existing_results = [
                {
                    "chain_id": chain_id, "residue_id": residue_id,
                    "amino_acid": annotations[(chain_id, residue_id)][1],
                    "secondary_structure": annotations[(chain_id, residue_id)][2],
                    "rsa": annotations[(chain_id, residue_id)][3],
                }
                for chain_id, residue_id in annotations.keys()
            ]
        lookup = {
            (row["chain_id"], tuple(row["residue_id"])): row
            for row in existing_results
        }

        # Traverse the structure so missing annotations cannot shift positions.
        results = []
        for chain in model:
            for residue in chain:
                if residue.id[0] != " ":
                    continue
                old = lookup.get((chain.id, residue.id), {})
                amino_acid = seq1(residue.resname)
                if old:
                    reported = old["amino_acid"]
                    reported = "C" if reported.islower() else reported
                    if reported != amino_acid:
                        raise ValueError(f"Residue mismatch at {chain.id}:{residue.id}")
                raw_ss = old.get("secondary_structure")
                ss8 = SS8.get(raw_ss)
                rsa = old.get("rsa")
                if not isinstance(rsa, (int, float)) or not math.isfinite(rsa) or not 0 <= rsa <= 1:
                    rsa = None
                ca = residue["CA"] if "CA" in residue else None
                xyz = ca.coord.tolist() if ca is not None else None
                plddt = float(ca.bfactor) if ca is not None else None
                if xyz is not None and not all(math.isfinite(x) for x in xyz):
                    xyz = None
                if plddt is not None and not (math.isfinite(plddt) and 0 <= plddt <= 100):
                    plddt = None
                confident = plddt is not None and plddt >= 70
                results.append({
                    "chain_id": chain.id, "residue_id": residue.id,
                    "amino_acid": amino_acid, "secondary_structure": raw_ss,
                    "ss8": ss8, "rsa": rsa, "ca_xyz": xyz, "plddt": plddt,
                    "ss8_mask": ss8 is not None and confident,
                    "rsa_mask": rsa is not None and confident,
                    "distance_residue_mask": xyz is not None and confident,
                })
        return results


def main():
    structures = PROJECT_ROOT / "data/alpha_db/scratch/venusx_matched/structures"
    output = PROJECT_ROOT / "data" / "alpha_db" / "pretrain_protein_sequences.jsonl"
    if not structures.is_dir():
        raise FileNotFoundError(f"Structure directory not found: {structures}")
    if not DSSP_EXECUTABLE.is_file():
        raise FileNotFoundError(f"DSSP executable not found: {DSSP_EXECUTABLE}")

    required = {"ss8", "ca_xyz", "plddt", "ss8_mask", "rsa_mask", "distance_residue_mask"}
    completed = set()
    needs_upgrade = False
    if output.exists():
        with output.open() as previous:
            for line in previous:
                if line.strip():
                    record = json.loads(line)
                    completed.update(record)
                    for residues in record.values():
                        if not residues or not all(required <= row.keys() for row in residues):
                            needs_upgrade = True

    if needs_upgrade:
        print("Upgrading existing annotations; DSSP will not be rerun.", flush=True)
        temporary_output = output.with_suffix(".jsonl.tmp")
        with output.open() as source, temporary_output.open("w") as destination:
            for index, line in enumerate(source, 1):
                if not line.strip():
                    continue
                record = json.loads(line)
                pre_id, residues = next(iter(record.items()))
                if not residues or not all(required <= row.keys() for row in residues):
                    residues = annotate_structure(
                        structures / f"{pre_id}.cif.gz", existing_results=residues,
                    )
                destination.write(json.dumps({pre_id: residues}, allow_nan=False) + "\n")
                if index % 1000 == 0:
                    print(f"Upgraded {index} existing records", flush=True)
        temporary_output.replace(output)

    N = sum(1 for _ in structures.rglob("*.cif.gz"))
    cnt = 0
    with output.open("a") as f:
        # Older output may contain a complete record without a final newline.
        if output.stat().st_size:
            with output.open("rb") as previous:
                previous.seek(-1, 2)
                if previous.read(1) != b"\n":
                    f.write("\n")
        for root, _, files in os.walk(structures):
            for file in sorted(files):
                if not file.endswith(".cif.gz"):
                    continue
                cnt += 1
                pre_id = file.removesuffix(".cif.gz")
                if pre_id in completed:
                    continue
                try:
                    results = annotate_structure(Path(root) / file)
                    if not results:
                        raise ValueError("DSSP returned no residues")
                    line = json.dumps({pre_id: results}, allow_nan=False)
                except Exception as error:
                    print(f"Failed {pre_id}: {error}", flush=True)
                    continue
                f.write(line + "\n")
                f.flush()
                completed.add(pre_id)
                print(f"Processed {cnt} proteins of {N}: {pre_id}", flush=True)


if __name__ == "__main__":
    main()
