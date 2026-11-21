"""Acquire AlphaFold structures matched to VENUS-X training proteins.

Example (run from the project root):
    python src/data_prep/download_alphafold_venusx.py --limit 10

All downloaded VENUS-X validation/test splits contribute exclusions. This
checks accessions, exact full sequences, and explicit cross-family annotations;
it does not establish absence of homologous or unannotated domain overlap.
"""

import argparse
import csv
import gzip
import hashlib
import io
import json
import random
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlparse
from urllib.request import Request, urlopen

import pandas as pd
from Bio.PDB import MMCIFParser
from Bio.SeqUtils import seq1


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = PROJECT_ROOT / "data/venus_x/scratch"
DEFAULT_OUTPUT = PROJECT_ROOT / "data/alpha_db/scratch/venusx_matched"


def sequence_hash(sequence):
    return hashlib.sha256(sequence.encode("ascii")).hexdigest()


def rows(path):
    for chunk in pd.read_csv(
        path,
        usecols=lambda name: name in {"uid", "seq_full", "interpro_id"},
        dtype=str,
        keep_default_na=False,
        chunksize=20_000,
    ):
        yield from chunk.to_dict("records")


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def prepare(source, output, training_dataset, minimum, maximum, seed):
    datasets = sorted(path for path in source.glob("VenusX_*") if path.is_dir())
    if not datasets:
        raise ValueError(f"No VENUS-X dataset folders found in {source}")
    if source / training_dataset not in datasets:
        raise ValueError(f"Training dataset not found: {training_dataset}")

    blocked_ids, blocked_sequences, blocked_families = set(), set(), set()
    sources, split_counts = [], {}
    for dataset in datasets:
        for split in ("train", "valid", "test"):
            path = dataset / f"{split}.csv"
            if not path.is_file():
                raise ValueError(f"Missing required split: {path}")
            sources.append({"file": str(path.relative_to(source)), "sha256": file_hash(path)})
            if split == "train":
                continue
            count = 0
            for row in rows(path):
                count += 1
                if not row["uid"]:
                    raise ValueError(f"Empty accession in {path}")
                blocked_ids.add(row["uid"])
                if row.get("seq_full"):
                    blocked_sequences.add(sequence_hash(row["seq_full"]))
                # Mixed-family validation sets intentionally share families with
                # training. Family exclusions apply only to explicit X splits.
                if dataset.name.endswith("_X") and row.get("interpro_id"):
                    blocked_families.add(row["interpro_id"])
            split_counts[f"{dataset.name}/{split}"] = count

    candidates, rejected_ids = {}, set()
    for row in rows(source / training_dataset / "train.csv"):
        uid, sequence = row["uid"], row.get("seq_full", "")
        if not sequence:
            raise ValueError("The training source must contain full protein sequences")
        if row.get("interpro_id") in blocked_families:
            rejected_ids.add(uid)
            continue
        digest = sequence_hash(sequence)
        if uid in blocked_ids or digest in blocked_sequences:
            rejected_ids.add(uid)
            continue
        if not minimum <= len(sequence) <= maximum:
            continue
        if uid in candidates and candidates[uid]["sequence_sha256"] != digest:
            rejected_ids.add(uid)
            continue
        candidates[uid] = {
            "uid": uid,
            "sequence_sha256": digest,
            "length": len(sequence),
        }

    # One accession may have multiple annotation rows. Reject the entire protein
    # if any of those rows failed the accession/sequence/family checks.
    for uid in rejected_ids:
        candidates.pop(uid, None)
    eligible_accessions = len(candidates)
    unique_sequences = {}
    for uid in sorted(candidates):
        row = candidates[uid]
        unique_sequences.setdefault(row["sequence_sha256"], row)
    selection = list(unique_sequences.values())
    random.Random(seed).shuffle(selection)

    configuration = {
        "training_dataset": training_dataset,
        "minimum_length": minimum,
        "maximum_length": maximum,
        "seed": seed,
        "sources": sources,
    }
    plan_id = hashlib.sha256(json.dumps(configuration, sort_keys=True).encode()).hexdigest()
    summary = {
        "plan_id": plan_id,
        **configuration,
        "holdout_rows": split_counts,
        "excluded_accessions": len(blocked_ids),
        "excluded_full_sequence_hashes": len(blocked_sequences),
        "excluded_cross_family_interpro_ids": len(blocked_families),
        "eligible_accessions": eligible_accessions,
        "eligible_distinct_sequences": len(selection),
        "limitation": "Exact identity and annotated-family checks only; no homology clustering audit.",
    }
    existing = output / "selection_summary.json"
    if existing.exists() and json.loads(existing.read_text())["plan_id"] != plan_id:
        raise ValueError("Selection inputs changed. Use a different --output to keep experiments separate.")
    output.mkdir(parents=True, exist_ok=True)
    write_json(existing, summary)
    for name, values in (
        ("excluded_accessions.txt", blocked_ids),
        ("excluded_sequence_sha256.txt", blocked_sequences),
        ("excluded_cross_family_interpro_ids.txt", blocked_families),
    ):
        (output / name).write_text("\n".join(sorted(values)) + "\n")
    with (output / "candidates.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["uid", "sequence_sha256", "length"])
        writer.writeheader()
        writer.writerows(selection)
    return selection, summary


def fetch(url):
    request = Request(url, headers={"User-Agent": "HIJACK-research-data-acquisition/1.0"})
    for attempt in range(4):
        try:
            with urlopen(request, timeout=60) as response:
                return response.read()
        except HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504) or attempt == 3:
                raise
            delay = error.headers.get("Retry-After", "")
            time.sleep(min(float(delay), 60) if delay.isdigit() else 2 ** (attempt + 1))
        except (URLError, TimeoutError):
            if attempt == 3:
                raise
            time.sleep(2 ** (attempt + 1))


def acquire(candidate, output):
    uid = candidate["uid"]
    metadata_path = output / "metadata" / f"{uid}.json"
    record_path = output / "records" / f"{uid}.json"
    if record_path.exists():
        old = json.loads(record_path.read_text())
        structure_path = output / old["structure_file"]
        if (old["sequence_sha256"] == candidate["sequence_sha256"]
                and structure_path.exists()
                and metadata_path.exists()
                and file_hash(structure_path) == old["structure_sha256"]):
            return old, True

    endpoint = f"https://alphafold.ebi.ac.uk/api/prediction/{quote(uid, safe='')}"
    models = json.loads(fetch(endpoint))
    if not isinstance(models, list):
        raise ValueError("Unexpected AlphaFold API response")
    matching = [
        model for model in models
        if model.get("uniprotAccession") == uid
        and not model.get("isComplex", False)
        and sequence_hash(model.get("sequence", model.get("uniprotSequence", "")))
        == candidate["sequence_sha256"]
    ]
    if not matching:
        raise ValueError("No full-length AlphaFold model with an exact VENUS-X sequence match")
    model = max(matching, key=lambda item: item.get("latestVersion", 0))
    url = model["cifUrl"]
    if urlparse(url).scheme != "https" or urlparse(url).hostname != "alphafold.ebi.ac.uk":
        raise ValueError("Unexpected structure download host")
    data = fetch(url)
    structure = MMCIFParser(QUIET=True).get_structure(uid, io.StringIO(data.decode()))
    chains = list(structure[0].get_chains())
    if len(chains) != 1:
        raise ValueError("Expected one protein chain")
    residues = [residue for residue in chains[0] if residue.id[0] == " "]
    observed_sequence = "".join(seq1(residue.resname) for residue in residues)
    if sequence_hash(observed_sequence) != candidate["sequence_sha256"]:
        raise ValueError("Downloaded structure residues do not match the VENUS-X sequence")
    if any("CA" not in residue for residue in residues):
        raise ValueError("Missing C-alpha coordinates")

    structure_path = output / "structures" / f"{uid}.cif.gz"
    temporary = structure_path.with_suffix(".gz.part")
    temporary.write_bytes(gzip.compress(data, mtime=0))
    temporary.replace(structure_path)
    write_json(metadata_path, model)
    record = {
        **candidate,
        "entry_id": model.get("entryId", model.get("modelEntityId")),
        "version": model.get("latestVersion"),
        "source_url": url,
        "structure_file": str(structure_path.relative_to(output)),
        "structure_sha256": file_hash(structure_path),
        "mean_plddt": model.get("globalMetricValue"),
        "residue_sequence_verified": True,
        "ca_coordinates_verified": True,
    }
    write_json(record_path, record)
    return record, False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--training-dataset", default="VenusX_Res_Dom_X")
    parser.add_argument("--limit", type=int, default=10, help="Target number of verified structures")
    parser.add_argument("--max-attempts", type=int, help="Default: three times --limit")
    parser.add_argument("--min-length", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=1022)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if args.limit < 1 or args.min_length < 1 or args.max_length < args.min_length:
        parser.error("Require a positive limit and valid length bounds")
    if args.max_attempts is not None and args.max_attempts < 1:
        parser.error("--max-attempts must be positive")
    candidates, summary = prepare(
        args.source, args.output, args.training_dataset,
        args.min_length, args.max_length, args.seed,
    )
    print(json.dumps({key: value for key, value in summary.items() if key != "sources"}, indent=2), flush=True)
    if args.prepare_only:
        return
    for name in ("metadata", "structures", "records"):
        (args.output / name).mkdir(exist_ok=True)
    successes, attempts = [], 0
    maximum_attempts = args.max_attempts or 3 * args.limit
    with (args.output / "download_attempts.jsonl").open("a") as log:
        for candidate in candidates:
            if len(successes) >= args.limit or attempts >= maximum_attempts:
                break
            attempts += 1
            try:
                record, cached = acquire(candidate, args.output)
            except (HTTPError, URLError, TimeoutError, ValueError, KeyError, OSError) as error:
                result = {"uid": candidate["uid"], "status": "failed", "error": str(error)}
                print(f"Skipped {candidate['uid']}: {error}", flush=True)
            else:
                successes.append(record)
                result = {"uid": candidate["uid"], "status": "cached" if cached else "downloaded"}
                write_json(args.output / "download_manifest.json", successes)
                print(f"Verified {len(successes)}/{args.limit}: {candidate['uid']}", flush=True)
            log.write(json.dumps(result) + "\n")
            log.flush()
            time.sleep(0.2)
    print(f"Verified {len(successes)} structures after {attempts} attempts. Output: {args.output}")
    if len(successes) < args.limit:
        raise SystemExit("Requested count not reached; inspect download_attempts.jsonl")


if __name__ == "__main__":
    main()
