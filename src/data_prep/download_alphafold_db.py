from pathlib import Path
import subprocess


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DESTINATION = PROJECT_ROOT / "data" / "alpha_db" / "scratch"

BASE_URL = "https://ftp.ebi.ac.uk/pub/databases/alphafold/v6"

ARCHIVES = [
    "UP000005640_9606_HUMAN_v6.tar",
    "UP000006548_3702_ARATH_v6.tar",
    "UP000002311_559292_YEAST_v6.tar",
    "UP000000625_83333_ECOLI_v6.tar",
]


def main():
    DESTINATION.mkdir(parents=True, exist_ok=True)

    for filename in ARCHIVES:
        destination = DESTINATION / filename
        url = f"{BASE_URL}/{filename}"

        print(f"\nDownloading {filename}", flush=True)

        subprocess.run(
            [
                "curl",
                "--fail",
                "--location",
                "--retry", "5",
                "--continue-at", "-",
                "--output", str(destination),
                url,
            ],
            check=True,
        )

    print("\nAll AlphaFold archives downloaded.")


if __name__ == "__main__":
    main()