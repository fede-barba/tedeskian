import argparse
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent
REPO_ROOT = BACKEND_DIR.parent
BINARIES_DIR = REPO_ROOT / "src-tauri" / "binaries"
SIDECAR_NAME = "tedeskian-speech"


def detect_target_triple() -> str:
    try:
        out = subprocess.check_output(["rustc", "-vV"], text=True)
        for line in out.splitlines():
            if line.startswith("host:"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass

    system = platform.system().lower()
    machine = platform.machine().lower()
    if system == "windows":
        return "x86_64-pc-windows-msvc" if machine in ("amd64", "x86_64") else "aarch64-pc-windows-msvc"
    if system == "darwin":
        return "aarch64-apple-darwin" if machine in ("arm64", "aarch64") else "x86_64-apple-darwin"
    return "x86_64-unknown-linux-gnu"


def is_up_to_date(output_path: Path) -> bool:
    if not output_path.is_file():
        return False
    out_mtime = output_path.stat().st_mtime
    sources = [
        BACKEND_DIR / "server.py",
        BACKEND_DIR / "pyproject.toml",
        BACKEND_DIR / "build_sidecar.py",
    ]
    return all(src.stat().st_mtime <= out_mtime for src in sources if src.exists())


def build(target_triple: str, if_stale: bool) -> Path:
    ext = ".exe" if "windows" in target_triple else ""
    output_path = BINARIES_DIR / f"{SIDECAR_NAME}-{target_triple}{ext}"

    if if_stale and is_up_to_date(output_path):
        print(f"Sidecar already up to date: {output_path}")
        return output_path

    dist_dir = BACKEND_DIR / "dist"
    work_dir = BACKEND_DIR / "build"

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onefile",
        "--name",
        SIDECAR_NAME,
        "--distpath",
        str(dist_dir),
        "--workpath",
        str(work_dir),
        "--specpath",
        str(work_dir),
        "--collect-all",
        "supertonic",
        "--collect-all",
        "cactus",
        "--collect-all",
        "onnxruntime",
        "--collect-all",
        "_soundfile_data",
        "--collect-data",
        "certifi",
        "--hidden-import",
        "uvicorn.logging",
        "--hidden-import",
        "uvicorn.loops.auto",
        "--hidden-import",
        "uvicorn.protocols.http.auto",
        "--hidden-import",
        "uvicorn.protocols.websockets.auto",
        "--hidden-import",
        "uvicorn.lifespan.on",
        "--hidden-import",
        "multipart",
        "--hidden-import",
        "python_multipart",
    ]

    if "windows" in target_triple:
        cmd.append("--noconsole")

    cmd.append(str(BACKEND_DIR / "server.py"))

    print("Running PyInstaller:", " ".join(cmd))
    subprocess.run(cmd, cwd=BACKEND_DIR, check=True)

    built_bin = dist_dir / f"{SIDECAR_NAME}{ext}"
    if not built_bin.is_file():
        raise FileNotFoundError(f"PyInstaller output not found: {built_bin}")

    BINARIES_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(built_bin, output_path)
    if os.name != "nt":
        output_path.chmod(0o755)

    print(f"Sidecar built: {output_path} ({output_path.stat().st_size / (1024 * 1024):.1f} MB)")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Tedeskian speech sidecar executable")
    parser.add_argument("--target", default=None, help="Rust target triple override")
    parser.add_argument(
        "--if-stale",
        action="store_true",
        help="Skip build if sidecar binary is newer than backend sources",
    )
    args = parser.parse_args()
    triple = args.target or detect_target_triple()
    build(triple, if_stale=args.if_stale)


if __name__ == "__main__":
    main()
