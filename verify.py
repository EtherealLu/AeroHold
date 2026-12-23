"""核对解压后的程序文件和附件资源。"""
from hashlib import sha256
from pathlib import Path


def verify(base, manifest):
    entries = (base / manifest).read_text(encoding="utf-8").splitlines()
    failed = []
    for entry in entries:
        expected, name = entry.split("  ", 1)
        try:
            with (base / name).open("rb") as source:
                digest = sha256()
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    digest.update(block)
                actual = digest.hexdigest()
            if actual != expected:
                failed.append(name)
        except OSError:
            failed.append(name)
    if failed:
        raise SystemExit(f"{manifest} 文件缺失或内容有变：\n" + "\n".join(failed))
    print(f"{manifest}：已校验 {len(entries)} 个文件")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    verify(root, "MANIFEST-program.sha256")
    resources = "MANIFEST-attachments.sha256"
    if (root / resources).is_file():
        verify(root, resources)
    else:
        print("未找到附件资源清单。请完整解压提交版 ZIP 后重新校验。")
