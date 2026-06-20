from __future__ import annotations

from pathlib import Path
import sys

# 把项目根目录加入 sys.path，保证直接运行脚本时也能 import dsr。
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dsr import Program, TokenLibrary


def main() -> None:
    # 构造一个含两个常数的表达式，展示 Program 保存的核心字段。
    library = TokenLibrary(["add", "mul", "const", "x1"])
    program = Program.from_prefix("add mul const x1 const", library)
    # prefix/infix/length/const_count/structure_key 是后续搜索和缓存会用到的信息。
    print(f"prefix: {program.prefix_string()}")
    print(f"infix: {program.infix}")
    print(f"length: {program.length}")
    print(f"const_count: {program.const_count}")
    print(f"structure_key: {program.structure_key()}")


if __name__ == "__main__":
    # 直接运行该脚本时执行 main；被 import 时不会自动打印。
    main()
