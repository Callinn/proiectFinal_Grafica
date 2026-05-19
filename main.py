from pathlib import Path

from engine.scene import Scene


def main() -> int:
	root = Path(__file__).resolve().parent
	Scene(root).run()
	return 0


if __name__ == "__main__":
	raise SystemExit(main())

