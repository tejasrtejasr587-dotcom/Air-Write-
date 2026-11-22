"""Air-writing entry point; legacy gesture-suite initialization is bypassed."""
from airwrite.main import main

if __name__ == "__main__":
    raise SystemExit(main())
